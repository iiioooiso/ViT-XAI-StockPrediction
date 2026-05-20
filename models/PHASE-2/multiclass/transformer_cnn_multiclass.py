"""
Modern Hybrid Stack: Deep LSTM + XGBoost with Meta-Weighted Ensemble.

Tests 10 and 20-day directional prediction horizons on 20 US large-cap stocks.
Uses a deep bidirectional LSTM with label smoothing and cosine annealing,
combined with XGBoost via a meta-weight optimized on validation accuracy.
45-timestep sequence windows with engineered features and macro indicators.
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import yfinance as yf
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


set_seed(42)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GPU_COUNT = torch.cuda.device_count() if DEVICE.type == 'cuda' else 0

TICKERS = ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "CSCO", "ORCL", "QCOM", "CRM", "ADBE",
           "JPM", "BAC", "WFC", "XOM", "CVX", "JNJ", "PFE", "WMT", "TGT", "HD"]
MACRO = ["^GSPC", "^NDX", "^VIX"]
START = "2000-01-01"
END = "2026-04-26"
HORIZONS = [10, 20]
SEQ_LEN = 45
BATCH_SIZE = 4096 * max(GPU_COUNT, 1)

macro_data = {}
for t in tqdm(MACRO, desc="Macro"):
    df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    macro_data[t] = df['Close'].copy()

sp500_ret = macro_data['^GSPC'].pct_change()
nasdaq_ret = macro_data['^NDX'].pct_change()
vix_level = macro_data['^VIX'] / 100.0

stock_close = {}
for t in tqdm(TICKERS, desc="Stocks"):
    df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    if len(df) > 1000:
        stock_close[t] = df


def engineer(df, horizon, sp500_ret, nasdaq_ret, vix_level):
    df = df.copy()
    df['ret1'] = df['Close'].pct_change()
    df['ret5'] = df['Close'].pct_change(5)
    df['ret21'] = df['Close'].pct_change(21)
    df['vol10'] = df['ret1'].rolling(10).std()

    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df['rsi'] = 100 - 100 / (1 + gain / (loss + 1e-9))

    df['macd'] = df['Close'].ewm(12).mean() - df['Close'].ewm(26).mean()
    df['bb_pos'] = (df['Close'] - df['Close'].rolling(20).mean()) / \
                   (2 * df['Close'].rolling(20).std() + 1e-9)
    df['vol_ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-9)

    df['sp500_ret'] = sp500_ret
    df['nasdaq_ret'] = nasdaq_ret
    df['vix'] = vix_level
    df['target'] = (df['Close'].pct_change(horizon).shift(-horizon) > 0).astype(int)
    return df.dropna()


FEATURES = ['ret1', 'ret5', 'ret21', 'vol10', 'rsi', 'macd', 'bb_pos',
            'vol_ratio', 'sp500_ret', 'nasdaq_ret', 'vix']


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class RobustLSTM(nn.Module):
    """Deep bidirectional LSTM with layer normalization and dropout."""

    def __init__(self, input_dim, hidden=256, num_layers=4, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.norm(out[:, -1, :]))


results = {}

for H in HORIZONS:
    print(f"\n{'='*60}\nHorizon = {H} days\n{'='*60}")

    X_tr_l, X_va_l, X_te_l = [], [], []
    y_tr_l, y_va_l, y_te_l = [], [], []

    for t in TICKERS:
        df = engineer(stock_close[t], H, sp500_ret, nasdaq_ret, vix_level)
        f = df[FEATURES].values.astype(np.float32)
        l = df['target'].values.astype(int)
        n = len(df)
        t_e, v_e = int(0.7 * n), int(0.85 * n)

        for i in range(SEQ_LEN, t_e):
            X_tr_l.append(f[i - SEQ_LEN:i])
            y_tr_l.append(l[i - 1])
        for i in range(t_e, v_e):
            X_va_l.append(f[i - SEQ_LEN:i])
            y_va_l.append(l[i - 1])
        for i in range(v_e, n):
            X_te_l.append(f[i - SEQ_LEN:i])
            y_te_l.append(l[i - 1])

    X_tr = np.array(X_tr_l)
    X_va = np.array(X_va_l)
    X_te = np.array(X_te_l)
    y_tr = np.array(y_tr_l)
    y_va = np.array(y_va_l)
    y_te = np.array(y_te_l)

    sc = StandardScaler()
    s = X_tr.shape
    X_tr = sc.fit_transform(X_tr.reshape(-1, s[-1])).reshape(s)
    X_va = sc.transform(X_va.reshape(-1, s[-1])).reshape(X_va.shape)
    X_te = sc.transform(X_te.reshape(-1, s[-1])).reshape(X_te.shape)

    tr_ld = DataLoader(SeqDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=min(12, os.cpu_count() or 4), pin_memory=True,
                       prefetch_factor=4)

    model = RobustLSTM(len(FEATURES)).to(DEVICE)
    if GPU_COUNT > 1:
        model = nn.DataParallel(model)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    for epoch in tqdm(range(20), desc=f"H{H} Deep Tune", leave=False):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        p_va_dl = F.softmax(model(torch.tensor(X_va).to(DEVICE)), dim=1)[:, 1].cpu().numpy()
        p_te_dl = F.softmax(model(torch.tensor(X_te).to(DEVICE)), dim=1)[:, 1].cpu().numpy()

    dtr = xgb.DMatrix(X_tr[:, -1, :], label=y_tr)
    dva = xgb.DMatrix(X_va[:, -1, :])
    dte = xgb.DMatrix(X_te[:, -1, :])

    xp = {
        'objective': 'binary:logistic',
        'tree_method': 'hist',
        'max_depth': 7,
        'learning_rate': 0.03,
        'device': 'cuda' if DEVICE.type == 'cuda' else 'cpu',
        'subsample': 0.7,
        'colsample_bytree': 0.7
    }
    xm = xgb.train(xp, dtr, num_boost_round=300, verbose_eval=False)

    p_va_xg = xm.predict(dva)
    p_te_xg = xm.predict(dte)

    best_w, best_acc = 0.5, 0
    for w in np.linspace(0, 1, 21):
        p_comb = w * p_va_dl + (1 - w) * p_va_xg
        acc = accuracy_score(y_va, (p_comb > 0.5).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_w = w

    p_final = best_w * p_te_dl + (1 - best_w) * p_te_xg
    acc_final = accuracy_score(y_te, (p_final > 0.5).astype(int))

    results[H] = {'weight': best_w, 'accuracy': acc_final}
    print(f"Horizon {H:2d} | Meta-Weight: {best_w:.2f} | Accuracy: {acc_final:.4f}")

plt.figure(figsize=(10, 5))
bars = plt.bar([str(h) for h in HORIZONS], [results[h]['accuracy'] for h in HORIZONS], color='teal')
plt.axhline(0.5, color='red', linestyle='--', label='Random Baseline')
for bar, h in zip(bars, HORIZONS):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
             f"w={results[h]['weight']:.2f}", ha='center', fontsize=9)
plt.title("Modern Hybrid Stack Performance (Deep LSTM + XGBoost Meta-Ensemble)")
plt.ylabel("Accuracy")
plt.ylim(0.5, None)
plt.legend()
plt.savefig('hybrid_performance.png')
plt.show()