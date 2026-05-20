"""
Modern Multi-Model Comparison: Transformer, LSTM + RL Threshold, XGBoost, Ensemble.

Tests 1/3/5/10/20-day directional prediction horizons across 20 US large-cap stocks.
Models: Transformer encoder, bidirectional LSTM with RL-optimized threshold,
XGBoost on last timestep features, and simple soft-voting ensemble.
Uses multi-GPU DataParallel, sequence-based feature windows, and RL threshold tuning.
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
HORIZONS = [1, 3, 5, 10, 20]
SEQ_LEN = 30
BATCH_SIZE = 2048 * max(GPU_COUNT, 1)

macro_data = {}
for t in tqdm(MACRO, desc="Macro Data"):
    df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    macro_data[t] = df['Close'].copy()

sp500_ret = macro_data['^GSPC'].pct_change()
nasdaq_ret = macro_data['^NDX'].pct_change()
vix_level = macro_data['^VIX'] / 100.0

stock_close = {}
for t in tqdm(TICKERS, desc="Stock Data"):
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
    df['vol5'] = df['ret1'].rolling(5).std()

    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df['rsi'] = 100 - 100 / (1 + gain / loss)

    ema12 = df['Close'].ewm(12).mean()
    ema26 = df['Close'].ewm(26).mean()
    df['macd_hist'] = (ema12 - ema26) - (ema12 - ema26).ewm(9).mean()

    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_pos'] = (df['Close'] - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)

    atr = pd.concat([df['High'] - df['Low'],
                     abs(df['High'] - df['Close'].shift()),
                     abs(df['Low'] - df['Close'].shift())], axis=1).max(axis=1).rolling(14).mean()
    df['atr'] = atr / df['Close']

    df['vol_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
    df['sp500_ret'] = sp500_ret
    df['nasdaq_ret'] = nasdaq_ret
    df['vix'] = vix_level
    df['future_ret'] = df['Close'].pct_change(horizon).shift(-horizon)
    df['target'] = (df['future_ret'] > 0).astype(int)
    return df.dropna()


FEATURES = ['ret1', 'ret5', 'ret21', 'vol5', 'rsi', 'macd_hist', 'bb_pos', 'atr',
            'vol_ratio', 'sp500_ret', 'nasdaq_ret', 'vix']


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=8, num_layers=3, dropout=0.3):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=SEQ_LEN)
        self.norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.embed(x)
        x = self.pos_enc(x)
        x = self.norm(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.fc(x)


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden=128, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Linear(64, 2)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class RLThresholdOptimizer:
    """Grid-search threshold maximizing Sharpe ratio on validation set."""

    def __init__(self, probs, future_ret, horizon):
        self.probs = probs
        self.future_ret = future_ret
        self.horizon = horizon

    def optimize(self):
        best_sharpe = -np.inf
        best_thresh = 0.5
        for th in np.arange(0.5, 0.85, 0.02):
            pred = np.where(self.probs > th, 1, np.where(self.probs < 1 - th, 0, -1))
            mask = pred != -1
            if mask.sum() < 20:
                continue
            rets = np.where(pred[mask] == 1, self.future_ret[mask], -self.future_ret[mask])
            sharpe = rets.mean() / (rets.std() + 1e-9) * np.sqrt(252 / self.horizon)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_thresh = th
        return best_thresh


results = {}

for H in HORIZONS:
    print(f"\n{'='*60}\nHorizon = {H} days\n{'='*60}")

    X_seq_tr, X_seq_va, X_seq_te = [], [], []
    y_tr, y_va, y_te = [], [], []
    fut_va, fut_te = [], []

    for t in TICKERS:
        df = engineer(stock_close[t], H, sp500_ret, nasdaq_ret, vix_level)
        feat = df[FEATURES].values.astype(np.float32)
        labels = df['target'].values.astype(int)
        future_ret = df['future_ret'].values
        n_tick = len(df)
        tr_end = int(0.7 * n_tick)
        va_end = int(0.85 * n_tick)

        for i in range(SEQ_LEN, tr_end):
            X_seq_tr.append(feat[i - SEQ_LEN:i])
            y_tr.append(labels[i - 1])
        for i in range(tr_end, va_end):
            X_seq_va.append(feat[i - SEQ_LEN:i])
            y_va.append(labels[i - 1])
            fut_va.append(future_ret[i - 1])
        for i in range(va_end, n_tick):
            X_seq_te.append(feat[i - SEQ_LEN:i])
            y_te.append(labels[i - 1])
            fut_te.append(future_ret[i - 1])

    X_tr = np.array(X_seq_tr)
    X_va = np.array(X_seq_va)
    X_te = np.array(X_seq_te)
    y_tr = np.array(y_tr)
    y_va = np.array(y_va)
    y_te = np.array(y_te)
    fut_va = np.array(fut_va)
    fut_te = np.array(fut_te)

    scaler = StandardScaler()
    s = X_tr.shape
    X_tr = scaler.fit_transform(X_tr.reshape(-1, s[-1])).reshape(s)
    X_va = scaler.transform(X_va.reshape(-1, s[-1])).reshape(X_va.shape)
    X_te = scaler.transform(X_te.reshape(-1, s[-1])).reshape(X_te.shape)

    tr_ld = DataLoader(SeqDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=min(12, os.cpu_count() or 4), pin_memory=True,
                       prefetch_factor=4, persistent_workers=True)

    transformer = TransformerModel(len(FEATURES)).to(DEVICE)
    if GPU_COUNT > 1:
        transformer = nn.DataParallel(transformer)
    opt = torch.optim.AdamW(transformer.parameters(), lr=5e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    for epoch in tqdm(range(15), desc=f"H{H} Transformer", leave=False):
        transformer.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            criterion(transformer(xb), yb).backward()
            opt.step()

    transformer.eval()
    with torch.no_grad():
        probs_tf = F.softmax(transformer(torch.tensor(X_te).to(DEVICE)), dim=1)[:, 1].cpu().numpy()
    acc_tf = accuracy_score(y_te, (probs_tf > 0.5).astype(int))

    lstm = LSTMModel(len(FEATURES)).to(DEVICE)
    if GPU_COUNT > 1:
        lstm = nn.DataParallel(lstm)
    opt_lstm = torch.optim.AdamW(lstm.parameters(), lr=5e-4, weight_decay=1e-2)

    for epoch in tqdm(range(15), desc=f"H{H} LSTM", leave=False):
        lstm.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt_lstm.zero_grad()
            criterion(lstm(xb), yb).backward()
            opt_lstm.step()

    lstm.eval()
    with torch.no_grad():
        X_va_t = torch.tensor(X_va).to(DEVICE)
        X_te_t = torch.tensor(X_te).to(DEVICE)
        probs_va_lstm = F.softmax(lstm(X_va_t), dim=1)[:, 1].cpu().numpy()
        probs_te_lstm = F.softmax(lstm(X_te_t), dim=1)[:, 1].cpu().numpy()

    best_th = RLThresholdOptimizer(probs_va_lstm, fut_va, H).optimize()
    y_pred_rl = np.where(
        probs_te_lstm > best_th, 1,
        np.where(probs_te_lstm < 1 - best_th, 0, (probs_te_lstm > 0.5).astype(int))
    )
    acc_lstm_rl = accuracy_score(y_te, y_pred_rl)

    dtrain = xgb.DMatrix(X_tr[:, -1, :], label=y_tr)
    dtest = xgb.DMatrix(X_te[:, -1, :])
    xp = {
        'objective': 'binary:logistic',
        'tree_method': 'hist',
        'max_depth': 6,
        'learning_rate': 0.05,
        'device': 'cuda' if DEVICE.type == 'cuda' else 'cpu'
    }
    xgb_m = xgb.train(xp, dtrain, num_boost_round=150, verbose_eval=False)
    probs_xgb = xgb_m.predict(dtest)
    acc_xgb = accuracy_score(y_te, (probs_xgb > 0.5).astype(int))

    probs_ens = (probs_tf + probs_te_lstm + probs_xgb) / 3
    acc_ens = accuracy_score(y_te, (probs_ens > 0.5).astype(int))

    results[H] = {
        'Transformer': acc_tf,
        'LSTM+RL': acc_lstm_rl,
        'XGBoost': acc_xgb,
        'Ensemble': acc_ens
    }
    print(f"Horizon {H:2d} | TF={acc_tf:.4f} RL={acc_lstm_rl:.4f} XGB={acc_xgb:.4f} ENS={acc_ens:.4f}")

plt.figure(figsize=(10, 5))
for model_name in ['Transformer', 'LSTM+RL', 'XGBoost', 'Ensemble']:
    plt.plot(HORIZONS, [results[h][model_name] for h in HORIZONS], 'o-', label=model_name)
plt.axhline(0.5, color='red', linestyle='--', label='Random Baseline')
plt.xlabel('Horizon (days)')
plt.ylabel('Accuracy')
plt.title('Model Comparison Across Prediction Horizons')
plt.legend()
plt.grid(True)
plt.savefig('modern_comparison.png')
plt.show()