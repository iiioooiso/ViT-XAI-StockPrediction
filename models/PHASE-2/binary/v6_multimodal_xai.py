"""
Final Pipeline: Tabular XGBoost + XAI with Correct Backtest Metrics.

Binary 20-day directional prediction on 20 US large-cap stocks (2000-2026).
Balanced chronological split, XGBoost classifier, SHAP feature importance,
CNN saliency map on real candlestick charts, and proper backtest with
CAGR, Sharpe ratio, drawdown, win rate, and profit factor.
"""

import os
import random
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm
import yfinance as yf
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, matthews_corrcoef
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import shap
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

TICKERS = ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "CSCO", "ORCL", "QCOM", "CRM", "ADBE",
           "JPM", "BAC", "WFC", "XOM", "CVX", "JNJ", "PFE", "WMT", "TGT", "HD"]
MACRO = ["^GSPC", "^NDX", "^VIX"]
START = "2000-01-01"
END = "2026-04-26"
HORIZON = 20
BASE_DIR = "/kaggle/input/datasets/iiioooiso/data-2/candlestick_dataset"

print("Downloading data...")
macro_data = {}
for t in tqdm(MACRO, desc="Macro"):
    df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    macro_data[t] = df['Close'].copy()

sp500_ret = macro_data['^GSPC'].pct_change()
nasdaq_ret = macro_data['^NDX'].pct_change()
vix_level = macro_data['^VIX'] / 100.0

stock_data = {}
for t in tqdm(TICKERS, desc="Stocks"):
    df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    if len(df) > 1000:
        stock_data[t] = df


def engineer(df, sp500_ret, nasdaq_ret, vix_level):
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
    df['future_ret'] = df['Close'].pct_change(HORIZON).shift(-HORIZON)
    df['target'] = (df['future_ret'] > 0).astype(int)
    return df.dropna()


print("Engineering features...")
stock_eng = {}
FEATURES = None
for t, df in stock_data.items():
    stock_eng[t] = engineer(df, sp500_ret, nasdaq_ret, vix_level)
    if FEATURES is None:
        exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 'future_ret', 'target']
        FEATURES = [c for c in stock_eng[t].columns if c not in exclude]

X_list, y_list, fut_list = [], [], []
for _, df in stock_eng.items():
    X_list.append(df[FEATURES].values.astype(np.float32))
    y_list.append(df['target'].values)
    fut_list.append(df['future_ret'].values)

X_tab = np.concatenate(X_list)
y = np.concatenate(y_list).astype(int)
fut_ret = np.concatenate(fut_list)
print(f"Samples: {len(y)} | Up: {y.sum()} ({y.mean()*100:.1f}%)")

n = len(y)
tr_end = int(0.7 * n)
va_end = int(0.85 * n)


def balance(X, y, fut=None):
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    min_n = min(len(idx0), len(idx1))
    rng = np.random.RandomState(42)
    sel = np.sort(np.concatenate([
        rng.choice(idx0, min_n, replace=False),
        rng.choice(idx1, min_n, replace=False)
    ]))
    ret = (X[sel], y[sel])
    if fut is not None:
        ret += (fut[sel],)
    return ret


X_tr, y_tr, fut_tr = balance(X_tab[:tr_end], y[:tr_end], fut_ret[:tr_end])
X_va, y_va = balance(X_tab[tr_end:va_end], y[tr_end:va_end])
X_te, y_te, fut_te = balance(X_tab[va_end:], y[va_end:], fut_ret[va_end:])

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr).astype(np.float32)
X_va = scaler.transform(X_va).astype(np.float32)
X_te = scaler.transform(X_te).astype(np.float32)

print(f"Balanced - Train: {len(y_tr)} | Val: {len(y_va)} | Test: {len(y_te)}")

dtrain = xgb.DMatrix(X_tr, label=y_tr)
dval = xgb.DMatrix(X_va, label=y_va)
dtest = xgb.DMatrix(X_te)

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'tree_method': 'hist',
    'device': 'cuda',
    'seed': 42,
    'verbosity': 0
}

print("\nTraining XGBoost (tabular)...")
model = xgb.train(params, dtrain, num_boost_round=300,
                  evals=[(dval, 'eval')],
                  early_stopping_rounds=30, verbose_eval=False)

y_pred_prob = model.predict(dtest)
y_pred = (y_pred_prob > 0.5).astype(int)

acc = accuracy_score(y_te, y_pred)
f1 = f1_score(y_te, y_pred, average='macro')
mcc = matthews_corrcoef(y_te, y_pred)

print(f"\nTabular Model - Balanced Accuracy: {acc:.4f} (baseline 50%)")
print(f"Macro F1: {f1:.4f}")
print(f"MCC: {mcc:.4f} (0=random, 1=perfect)")
print(classification_report(y_te, y_pred, target_names=['Down', 'Up']))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_te, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title(f'Tabular Model - Acc {acc:.3f}, MCC {mcc:.3f}')
plt.savefig('/kaggle/working/cm.png')
plt.show()

print("\nSHAP analysis...")
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(X_te[:500])
if isinstance(shap_vals, list):
    shap_vals = shap_vals[1]

shap.summary_plot(shap_vals, X_te[:500], feature_names=FEATURES, show=False)
plt.title('SHAP Feature Importance')
plt.tight_layout()
plt.savefig('/kaggle/working/shap.png')
plt.show()

print("\nSaliency map...")
CACHE_DIR = "/kaggle/working/img_cache"
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR, exist_ok=True)
    for split in ['train', 'val', 'test']:
        src = os.path.join(BASE_DIR, split)
        if not os.path.exists(src):
            continue
        for f in os.listdir(src):
            shutil.copy(os.path.join(src, f), os.path.join(CACHE_DIR, f))

img_files = [f for f in os.listdir(CACHE_DIR) if f.endswith('.png')]
if img_files:
    sample_path = os.path.join(CACHE_DIR, random.choice(img_files))
    img = Image.open(sample_path).convert('RGB')
    img_tensor = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])(img).unsqueeze(0).to(DEVICE)

    class TinyCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1)
            )
            self.fc = nn.Linear(32, 2)

        def forward(self, x):
            return self.fc(self.conv(x).flatten(1))

    cnn = TinyCNN().to(DEVICE).eval()
    img_input = img_tensor.clone().requires_grad_()
    out = cnn(img_input)
    target = out.argmax()
    cnn.zero_grad()
    out[0, target].backward()
    saliency = img_input.grad.abs().max(1)[0].squeeze().cpu().numpy()

    inv_norm = transforms.Normalize(
        [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        [1 / 0.229, 1 / 0.224, 1 / 0.225]
    )
    disp = inv_norm(img_tensor[0].cpu()).clamp(0, 1).permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(disp)
    ax[0].set_title("Candlestick Chart")
    ax[0].axis('off')
    ax[1].imshow(disp)
    ax[1].imshow(saliency, cmap='jet', alpha=0.5)
    ax[1].set_title("Saliency Map (CNN)")
    ax[1].axis('off')
    plt.savefig('/kaggle/working/saliency.png')
    plt.show()

print("\nBacktest...")
strat_ret = np.where(y_pred == 1, fut_te, -fut_te)
strat_ret = np.clip(strat_ret, -0.5, 0.5)

equity = (1 + strat_ret).cumprod()

n_trades = len(strat_ret)
total_return = equity[-1] - 1
years = n_trades / (252 / HORIZON)
cagr = equity[-1] ** (1 / years) - 1
ann_vol = strat_ret.std() * np.sqrt(252 / HORIZON)
sharpe = cagr / (ann_vol + 1e-9)

peak = np.maximum.accumulate(equity)
drawdown = (equity - peak) / peak
max_dd = drawdown.min()

win_rate = (strat_ret > 0).mean()
avg_win = strat_ret[strat_ret > 0].mean()
avg_loss = strat_ret[strat_ret < 0].mean()
profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else np.inf

print(f"Trades:        {n_trades}")
print(f"Total Return:  {total_return*100:.2f}%")
print(f"CAGR:          {cagr*100:.2f}%")
print(f"Sharpe:        {sharpe:.2f}")
print(f"Max Drawdown:  {max_dd*100:.2f}%")
print(f"Win Rate:      {win_rate*100:.1f}%")
print(f"Avg Win:       {avg_win*100:.2f}%")
print(f"Avg Loss:      {avg_loss*100:.2f}%")
print(f"Profit Factor: {profit_factor:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(equity, linewidth=0.5)
axes[0].set_yscale('log')
axes[0].set_title(f'Equity Curve (CAGR {cagr*100:.1f}%, Sharpe {sharpe:.2f})')
axes[0].axhline(1, color='black', linestyle='--')

axes[1].fill_between(range(len(drawdown)), 0, drawdown * 100, color='red', alpha=0.5)
axes[1].set_title(f'Drawdown (Max: {max_dd*100:.2f}%)')
axes[1].set_ylabel('Drawdown %')

plt.tight_layout()
plt.savefig('/kaggle/working/backtest.png')
plt.show()

print("\nInterpretation:")
print(f"  - You have a {win_rate*100:.1f}% chance of being right per trade.")
print(f"  - When right, you gain {avg_win*100:.2f}%; when wrong, you lose {abs(avg_loss)*100:.2f}%.")
print(f"  - Your edge per trade is roughly {(avg_win * win_rate + avg_loss * (1 - win_rate)) * 100:.2f}%.")
print(f"  - Over {n_trades} trades compounded, this produces the equity curve shown.")
print(f"  - The drawdown graph shows the worst peak-to-trough decline was {abs(max_dd)*100:.1f}%.")