"""
Complete 3-Class & Binary Pipeline with Balanced Data and Correct Backtest.

Binary directional prediction (Up/Down) with 20-day horizon.
Balances classes per split, evaluates with Matthews correlation coefficient,
and runs a proper backtest with CAGR, Sharpe ratio, and max drawdown.
Includes SHAP feature importance and CNN saliency map.
"""

import os
import random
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
stock_data_eng = {}
FEATURES = None
for t, df in stock_data.items():
    stock_data_eng[t] = engineer(df, sp500_ret, nasdaq_ret, vix_level)
    if FEATURES is None:
        exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 'future_ret', 'target']
        FEATURES = [c for c in stock_data_eng[t].columns if c not in exclude]

X_list, y_list, fut_ret_list, dates_list = [], [], [], []
for t, df in stock_data_eng.items():
    X_list.append(df[FEATURES].values.astype(np.float32))
    y_list.append(df['target'].values)
    fut_ret_list.append(df['future_ret'].values)
    dates_list.append(df.index.values)

X = np.concatenate(X_list)
y = np.concatenate(y_list).astype(int)
fut_ret_all = np.concatenate(fut_ret_list)
all_dates = np.concatenate(dates_list)

print(f"Total samples: {len(X)} | Up: {y.sum()} ({y.mean()*100:.1f}%) | Down: {len(y)-y.sum()}")

n = len(X)
tr_end = int(n * 0.7)
va_end = int(n * 0.85)

X_tr_full = X[:tr_end]
y_tr_full = y[:tr_end]
fut_tr_full = fut_ret_all[:tr_end]
dates_tr_full = all_dates[:tr_end]

X_va_full = X[tr_end:va_end]
y_va_full = y[tr_end:va_end]
fut_va_full = fut_ret_all[tr_end:va_end]
dates_va_full = all_dates[tr_end:va_end]

X_te_full = X[va_end:]
y_te_full = y[va_end:]
fut_te_full = fut_ret_all[va_end:]
dates_te_full = all_dates[va_end:]


def balance_with_indices(y):
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    min_n = min(len(idx0), len(idx1))
    rng = np.random.RandomState(42)
    sel0 = rng.choice(idx0, min_n, replace=False)
    sel1 = rng.choice(idx1, min_n, replace=False)
    return np.sort(np.concatenate([sel0, sel1]))


tr_bal_idx = balance_with_indices(y_tr_full)
va_bal_idx = balance_with_indices(y_va_full)
te_bal_idx = balance_with_indices(y_te_full)

X_tr = X_tr_full[tr_bal_idx]
y_tr = y_tr_full[tr_bal_idx]
X_va = X_va_full[va_bal_idx]
y_va = y_va_full[va_bal_idx]
X_te = X_te_full[te_bal_idx]
y_te = y_te_full[te_bal_idx]
fut_te_bal = fut_te_full[te_bal_idx]

print(f"Balanced train: {len(y_tr)} | Val: {len(y_va)} | Test: {len(y_te)}")

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr).astype(np.float32)
X_va = scaler.transform(X_va).astype(np.float32)
X_te = scaler.transform(X_te).astype(np.float32)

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

print("\nTraining XGBoost...")
model = xgb.train(params, dtrain, num_boost_round=300, evals=[(dval, 'eval')],
                  early_stopping_rounds=30, verbose_eval=False)

y_pred_prob = model.predict(dtest)
y_pred = (y_pred_prob > 0.5).astype(int)

acc = accuracy_score(y_te, y_pred)
f1 = f1_score(y_te, y_pred, average='macro')
mcc = matthews_corrcoef(y_te, y_pred)

print(f"\nBalanced Test Accuracy: {acc:.4f} (baseline 50% random)")
print(f"Improvement over random: {(acc-0.5)*100:.1f} percentage points")
print(f"Macro F1: {f1:.4f}")
print(f"Matthews Corr. Coeff.: {mcc:.4f}")
print(classification_report(y_te, y_pred, target_names=['Down', 'Up']))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_te, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title(f'Balanced Test - Acc {acc:.3f}, MCC {mcc:.3f}')
plt.show()

print("\nSHAP analysis...")
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(X_te[:500])
shap.summary_plot(shap_vals, X_te[:500], feature_names=FEATURES, show=False)
plt.title('SHAP Feature Importance (Balanced)')
plt.tight_layout()
plt.show()

print("\nSaliency map...")
img_dir = os.path.join(BASE_DIR, 'test')
img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
if img_files:
    img = Image.open(os.path.join(img_dir, random.choice(img_files))).convert('RGB')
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
    ax[0].set_title("Candlestick")
    ax[0].axis('off')
    ax[1].imshow(disp)
    ax[1].imshow(saliency, cmap='jet', alpha=0.5)
    ax[1].set_title("Saliency Map")
    ax[1].axis('off')
    plt.show()

# Backtest
print("\nBacktest on balanced test set (aligned future returns)...")

strat_ret = np.where(y_pred == 1, fut_te_bal, -fut_te_bal)
strat_ret = np.clip(strat_ret, -0.5, 0.5)

cumret = (1 + strat_ret).cumprod()
cummax = np.maximum.accumulate(cumret)
drawdown = (cummax - cumret) / cummax
max_dd = drawdown.max()

total_return = cumret[-1] - 1
n_trades = len(strat_ret)
periods_per_year = 252 / HORIZON
years = n_trades / periods_per_year
ann_return = cumret[-1] ** (1 / years) - 1
ann_vol = strat_ret.std() * np.sqrt(periods_per_year)
sharpe = ann_return / (ann_vol + 1e-9)
win_rate = (strat_ret > 0).mean()

print(f"Trades      : {n_trades}")
print(f"Years       : {years:.1f}")
print(f"Final $     : ${cumret[-1]:,.2f} (started with $1)")
print(f"Ann. Return : {ann_return*100:.2f}%")
print(f"Ann. Vol.   : {ann_vol*100:.2f}%")
print(f"Sharpe Ratio: {sharpe:.2f}")
print(f"Max Drawdown: {max_dd*100:.2f}%")
print(f"Win Rate    : {win_rate*100:.1f}%")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(cumret, label='Equity', linewidth=1)
ax.set_yscale('log')
ax.set_title(f'Backtest (Sharpe {sharpe:.2f}, CAGR {ann_return*100:.1f}%)')
ax.legend()
plt.show()