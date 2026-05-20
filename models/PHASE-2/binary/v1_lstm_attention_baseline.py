"""
Next-5-Day Direction Prediction with LSTM + Attention.

Binary classification: predict whether Close[t+5] > Close[t] using a
30-day historical window of engineered OHLCV features and market data.
Chronological split across 20 large-cap US stocks (2000-2026).
"""

import os
import logging
import time
import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

OUT_DIR = "/kaggle/working/stock_direction"
os.makedirs(OUT_DIR, exist_ok=True)

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD", "INTC", "CSCO", "ORCL", "QCOM", "CRM", "ADBE",
    "JPM", "BAC", "WFC", "XOM", "CVX", "JNJ", "PFE", "WMT", "TGT", "HD"
]
MARKET = "^GSPC"
START = "2000-01-01"
END = "2026-04-26"

WINDOW = 30
HORIZON = 5
STEP = 5

BATCH = 128
EPOCHS = 40
LR = 1e-3

FEATURES = [
    'ret1', 'ret5', 'ret20', 'vol5', 'vol20',
    'rsi', 'macd_hist', 'bb_width', 'bb_pos', 'atr_pct',
    'vol_ratio', 'trend', 'close_z', 'body', 'sp500_ret'
]

logger.info("Downloading data...")
all_data = {}
for t in TICKERS + [MARKET]:
    try:
        df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
        if df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        df.index = pd.to_datetime(df.index)
        if len(df) > 1000:
            all_data[t] = df
            logger.info(f"  {t}: {len(df)} days")
    except Exception as e:
        logger.warning(f"  {t} failed: {e}")
    time.sleep(0.3)
logger.info(f"Downloaded {len(all_data)} tickers")

sp500_ret = all_data[MARKET]['Close'].pct_change()


def engineer_features(df):
    df = df.copy()
    df['ret1'] = df['Close'].pct_change()
    df['ret5'] = df['Close'].pct_change(5)
    df['ret20'] = df['Close'].pct_change(20)
    df['vol5'] = df['ret1'].rolling(5).std()
    df['vol20'] = df['ret1'].rolling(20).std()

    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - 100 / (1 + gain / loss)

    ema12 = df['Close'].ewm(12).mean()
    ema26 = df['Close'].ewm(26).mean()
    df['macd_hist'] = (ema12 - ema26) - (ema12 - ema26).ewm(9).mean()

    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_width'] = (bb_std * 4) / bb_mid
    df['bb_pos'] = (df['Close'] - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)

    h_l = df['High'] - df['Low']
    h_c = abs(df['High'] - df['Close'].shift())
    l_c = abs(df['Low'] - df['Close'].shift())
    atr = pd.concat([h_l, h_c, l_c], axis=1).max(axis=1).rolling(14).mean()
    df['atr_pct'] = atr / df['Close'] * 100

    df['vol_ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-9)

    ma5 = df['Close'].rolling(5).mean()
    ma20 = df['Close'].rolling(20).mean()
    df['trend'] = (ma5 - ma20) / (ma20 + 1e-9) * 100
    df['close_z'] = (df['Close'] - ma20) / (atr + 0.001)

    hl_range = df['High'] - df['Low'] + 0.001
    df['body'] = abs(df['Close'] - df['Open']) / hl_range

    df['sp500_ret'] = sp500_ret

    df['future_close'] = df['Close'].shift(-HORIZON)
    df['target'] = (df['future_close'] > df['Close']).astype(int)
    return df.dropna()


X_list, y_list = [], []
for t in TICKERS:
    if t not in all_data:
        continue
    df = engineer_features(all_data[t])
    avail = [f for f in FEATURES if f in df.columns]
    max_i = len(df) - WINDOW - HORIZON
    for i in range(0, max_i, STEP):
        seq = df.iloc[i:i + WINDOW][avail].values.astype(np.float32)
        lbl = int(df.iloc[i + WINDOW - 1]['target'])
        X_list.append(seq)
        y_list.append(lbl)

X = np.stack(X_list)
y = np.array(y_list)
logger.info(f"Total samples: {len(X)} | Up: {y.sum()} Down: {len(y) - y.sum()}")

n = len(X)
train_end = int(n * 0.7)
val_end = int(n * 0.85)
X_train, y_train = X[:train_end], y[:train_end]
X_val, y_val = X[train_end:val_end], y[train_end:val_end]
X_test, y_test = X[val_end:], y[val_end:]

scaler = StandardScaler()
orig_shape = X_train.shape
X_train_flat = X_train.reshape(-1, X_train.shape[-1])
scaler.fit(X_train_flat)


def scale(arr):
    s = arr.shape
    return scaler.transform(arr.reshape(-1, s[-1])).reshape(s).astype(np.float32)


X_train = scale(X_train)
X_val = scale(X_val)
X_test = scale(X_test)

logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


train_ds = SeqDataset(X_train, y_train)
val_ds = SeqDataset(X_val, y_val)
test_ds = SeqDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)


class LSTM_Attention(nn.Module):
    """Bidirectional LSTM with additive attention and MLP classifier."""

    def __init__(self, input_dim, hidden=128, layers=2, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, layers, batch_first=True,
                            dropout=0.3, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(hidden * 2, 64), nn.Tanh(), nn.Linear(64, 1))
        self.cls = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        w = F.softmax(self.attn(out).squeeze(-1), dim=1)
        c = torch.sum(out * w.unsqueeze(-1), dim=1)
        return self.cls(c)


model = LSTM_Attention(len(FEATURES)).to(DEVICE)
logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

best_f1 = 0
best_path = os.path.join(OUT_DIR, "best_model.pt")
patience = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    t_loss, t_pred, t_true = 0, [], []
    for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        t_loss += loss.item()
        t_pred.extend(out.argmax(1).cpu().numpy())
        t_true.extend(yb.cpu().numpy())
    t_f1 = f1_score(t_true, t_pred, average='macro')

    model.eval()
    v_loss, v_pred, v_true = 0, [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            v_loss += criterion(out, yb).item()
            v_pred.extend(out.argmax(1).cpu().numpy())
            v_true.extend(yb.cpu().numpy())
    v_f1 = f1_score(v_true, v_pred, average='macro')
    scheduler.step()

    logger.info(f"E{epoch:2d} | T loss {t_loss/len(train_loader):.4f} T F1 {t_f1:.4f} | V F1 {v_f1:.4f}")

    if v_f1 > best_f1 + 0.002:
        best_f1 = v_f1
        torch.save(model.state_dict(), best_path)
        patience = 0
    else:
        patience += 1
        if patience >= 12:
            break

model.load_state_dict(torch.load(best_path))
model.eval()
test_pred, test_true = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        out = model(xb.to(DEVICE))
        test_pred.extend(out.argmax(1).cpu().numpy())
        test_true.extend(yb.numpy())

acc = (np.array(test_pred) == np.array(test_true)).mean()
f1 = f1_score(test_true, test_pred, average='macro')
print(f"\n{'='*50}\nTest Accuracy: {acc:.4f}  F1: {f1:.4f}")
print(classification_report(test_true, test_pred, target_names=['Down', 'Up']))

cm = confusion_matrix(test_true, test_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
plt.title(f'Confusion Matrix (Acc {acc:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cm.png"))
plt.show()

logger.info("Done.")