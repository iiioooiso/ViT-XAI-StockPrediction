"""
XGBoost + Confidence Filter + SHAP + CNN Saliency Map.

20-day directional prediction on US large-cap stocks (2000-2026).
Confidence filtering on prediction probabilities improves accuracy on kept samples.
Includes SHAP feature importance and CNN saliency map for interpretability.
"""

import os
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import shap
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

TICKERS = ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "CSCO", "ORCL", "QCOM", "CRM", "ADBE",
           "JPM", "BAC", "WFC", "XOM", "CVX", "JNJ", "PFE", "WMT", "TGT", "HD"]
START, END = "2000-01-01", "2026-04-26"
HORIZON = 20

print("Downloading stocks...")
data = {}
for t in tqdm(TICKERS, desc="Stocks"):
    df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
    if df.empty:
        continue
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    if len(df) > 1000:
        data[t] = df

closes = pd.DataFrame({t: data[t]['Close'] for t in data})
market_ret = closes.mean(axis=1).pct_change()


def engineer(df, market_ret):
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
    df['macd'] = (ema12 - ema26) - (ema12 - ema26).ewm(9).mean()

    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_pos'] = (df['Close'] - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)

    atr = pd.concat([df['High'] - df['Low'],
                     abs(df['High'] - df['Close'].shift()),
                     abs(df['Low'] - df['Close'].shift())], axis=1).max(axis=1).rolling(14).mean()
    df['atr'] = atr / df['Close']

    df['vol_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
    df['market_ret'] = market_ret
    df['future_ret'] = df['Close'].pct_change(HORIZON).shift(-HORIZON)
    df['target'] = (df['future_ret'] > 0).astype(int)
    return df.dropna()


FEATURES = []
for t, df in tqdm(data.items(), desc="Engineering"):
    data[t] = engineer(df, market_ret)
    if not FEATURES:
        exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 'future_ret', 'target']
        FEATURES = [c for c in data[t].columns if c not in exclude]
print(f"Features: {len(FEATURES)}")

X, y = [], []
for t, df in data.items():
    X.append(df[FEATURES].values.astype(np.float32))
    y.append(df['target'].values)
X = np.concatenate(X)
y = np.concatenate(y)
print(f"Samples: {len(X)} | Up: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")

n = len(X)
t_end, v_end = int(n * 0.7), int(n * 0.85)
X_tr, y_tr = X[:t_end], y[:t_end]
X_va, y_va = X[t_end:v_end], y[t_end:v_end]
X_te, y_te = X[v_end:], y[v_end:]

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr).astype(np.float32)
X_va = scaler.transform(X_va).astype(np.float32)
X_te = scaler.transform(X_te).astype(np.float32)

cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_tr)
sample_weights = cw[y_tr]

print("Training XGBoost...")
dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=sample_weights)
dval = xgb.DMatrix(X_va, label=y_va)
dtest = xgb.DMatrix(X_te)

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'tree_method': 'hist',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 42,
    'verbosity': 0
}

model_xgb = xgb.train(params, dtrain, num_boost_round=500,
                       evals=[(dtrain, 'train'), (dval, 'eval')],
                       early_stopping_rounds=20, verbose_eval=False)

y_pred_prob = model_xgb.predict(dtest)
y_pred = (y_pred_prob > 0.5).astype(int)

te_acc = accuracy_score(y_te, y_pred)
te_f1 = f1_score(y_te, y_pred, average='macro')
print(f"\nXGBoost (all test) Accuracy: {te_acc:.4f} F1: {te_f1:.4f}")

high_conf_mask = (y_pred_prob > 0.55) | (y_pred_prob < 0.45)
y_te_filt = y_te[high_conf_mask]
y_pred_filt = y_pred[high_conf_mask]
acc_filt = accuracy_score(y_te_filt, y_pred_filt)
print(f"   Confident subset accuracy: {acc_filt:.4f} (kept {high_conf_mask.sum()} of {len(y_te)} samples)")
print(classification_report(y_te_filt, y_pred_filt, target_names=['Down', 'Up']))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_te_filt, y_pred_filt), annot=True, fmt='d', cmap='Blues')
plt.title(f'Confident Predictions (Acc {acc_filt:.3f})')
plt.savefig('/kaggle/working/confident_cm.png')
plt.show()

print("SHAP analysis...")
explainer = shap.TreeExplainer(model_xgb)
shap_values = explainer.shap_values(X_te[:1000])

plt.figure(figsize=(8, 6))
shap.summary_plot(shap_values, X_te[:1000], feature_names=FEATURES, show=False)
plt.title('SHAP Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig('/kaggle/working/shap_summary.png', bbox_inches='tight')
plt.show()

img_dir = "/kaggle/input/datasets/iiioooiso/data-2/candlestick_dataset/train"
img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
sample_img_path = os.path.join(img_dir, random.choice(img_files))

img = Image.open(sample_img_path).convert('RGB')
img_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])(img).unsqueeze(0).to(DEVICE)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


cnn = SimpleCNN().to(DEVICE)
cnn.eval()

img_input = img_tensor.clone().requires_grad_()
output = cnn(img_input)
target = output.argmax(dim=1)
output[0, target].backward()
saliency = img_input.grad.abs().max(dim=1)[0].squeeze().cpu().detach().numpy()

inv_norm = transforms.Normalize(
    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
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

print(f"Final pipeline complete. Confident accuracy: {acc_filt:.1%}")