"""
Binary Time-Series Classification (Up vs Down) with 1D CNN + Transformer.

Skips neutral price movements to focus on directional signals.
Uses Optuna for hyperparameter tuning with time-based chronological splits.
Model: 1D CNN stem + Transformer encoder + classification head.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {DEVICE}")
if DEVICE.type == 'cuda':
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM",
    "V", "WMT", "JNJ", "PG", "MA", "HD", "DIS", "NFLX", "ADBE", "CRM",
    "AMD", "INTC", "PYPL", "COST", "NKE", "BAC", "XOM", "CVX", "PFE"
]
PERIOD = "2y"
INTERVAL = "1h"
WINDOW_SIZE = 20
PREDICT_HORIZON = 1
THRESHOLD = 0.01
DROP_NEUTRAL = True

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

FEATURE_COLS = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA20', 'RSI14']

BATCH_SIZE = 256
NUM_EPOCHS = 30
EARLY_STOP_PATIENCE = 10
N_TRIALS = 20
NUM_WORKERS = 4


def add_indicators(df):
    df = df.copy()
    df['MA20'] = df['Close'].rolling(20).mean()
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['RSI14'] = 100 - (100 / (1 + rs))
    return df.dropna()


def fetch_data(tickers, period, interval):
    data = {}
    for ticker in tqdm(tickers, desc="Downloading data"):
        try:
            df = yf.download(ticker, period=period, interval=interval,
                             auto_adjust=False, progress=False)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna()
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df = df.dropna()
            df.index = pd.to_datetime(df.index)
            df = add_indicators(df)
            if len(df) > WINDOW_SIZE + PREDICT_HORIZON:
                data[ticker] = df
        except Exception as e:
            logger.warning(f"{ticker} download failed: {e}")
    return data


def create_sequences(data_dict):
    X, y, timestamps = [], [], []
    for ticker, df in data_dict.items():
        for i in range(len(df) - WINDOW_SIZE - PREDICT_HORIZON):
            window = df.iloc[i:i + WINDOW_SIZE][FEATURE_COLS].values
            future_close = df.iloc[i + WINDOW_SIZE + PREDICT_HORIZON - 1]['Close']
            current_close = df.iloc[i + WINDOW_SIZE - 1]['Close']
            pct_change = (future_close - current_close) / current_close

            if pct_change > THRESHOLD:
                label = 1
            elif pct_change < -THRESHOLD:
                label = 0
            else:
                if DROP_NEUTRAL:
                    continue
                label = 2

            X.append(window)
            y.append(label)
            timestamps.append(df.index[i + WINDOW_SIZE - 1])
    return np.array(X, dtype=np.float32), np.array(y), timestamps


def split_time_based(X, y, timestamps, train_r, val_r, test_r):
    sorted_idx = np.argsort(timestamps)
    X, y = X[sorted_idx], y[sorted_idx]
    n = len(X)
    train_end = int(n * train_r)
    val_end = int(n * (train_r + val_r))
    return (X[:train_end], y[:train_end]), (X[train_end:val_end], y[train_end:val_end]), (X[val_end:], y[val_end:])


class OHLCVDataset(Dataset):
    def __init__(self, X, y, scaler=None, fit_scaler=False):
        if fit_scaler:
            n_samples, window, n_feats = X.shape
            X_flat = X.reshape(-1, n_feats)
            self.scaler = StandardScaler().fit(X_flat)
        else:
            self.scaler = scaler
        X_scaled = self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
        self.X = torch.tensor(X_scaled, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class TimeSeriesClassifier(nn.Module):
    """1D CNN stem followed by a Transformer encoder and classification head."""

    def __init__(self, input_dim, num_classes, d_model=128, num_heads=4,
                 num_layers=2, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(16)
        self.pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        x = x + self.pos_embed
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.head(x)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        _, preds = out.max(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item() * x.size(0)
        _, preds = out.max(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


def objective(trial, train_loader, val_loader, input_dim, num_classes, class_weights):
    d_model = trial.suggest_categorical('d_model', [64, 128, 256])
    num_layers = trial.suggest_int('num_layers', 1, 3)
    num_heads = trial.suggest_categorical('num_heads', [4, 8]) if d_model % 4 == 0 else 4
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    lr = trial.suggest_float('lr', 1e-4, 1e-3, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    model = TimeSeriesClassifier(input_dim, num_classes, d_model, num_heads, num_layers, dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_acc = 0
    patience = 0
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_acc)
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                break
    return best_val_acc


def main():
    logger.info("Fetching data...")
    data_dict = fetch_data(TICKERS, PERIOD, INTERVAL)
    logger.info(f"Data downloaded for {len(data_dict)} tickers.")

    X, y, timestamps = create_sequences(data_dict)
    logger.info(f"Total sequences: {len(X)} | Class distribution: {np.bincount(y)}")

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_time_based(
        X, y, timestamps, TRAIN_RATIO, VAL_RATIO, TEST_RATIO
    )
    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    train_ds = OHLCVDataset(X_train, y_train, fit_scaler=True)
    scaler = train_ds.scaler
    val_ds = OHLCVDataset(X_val, y_val, scaler=scaler)
    test_ds = OHLCVDataset(X_test, y_test, scaler=scaler)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=True)

    input_dim = X.shape[-1]
    num_classes = len(np.unique(y_train))
    logger.info(f"Number of classes: {num_classes}")

    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.numpy()}")

    logger.info("Starting Optuna hyperparameter optimization...")
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    study.optimize(
        lambda trial: objective(trial, train_loader, val_loader, input_dim, num_classes, class_weights),
        n_trials=N_TRIALS,
        show_progress_bar=True
    )

    logger.info(f"\nBest trial: Value={study.best_value:.4f}, Params={study.best_params}")

    best_params = study.best_params
    model = TimeSeriesClassifier(
        input_dim, num_classes,
        d_model=best_params['d_model'],
        num_heads=best_params['num_heads'],
        num_layers=best_params['num_layers'],
        dropout=best_params['dropout']
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = optim.AdamW(model.parameters(), lr=best_params['lr'], weight_decay=best_params['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_acc = 0
    best_model_state = None
    patience = 0
    logger.info("\nTraining final model...")
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_acc)
        logger.info(f"Epoch {epoch+1:2d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_model_state)

    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    logger.info(f"\n{'='*50}")
    logger.info(f"FINAL TEST ACCURACY: {test_acc:.4f}")
    logger.info(f"{'='*50}")

    target_names = ['Down', 'Up'] if num_classes == 2 else ['Down', 'Neutral', 'Up']
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, test_preds, average=None, labels=np.unique(test_labels)
    )
    for i, cls in enumerate(target_names):
        if i < len(precision):
            logger.info(f"  {cls}: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}")

    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix (Test Acc: {test_acc:.3f})')
    plt.savefig('confusion_matrix_binary.png', dpi=100, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()