"""
Optimized Backtest with Top-N Signals, Confidence Filtering, and Stop-Loss/Take-Profit.

Tests multiple prediction horizons (1, 3, 5, 10, 20 days) with XGBoost.
Applies trade filtering: minimum confidence threshold, no-trade zone,
top-N signal selection per period, and per-trade stop-loss/take-profit.
Reports predictive accuracy and risk-adjusted backtest metrics.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
import yfinance as yf
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
import matplotlib.pyplot as plt
import torch
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

TICKERS = ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "CSCO", "ORCL", "QCOM", "CRM", "ADBE",
           "JPM", "BAC", "WFC", "XOM", "CVX", "JNJ", "PFE", "WMT", "TGT", "HD"]
MACRO = ["^GSPC", "^NDX", "^VIX"]
START = "2000-01-01"
END = "2026-04-26"
HORIZONS = [1, 3, 5, 10, 20]

POSITION_SIZE = 0.01
TRANSACTION_COST = 0.0005
MIN_CONFIDENCE = 0.75
NO_TRADE_ZONE = 0.15
TOP_N_SIGNALS = 5
STOP_LOSS_FRAC = 0.005
TAKE_PROFIT_FRAC = 0.02

FEATURES = ['ret1', 'ret5', 'ret21', 'vol5', 'rsi', 'macd_hist', 'bb_pos', 'atr',
            'vol_ratio', 'sp500_ret', 'nasdaq_ret', 'vix']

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


results = {}

for H in HORIZONS:
    print(f"\n{'='*60}\nHorizon = {H} days\n{'='*60}")

    X_list, y_list, fut_list = [], [], []
    for t in TICKERS:
        df = engineer(stock_close[t], H, sp500_ret, nasdaq_ret, vix_level)
        X_list.append(df[FEATURES].values.astype(np.float32))
        y_list.append(df['target'].values)
        fut_list.append(df['future_ret'].values)

    X = np.concatenate(X_list)
    y = np.concatenate(y_list).astype(int)
    fut_ret = np.concatenate(fut_list)

    n = len(y)
    tr_end = int(0.7 * n)
    va_end = int(0.85 * n)

    X_tr_full, y_tr_full = X[:tr_end], y[:tr_end]
    X_va_full, y_va_full = X[tr_end:va_end], y[tr_end:va_end]
    X_te_full, y_te_full, fut_te_full = X[va_end:], y[va_end:], fut_ret[va_end:]


    def balance(X, y):
        idx0 = np.where(y == 0)[0]
        idx1 = np.where(y == 1)[0]
        min_n = min(len(idx0), len(idx1))
        rng = np.random.RandomState(42)
        sel = np.sort(np.concatenate([
            rng.choice(idx0, min_n, replace=False),
            rng.choice(idx1, min_n, replace=False)
        ]))
        return X[sel], y[sel]


    X_tr_bal, y_tr_bal = balance(X_tr_full, y_tr_full)
    X_va_bal, y_va_bal = balance(X_va_full, y_va_full)
    X_te_bal, y_te_bal = balance(X_te_full, y_te_full)

    scaler = StandardScaler()
    X_tr_bal = scaler.fit_transform(X_tr_bal).astype(np.float32)
    X_va_bal = scaler.transform(X_va_bal).astype(np.float32)
    X_te_bal = scaler.transform(X_te_bal).astype(np.float32)

    dtrain = xgb.DMatrix(X_tr_bal, label=y_tr_bal)
    dval = xgb.DMatrix(X_va_bal, label=y_va_bal)

    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 8,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'tree_method': 'hist',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'seed': 42,
        'verbosity': 0
    }

    model = xgb.train(params, dtrain, num_boost_round=300, evals=[(dval, 'eval')],
                      early_stopping_rounds=30, verbose_eval=False)

    dtest_bal = xgb.DMatrix(X_te_bal)
    y_pred_bal = (model.predict(dtest_bal) > 0.5).astype(int)

    acc_bal = accuracy_score(y_te_bal, y_pred_bal)
    f1_bal = f1_score(y_te_bal, y_pred_bal, average='macro')
    mcc_bal = matthews_corrcoef(y_te_bal, y_pred_bal)
    print(f"Balanced Accuracy: {acc_bal:.4f}   Macro F1: {f1_bal:.4f}   MCC: {mcc_bal:.4f}")

    X_te_scaled = scaler.transform(X_te_full)
    probs = model.predict(xgb.DMatrix(X_te_scaled))

    pctl = np.percentile(probs, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    print(f"Probability percentiles: 1%={pctl[0]:.3f}, 5%={pctl[1]:.3f}, 10%={pctl[2]:.3f}, "
          f"25%={pctl[3]:.3f}, 50%={pctl[4]:.3f}, 75%={pctl[5]:.3f}, "
          f"90%={pctl[6]:.3f}, 95%={pctl[7]:.3f}, 99%={pctl[8]:.3f}")

    confidence_score = np.abs(probs - 0.5)
    eligible_mask = (confidence_score >= NO_TRADE_ZONE) & \
                    ((probs >= MIN_CONFIDENCE) | (probs <= 1 - MIN_CONFIDENCE))
    eligible_indices = np.where(eligible_mask)[0]

    trade_indices = []
    if len(eligible_indices) > 0:
        top_scores_idx = np.argsort(confidence_score[eligible_indices])[-TOP_N_SIGNALS:]
        trade_indices = eligible_indices[top_scores_idx]

    capital = 1.0
    equity_arr = np.ones(len(fut_te_full) + 1)
    trade_returns = []

    for i in range(len(fut_te_full)):
        if i in trade_indices:
            prob = probs[i]
            direction = 1 if prob > 0.5 else -1
            raw_ret = np.clip(fut_te_full[i], -1.0, 1.0)
            trade_return = POSITION_SIZE * direction * raw_ret - TRANSACTION_COST
            trade_return = max(trade_return, -STOP_LOSS_FRAC)
            trade_return = min(trade_return, TAKE_PROFIT_FRAC)
            capital *= (1 + trade_return)
            trade_returns.append(trade_return)
        equity_arr[i + 1] = capital

    n_trades = len(trade_indices)
    total_return = equity_arr[-1] - 1
    years = n_trades / (252.0 / H) if n_trades > 0 else 0.001
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    if len(trade_returns) > 0:
        sharpe = np.mean(trade_returns) / (np.std(trade_returns) + 1e-9) * np.sqrt(252 / H)
        win_rate = np.mean(np.array(trade_returns) > 0)
        avg_win = np.mean(np.array(trade_returns)[np.array(trade_returns) > 0]) * 100 if win_rate > 0 else 0
        avg_loss = np.mean(np.array(trade_returns)[np.array(trade_returns) < 0]) * 100 if win_rate < 1 else 0
    else:
        sharpe = 0
        win_rate = 0
        avg_win = 0
        avg_loss = 0

    peak = np.maximum.accumulate(equity_arr)
    dd = (equity_arr - peak) / peak
    max_dd = dd.min() * 100

    print(f"Optimized Backtest: Sharpe={sharpe:.2f} CAGR={cagr*100:.2f}% "
          f"MaxDD={max_dd:.2f}% Win={win_rate*100:.1f}% Trades={n_trades}")
    print(f"Avg Win: {avg_win:.2f}% | Avg Loss: {avg_loss:.2f}%")

    results[H] = {
        'accuracy': acc_bal, 'f1': f1_bal, 'mcc': mcc_bal,
        'sharpe': sharpe, 'cagr': cagr, 'max_dd': max_dd,
        'win_rate': win_rate, 'avg_win': avg_win, 'avg_loss': avg_loss, 'trades': n_trades
    }

horizons = list(results.keys())
accs = [results[h]['accuracy'] for h in horizons]
sharpes = [results[h]['sharpe'] for h in horizons]
cagrs = [results[h]['cagr'] for h in horizons]
max_dds = [results[h]['max_dd'] for h in horizons]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].plot(horizons, accs, 'o-')
axes[0, 0].axhline(0.5, color='gray', linestyle=':')
axes[0, 0].set_title('Predictive Accuracy')
axes[0, 0].grid(True)
axes[0, 1].bar(horizons, sharpes, color='green')
axes[0, 1].set_title('Optimized Sharpe')
axes[0, 1].grid(True)
axes[1, 0].bar(horizons, [c * 100 for c in cagrs], color='blue')
axes[1, 0].set_title('Optimized CAGR (%)')
axes[1, 0].grid(True)
axes[1, 1].bar(horizons, max_dds, color='red')
axes[1, 1].set_title('Max Drawdown (%)')
axes[1, 1].grid(True)
plt.tight_layout()
plt.savefig('/kaggle/working/optimized_summary.png')
plt.show()

