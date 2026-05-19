"""
dataset.py

Candlestick dataset generation pipeline for Vision Transformer (ViT)
and explainable AI (XAI) experiments on financial time-series data.

Features:
- Downloads OHLCV stock data from Yahoo Finance
- Computes technical indicators
- Creates chronological sliding windows
- Generates candlestick chart images
- Saves metadata + feature vectors
- Chronological train/val/test split (leakage-aware)
- Memory-safe rendering pipeline

License: Apache-2.0
Author : Ashutosh Singh
"""

from io import BytesIO
from pathlib import Path

import gc
import logging
import random
import time
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
import yfinance as yf

from PIL import Image
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

matplotlib.use("Agg")

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# Tech-focused tickers for sector consistency
TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMD",
    "INTC",
    "CSCO",
    "ORCL",
    "QCOM",
    "CRM",
    "ADBE",
]

START_DATE = "2000-01-01"
END_DATE = "2026-04-26"

# Sliding window configuration
WINDOW = 30
HORIZON = 5
STEP = 5

# Image generation settings
IMG_SIZE = 224
DPI = 100

MIN_SAMPLES = 1000

OUTPUT_DIR = Path("candlestick_dataset")
OUTPUT_DIR.mkdir(exist_ok=True)

# Engineered tabular features
FEATURE_COLUMNS = [
    "ret1",
    "ret5",
    "vol5",
    "rsi",
    "macd",
    "bb_pos",
    "atr_pct",
    "vol_ratio",
    "trend",
]


def download_stock_data() -> dict[str, pd.DataFrame]:
    """Download OHLCV stock data from Yahoo Finance."""

    stock_data = {}

    logger.info("Downloading stock data")

    for ticker in tqdm(TICKERS, desc="Downloading"):
        try:
            df = yf.download(
                ticker,
                start=START_DATE,
                end=END_DATE,
                progress=False,
                auto_adjust=True,
            )

            if df.empty:
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index)

            if len(df) >= MIN_SAMPLES:
                stock_data[ticker] = df

        except Exception:
            logger.exception(f"Failed downloading {ticker}")

        time.sleep(0.2)

    logger.info(f"Downloaded {len(stock_data)} tickers")

    return stock_data


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators and prediction targets."""

    df = df.copy()

    # Daily and weekly returns
    df["ret1"] = df["Close"].pct_change()
    df["ret5"] = df["Close"].pct_change(5)

    # Rolling volatility
    df["vol5"] = df["ret1"].rolling(5).std()

    # RSI
    delta = df["Close"].diff()

    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()

    df["rsi"] = 100 - 100 / (1 + gain / loss)

    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()

    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()

    df["macd"] = macd_line - signal_line

    # Bollinger band position
    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()

    df["bb_pos"] = (
        (df["Close"] - (bb_mid - 2 * bb_std))
        / (4 * bb_std + 1e-9)
    )

    # Average true range
    atr = pd.concat(
        [
            df["High"] - df["Low"],
            abs(df["High"] - df["Close"].shift()),
            abs(df["Low"] - df["Close"].shift()),
        ],
        axis=1,
    ).max(axis=1)

    atr = atr.rolling(14).mean()

    df["atr_pct"] = atr / df["Close"] * 100

    # Relative volume
    df["vol_ratio"] = (
        df["Volume"]
        / (df["Volume"].rolling(20).mean() + 1e-9)
    )

    # Short vs long moving average trend
    short_ma = df["Close"].rolling(5).mean()
    long_ma = df["Close"].rolling(20).mean()

    df["trend"] = (
        (short_ma - long_ma)
        / (long_ma + 1e-9)
        * 100
    )

    # Binary future direction target
    future_return = (
        df["Close"].shift(-HORIZON) - df["Close"]
    ) / df["Close"]

    df["target"] = (future_return > 0).astype(int)

    return df.dropna()


def split_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train/validation/test split."""

    n = len(df)

    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df


def create_windows(
    df: pd.DataFrame,
    ticker: str,
    split: str,
) -> list[dict]:
    """Create rolling windows for image generation."""

    samples = []

    max_i = len(df) - WINDOW - HORIZON

    for i in range(0, max_i, STEP):
        window_df = df.iloc[i : i + WINDOW]

        ohlcv = window_df[
            ["Open", "High", "Low", "Close", "Volume"]
        ].copy()

        features = (
            window_df[FEATURE_COLUMNS]
            .iloc[-1]
            .values.astype(np.float32)
        )

        label = int(window_df.iloc[-1]["target"])

        samples.append(
            {
                "ticker": ticker,
                "timestamp": window_df.index[-1],
                "features": features,
                "label": label,
                "split": split,
                "ohlcv": ohlcv,
            }
        )

    return samples


def generate_image(
    ohlcv_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Render and save candlestick chart image."""

    style = mpf.make_mpf_style(
        base_mpf_style="charles",
        gridstyle="",
        facecolor="white",
    )

    fig = None
    buf = None

    try:
        fig, axes = mpf.plot(
            ohlcv_df,
            type="candle",
            style=style,
            volume=True,
            figsize=(5, 6),
            panel_ratios=(3, 1),
            tight_layout=True,
            returnfig=True,
        )

        axes = (
            axes
            if isinstance(axes, (list, np.ndarray))
            else [axes]
        )

        # Remove chart decorations for cleaner inputs
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")

            for spine in ax.spines.values():
                spine.set_visible(False)

        buf = BytesIO()

        fig.savefig(
            buf,
            format="png",
            dpi=DPI,
            bbox_inches="tight",
        )

        buf.seek(0)

        image = Image.open(buf).convert("RGB")

        image = image.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.LANCZOS,
        )

        image.save(output_path)

    except Exception:
        logger.exception(
            f"Failed generating {output_path.name}"
        )

        # Fallback blank image
        Image.new(
            "RGB",
            (IMG_SIZE, IMG_SIZE),
            color="white",
        ).save(output_path)

    finally:
        if fig:
            plt.close(fig)

        if buf:
            buf.close()

        gc.collect()


def save_metadata(meta_df: pd.DataFrame) -> None:
    """Save metadata and feature vectors."""

    meta_df = meta_df.copy()

    meta_df["features"] = meta_df["features"].apply(
        lambda x: x.tolist()
    )

    meta_path = OUTPUT_DIR / "metadata.parquet"

    meta_df.to_parquet(meta_path, index=False)

    logger.info(f"Saved metadata -> {meta_path}")


def save_scaler(meta_df: pd.DataFrame) -> None:
    """Fit and save feature scaler."""

    train_features = np.stack(
        meta_df[
            meta_df["split"] == "train"
        ]["features"].values
    )

    scaler = StandardScaler()
    scaler.fit(train_features)

    scaler_path = OUTPUT_DIR / "feature_scaler.pkl"

    joblib.dump(scaler, scaler_path)

    logger.info(f"Saved scaler -> {scaler_path}")


def main() -> None:
    stock_data = download_stock_data()

    samples = []

    logger.info(
        "Engineering features and creating windows"
    )

    for ticker, df in tqdm(
        stock_data.items(),
        desc="Processing",
    ):
        df = engineer_features(df)

        # Chronological split before window generation
        train_df, val_df, test_df = split_dataframe(df)

        samples.extend(
            create_windows(
                train_df,
                ticker,
                "train",
            )
        )

        samples.extend(
            create_windows(
                val_df,
                ticker,
                "val",
            )
        )

        samples.extend(
            create_windows(
                test_df,
                ticker,
                "test",
            )
        )

    # Preserve temporal ordering
    samples.sort(key=lambda x: x["timestamp"])

    logger.info(f"Total samples: {len(samples)}")

    for split in ["train", "val", "test"]:
        (OUTPUT_DIR / split).mkdir(
            exist_ok=True,
        )

    metadata_rows = []

    logger.info(
        "Generating candlestick chart images"
    )

    start_time = time.time()

    for idx, sample in enumerate(
        tqdm(samples, desc="Rendering")
    ):
        split = sample["split"]

        filename = f"{idx:08d}.png"

        output_path = (
            OUTPUT_DIR
            / split
            / filename
        )

        # Skip already generated images
        if not output_path.exists():
            generate_image(
                sample["ohlcv"],
                output_path,
            )

        metadata_rows.append(
            {
                "ticker": sample["ticker"],
                "timestamp": sample["timestamp"],
                "features": sample["features"],
                "label": sample["label"],
                "split": split,
                "image_path": str(output_path),
            }
        )

    elapsed = time.time() - start_time

    logger.info(
        f"Generated images in {elapsed:.0f}s"
    )

    meta_df = pd.DataFrame(metadata_rows)

    save_metadata(meta_df)
    save_scaler(meta_df)

    logger.info("Dataset generation completed")

    logger.info(
        f"Train samples: {sum(meta_df['split'] == 'train')}"
    )

    logger.info(
        f"Validation samples: {sum(meta_df['split'] == 'val')}"
    )

    logger.info(
        f"Test samples: {sum(meta_df['split'] == 'test')}"
    )

    logger.info(
        f"Up labels: {sum(meta_df['label'] == 1)}"
    )

    logger.info(
        f"Down labels: {sum(meta_df['label'] == 0)}"
    )


if __name__ == "__main__":
    main()
