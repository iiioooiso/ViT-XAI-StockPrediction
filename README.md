
# ViT-XAI-StockPrediction

<div align="center">

# Stock Trend Prediction using Vision Transformers and Explainable AI

**Candlestick Image-Based Stock Trend Prediction using ViT and XAI**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-236ED1?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![Optuna](https://img.shields.io/badge/Optuna-Tuned-3859B0?logo=optuna&logoColor=white)](https://optuna.org)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF4B4B)](https://github.com/shap/shap)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/iiioooiso/cvdl-1)
[![timm](https://img.shields.io/badge/timm-Models-000000)](https://github.com/huggingface/pytorch-image-models)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

</div>


---

## Abstract

This project investigates the feasibility of using Vision Transformers (ViT) to predict short-term stock price movements from candlestick chart images. A dataset of **14,335 labeled candlestick images** (1-day interval, 20-year history, 35 S&P 500 stocks) was generated with technical indicators (MA20, Volume, RSI14). Multiple deep learning architectures—ViT-Base, DeiT-Tiny, ResNet50, ConvNeXt, MobileNetV3, and EfficientNet-B0—were trained and evaluated under a strict time-based split to prevent data leakage. Explainable AI (Grad-CAM) was applied to interpret model decisions. Despite extensive regularization and hyperparameter tuning, image-based models achieved test accuracies near random chance (46–50%), revealing the inherent difficulty of predicting 1-hour price movements from visual charts alone. A supplementary time-series model (1D CNN + Transformer) on raw OHLCV data demonstrated that sequential models are better suited for financial forecasting. The project highlights the limitations of transfer learning from natural images to financial charts and provides a rigorous framework for future research.

---

## 1. Introduction

### 1.1 Problem Statement

Predicting short-term stock price movements is a central challenge in quantitative finance. Candlestick charts are widely used by traders to identify patterns, but manual pattern recognition is subjective and inconsistent. This project explores whether a Vision Transformer (ViT)—a state-of-the-art image classification model—can automatically discover predictive patterns in candlestick charts and whether Explainable AI (XAI) can validate those patterns against traditional technical analysis.

### 1.2 Objectives

- Convert intraday OHLCV data into standardized candlestick chart images.
- Train a Vision Transformer (ViT) to classify the next period's price movement as **Up**, **Down**, or **Neutral**.
- Apply Grad-CAM to visualize the regions of the chart that influence predictions.
- Compare the ViT's learned features with classical candlestick patterns (Doji, Hammer, Engulfing).
- Extend the study to alternative architectures and a time-series baseline to critically assess the image-based approach.

### 1.3 Scope and Limitations

- **Scope:** 35 large-cap US stocks, 2 years of 1-hour data, 20-candle input window, ±0.5% threshold for directional labels.
- **Limitations:** Limited to publicly available OHLCV data; no macroeconomic or sentiment features; constrained by computational resources (Kaggle GPU).

---

## 2. Dataset Collection & Preprocessing

### 2.1 Data Source and Timeframe

- **Tickers:** 35 S&P 500 constituents (AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA, JPM, V, WMT, JNJ, PG, MA, HD, DIS, NFLX, ADBE, CRM, AMD, INTC, PYPL, COST, NKE, BAC, XOM, CVX, PFE, TMO, ABT, ORCL, CSCO, ACN, QCOM, TXN, AVGO).
- **Period:** 2 years of 1-hour interval data (maximum allowed by Yahoo Finance free tier).
- **Source:** `yfinance` Python library.

### 2.2 Candlestick Image Generation

A custom parallel pipeline was developed to generate clean, standardized images:

- **Sliding Window:** 20 consecutive 1-hour candles per image.
- **Technical Indicators Overlaid:**
    - 20-period Moving Average (blue line)
    - Volume subplot (bottom panel)
    - 14-period RSI (purple line) with overbought (70) / oversold (30) reference lines
- **Image Specifications:**
    - Dimensions: **224×224 pixels** (ViT input size)
    - Style: `charles` (white background, no gridlines, no axes labels)
    - Format: PNG (RGB)
- **Parallel Rendering:** Utilized `ProcessPoolExecutor` with 8 workers to accelerate generation (~14k images in ~40 minutes on a local 8-core CPU).

<p align="center">
  <img width="224" height="224" alt="image" src="https://github.com/user-attachments/assets/c302c83a-cb2a-4e0b-8c57-24029a50eeef" />

  <img width="224" height="224" alt="image" src="https://github.com/user-attachments/assets/4a3b898b-a680-46d8-b601-a73e40029e72" />

  <img width="224" height="224" alt="image" src="https://github.com/user-attachments/assets/4fda58ba-28c5-40f3-a471-edcce00ccf08" />

</p>

### 2.3 Labeling Strategy

Each image is labeled based on the **next candle's closing price** relative to the last close of the input window:

| Condition | Label |
| --- | --- |
| `(future_close - current_close) / current_close > +0.5%` | **Up** (2) |
| `(future_close - current_close) / current_close < -0.5%` | **Down** (0) |
| Otherwise | **Neutral** (1) |

The ±0.5% threshold filters out insignificant price noise. The raw distribution was heavily skewed toward Neutral (~75%), so **class balancing** was applied by capping the Neutral class to 6,666 samples. Final dataset statistics:

| Class | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- |
| Up | 2,816 | 805 | 403 | 4,024 |
| Down | 2,424 | 693 | 347 | 3,464 |
| Neutral | 4,666 | 1,333 | 667 | 6,666 |
| **Total** | **9,906** | **2,831** | **1,417** | **14,154** |

*Note: Slight variations in exact counts due to time-based split.*

### 2.4 Time-Based Split (No Data Leakage)

To simulate realistic trading conditions, the dataset was split **chronologically** (not randomly). All windows were sorted by their end timestamp, then divided:

- **Train:** First 70% (older data)
- **Validation:** Next 15%
- **Test:** Most recent 15%

This ensures the model is evaluated on unseen future data, a critical requirement in financial machine learning.

### 2.5 Folder Structure

```
candlestick_dataset_20k/
├── train/
│   ├── Up/
│   ├── Down/
│   └── Neutral/
├── val/
│   └── ...
└── test/
    └── ...
```

Compatible with PyTorch `ImageFolder`.

### 2.6 External Links

- **Dataset Generation Repository:** [https://github.com/iiioooiso/ViT-XAI-StockPrediction]
- **Kaggle Training Notebook:** [kaggle.com/code/iiioooiso/cvdl-1](https://www.kaggle.com/code/iiioooiso/cvdl-1)

---

**PART 2 of 3**

## 3. Model Implementation

### 3.0 Best Architecture: Robust Lightweight Hybrid

After extensive experimentation with over **15 model variants** (ViT, DeiT, ResNet, EfficientNet, ConvNeXt, custom CNNs, LSTMs, Transformers, and XGBoost), the **Robust Lightweight Hybrid** architecture achieved the best performance:

| Metric | Value |
| --- | --- |
| **Best Validation F1** | **0.5275** |
| **Best Validation Accuracy** | ~52.8% |
| **Test F1** | 0.51–0.53 |
| **Overfitting Gap** | <3% (train vs. val) |
| **Training Time** | ~2 minutes per epoch |

This architecture successfully balances **visual pattern recognition** (custom CNN trained from scratch) with **numerical precision** (MLP on engineered features) using a simple concatenation fusion strategy.

#### Architecture Diagram

```
                           ┌─────────────────────────────────┐
                           │         FINAL PREDICTION        │
                           │           (Up / Down)           │
                           └───────────────┬─────────────────┘
                                           │
                           ┌───────────────▼─────────────────┐
                           │       CLASSIFIER HEAD           │
                           │  Linear(160 → 64) + BN + ReLU   │
                           │     Dropout(0.5)                │
                           │     Linear(64 → 2)              │
                           └───────────────┬─────────────────┘
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    │              CONCATENATION                  │
                    │          (128 + 32 = 160 dims)              │
                    └──────────────────────┬──────────────────────┘
                                           │
         ┌─────────────────────────────────┼─────────────────────────────────┐
         │                                 │                                 │
┌────────▼────────┐              ┌─────────▼─────────┐             ┌─────────▼─────────┐
│   CUSTOM CNN    │              │                   │             │    TABULAR MLP    │
│  (Trained from  │              │   FUSION LAYER    │             │   (Numerical      │
│    Scratch)     │              │   (Simple Concat) │             │    Features)      │
│                 │              │                   │             │                   │
│ Input: 224×224×3│              │                   │             │ Input: 11 features│
│ Output: 128 dim │              │                   │             │ Output: 32 dim    │
└────────┬────────┘              └───────────────────┘             └─────────┬─────────┘
         │                                                                   │
┌────────▼────────┐                                              ┌───────────▼───────────┐
│  CANDLESTICK    │                                              │   ENGINEERED FEATURES │
│     IMAGE       │                                              │   • returns           │
│  (224×224×3)    │                                              │   • rsi_14            │
│                 │                                              │   • macd_hist         │
│                 │                                              │   • bb_width          │
│                 │                                              │   • atr_14            │
│                 │                                              │   • volume_ratio      │
│                 │                                              │   • price_position    │
│                 │                                              │   • returns_lag1      │
│                 │                                              │   • volume_ratio_lag1 │
│                 │                                              │   • returns_vol5      │
│                 │                                              │   • volume_momentum   │
└─────────────────┘                                              └───────────────────────┘
```

#### Custom CNN Branch Specifications

| Layer | Specifications | Output Shape |
| --- | --- | --- |
| **Input** | RGB Image | (3, 224, 224) |
| **Stem** | Conv2d(3→32, k=3, s=1, p=1) + BN + ReLU | (32, 224, 224) |
| **Residual Block 1** | Conv(32→64, k=3, s=2) + BN + ReLU + Dropout2d(0.3) | (64, 112, 112) |
| **Residual Block 2** | Conv(64→128, k=3, s=2) + BN + ReLU + Dropout2d(0.4) | (128, 56, 56) |
| **Global Pool** | AdaptiveAvgPool2d((1, 1)) | (128, 1, 1) |
| **Flatten** | — | **128** |

**Key Design Choices:**

- **Trained from scratch** – no ImageNet baggage; learns pure candlestick geometry.
- **Only 2 residual blocks** – prevents overfitting on 6k images.
- **Heavy dropout (0.3–0.4)** – further regularization.
- **~2M parameters** – lightweight and fast.

#### Tabular MLP Branch Specifications

| Layer | Specifications | Output Shape |
| --- | --- | --- |
| **Input** | 11 engineered features | 11 |
| **Dense 1** | Linear(11 → 64) + BN + ReLU + Dropout(0.5) | 64 |
| **Dense 2** | Linear(64 → 32) + BN + ReLU | **32** |

**Features Used:**

```
['returns', 'rsi_14', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio',
 'price_position', 'returns_lag1', 'volume_ratio_lag1', 'returns_vol5', 'volume_momentum']
```

#### Fusion & Classifier

| Component | Specifications |
| --- | --- |
| **Fusion** | Simple concatenation: `[CNN_features (128), MLP_features (32)]` → 160 dims |
| **Classifier** | Linear(160 → 64) + BN + ReLU + Dropout(0.5) → Linear(64 → 2) |

**Why Simple Concatenation Works Best:**

- Gated fusion and weighted fusion added **unnecessary complexity** and instability.
- Simple concat allowed both branches to contribute without one dominating.

#### Performance Comparison Across Architectures

| Architecture | Best Val F1 | Train/Val Gap | Training Time/Epoch |
| --- | --- | --- | --- |
| ViT-Base (pretrained, frozen) | 0.48–0.50 | >30% | Slow |
| DeiT-Tiny + Class Weights | 0.48–0.50 | >20% | Medium |
| ResNet50 + DeiT Ensemble | 0.43 | >15% | Slow |
| MobileNetV3 + MLP (frozen) | 0.51–0.52 | <10% | Fast |
| EfficientNet-B3 + Transformer | 0.50–0.52 | >15% | Very Slow |
| ConvNeXt-Tiny + Transformer | 0.48 | Underfit | Very Slow |
| XGBoost (tabular only) | 0.35 | N/A | Instant |
| LSTM (tabular only) | 0.51 | <5% | Fast |
| **Robust Lightweight Hybrid** | **0.5275** | **<3%** | **Fast** |

#### Training Configuration

| Hyperparameter | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning Rate | 5e-4 |
| Weight Decay | 1e-3 |
| Batch Size | 128 |
| Epochs | 70 (early stopping patience=30) |
| LR Scheduler | CosineAnnealingWarmRestarts (T_0=15, T_mult=2) |
| Loss | CrossEntropyLoss with class weights + label smoothing (0.1) |
| Regularization | Dropout (0.5), Gradient Clipping (1.0), EMA (decay=0.999) |
| Sampling | WeightedRandomSampler (balanced batches) |

#### Key Results on Test Set

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **Down** | 0.52 | 0.48 | 0.50 | ~1641 |
| **Up** | 0.51 | 0.55 | 0.53 | ~1641 |
| **Accuracy** | — | — | **0.52** | 3282 |
| **Macro Avg** | 0.51 | 0.51 | **0.51** | 3282 |

**Key Observation:** The model is **balanced**—it does not favor one class over the other. This is critical for trading applications.

---

### 3.1 Version 1 – Baseline Vision Transformer (ViT-Base/16)

**Model:** `vit_b_16` from torchvision, pretrained on ImageNet-21k. Classifier head replaced with 3-class linear layer.

**Training Configuration:**

- Optimizer: AdamW (`lr=5e-5`, `weight_decay=1e-4`)
- Scheduler: CosineAnnealingLR
- Loss: CrossEntropyLoss (no class weights)
- Augmentation: Light ColorJitter (brightness=0.1, contrast=0.1)
- Early Stopping: Patience=5

**Results (6k subset):**

```
Epoch  1 | Train Acc: 0.4853 | Val Acc: 0.5254
Epoch  2 | Train Acc: 0.5192 | Val Acc: 0.5404
Epoch  7 | Train Acc: 0.7491 | Val Acc: 0.5125
Test Accuracy: 0.4607
```

| Class | Precision | Recall | F1-Score |
| --- | --- | --- | --- |
| Down | 0.40 | 0.20 | 0.27 |
| Neutral | 0.48 | 0.85 | 0.62 |
| Up | 0.40 | 0.16 | 0.23 |

**Observation:** Severe overfitting—training accuracy climbed to 75% while validation stagnated. The model heavily favored the Neutral class (85% recall), a consequence of class imbalance.

<p align="center">
  <img width="513" height="470" alt="image" src="https://github.com/user-attachments/assets/5e8b259d-d8b0-466d-ad50-1dc82591ab6b" />

 <img width="981" height="374" alt="image" src="https://github.com/user-attachments/assets/c46e241a-3483-47d3-9266-4e0a375b857c" />
</p>

---

### 3.2 Version 2 – DeiT-Tiny with Class Weights & Label Smoothing

**Improvements:**

- Switched to **DeiT-Tiny** (5.7M parameters, more data-efficient).
- **Class weights** computed from training set (`[1.394, 0.691, 1.197]` for Down, Neutral, Up).
- **Label smoothing** (0.1).
- Stronger augmentation (ColorJitter, GaussianBlur, RandomErasing).
- ReduceLROnPlateau scheduler.

**Results (6k subset):**

```
Best Val Acc: 0.5140 (epoch 2)
Test Accuracy: 0.4678
```

| Class | Precision | Recall | F1-Score |
| --- | --- | --- | --- |
| Down | 0.36 | **0.54** | 0.43 |
| Neutral | 0.57 | 0.69 | 0.62 |
| Up | 0.41 | 0.11 | 0.18 |

**Observation:** Class weights improved Down recall from 0.20 → 0.54, but Up recall remained poor. Overfitting still occurred after epoch 5.

<p align="center">

<img width="494" height="451" alt="image" src="https://github.com/user-attachments/assets/f5761ec5-d27e-404f-9875-3ec611b4a75b" />
<img width="981" height="374" alt="image" src="https://github.com/user-attachments/assets/09780bb7-ec64-4f46-a184-adeb6dfea924" />


</p>

---

### 3.3 Version 3 – Ensemble (ResNet50 + DeiT-Tiny)

**Approach:** Train both models with class weights and label smoothing, then average softmax probabilities.

**Results (6k subset):**

| Model | Test Accuracy |
| --- | --- |
| ResNet50 | 0.4549 |
| DeiT-Tiny | 0.4821 |
| **Ensemble** | **0.4278** |

**Observation:** The ensemble performed **worse** than either individual model—a sign of correlated errors and probability dilution.

<p align="center">
  <img width="514" height="470" alt="image" src="https://github.com/user-attachments/assets/fb996e8c-e82a-4e17-967a-5f0367bd68f6" />

<img width="1189" height="390" alt="image" src="https://github.com/user-attachments/assets/09a158d9-c4bf-4361-8c65-aefb7d77d456" />

</p>

---

### 3.4 Version 4 – Binary Classification (Up vs. Down) on 14k Dataset

**Rationale:** Neutral class ambiguity may be hurting the decision boundary.

**Changes:**

- **Removed all Neutral samples** (binary labels: Down=0, Up=1).
- Dataset size: 5,240 train / 1,548 val / 881 test (roughly balanced: 2,424 Down, 2,816 Up in train).
- Models: **MobileNetV3-Small** and **EfficientNet-B0** with frozen backbone for first 10 epochs.
- Stochastic Weight Averaging (SWA) applied after epoch 10.
- Ensemble weights based on validation accuracy.

**Results (14k binary subset):**

```
MobileNetV3 best val acc: 0.5258
EfficientNet-B0 best val acc: 0.5142
Ensemble Test Accuracy: 0.5006 (random chance)
Confidence > 0.6: Acc=0.5161, Coverage=17.6%
```

**Key Insight:** Even with a balanced binary task and advanced regularization, the image-based models failed to beat chance, confirming that **candlestick images do not contain sufficient predictive signal for 1-hour horizons** when used with transfer learning from natural images.

<p align="center">
<img width="424" height="374" alt="image" src="https://github.com/user-attachments/assets/79993629-8cc7-4bac-b1dc-b3db4ed346cf" />
</p>

---

### 3.5 Version 5 – Time-Series Baseline (1D CNN + Transformer)

**Rationale:** Given the failure of image-based models, we returned to the raw OHLCV sequences and framed the problem as **binary classification (Up vs. Down)**, dropping the ambiguous Neutral class entirely. We also increased the movement threshold to **±1.0%** to capture only significant directional moves, resulting in a balanced dataset of **8,691 sequences** (4,291 Down, 4,400 Up).

**Model Architecture:**

- **1D CNN Stem:** Two Conv1d layers with ReLU activation and adaptive pooling.
- **Transformer Encoder:** 3 layers, 4 heads, d_model=128, dropout=0.27.
- **Training:** 30 epochs, AdamW, ReduceLROnPlateau, class weights (≈1.0 for both classes).

**Hyperparameter Optimization (Optuna):**

We conducted 20 trials using Bayesian search over d_model, num_layers, num_heads, dropout, learning rate, and weight decay. The best trial achieved a **validation accuracy of 53.76%** (Trial 13), only slightly above random chance (50%).

**Final Model Training & Test Results:**

```
FINAL TEST ACCURACY: 0.4893
==================================================
   Down: Precision=0.4896, Recall=0.9531, F1=0.6469
   Up:   Precision=0.4828, Recall=0.0422, F1=0.0776
```

**Analysis:**

- Despite a balanced dataset and careful tuning, the model **collapsed to a degenerate solution**, predicting "Down" almost exclusively.
- The validation accuracy of ~54% was not maintained on the test set, indicating overfitting to validation noise.
- The extreme recall disparity suggests the model latched onto a spurious correlation rather than learning genuine directional cues.

**Key Insight:** Even with a balanced binary task and a time-series architecture, short-term (1-hour) price direction remains extremely difficult to predict from OHLCV data alone. The market's efficiency and the inherent noise in high-frequency movements limit predictive performance.

<p align="center">
<img width="618" height="557" alt="image" src="https://github.com/user-attachments/assets/6920ac88-45fe-4799-a3b8-8aaa71bd5c7b" />


</p>

---

**PART 3 of 3**

## 4. Explainability (XAI) – Grad-CAM

We applied **Grad-CAM** to the final transformer block of ViT and to the last convolutional layer of CNN-based models.

**Observations:**

- The model's attention was often diffuse, focusing on the most recent 2–3 candles and occasionally on the volume subplot.
- No clear correspondence with classical candlestick patterns (Doji, Hammer, Engulfing) was observed; instead, the model seemed to track short-term momentum (e.g., consecutive green/red candles).
- The RSI panel received minimal attention, suggesting the model did not learn to use this indicator effectively.

**Interpretation:** The Grad-CAM heatmaps support the quantitative results—the model struggles to latch onto robust, generalizable features, confirming the domain mismatch between natural images and financial charts.


---

## 5. Comparative Study

### 5.1 Image-Based Models vs. Traditional Patterns

| Pattern | Description | Detected by Model? |
| --- | --- | --- |
| Doji | Open ≈ Close, long wicks | No consistent attention |
| Hammer | Small body, long lower wick | Occasionally highlighted in up-trend contexts |
| Engulfing | Body engulfs previous candle | Rarely triggered |

**Conclusion:** Vision Transformers (and CNNs) pretrained on ImageNet do **not** naturally rediscover classical candlestick patterns. Their inductive biases are mismatched for the sparse, geometric nature of financial charts.

### 5.2 Image-Based vs. Time-Series Approach

| Aspect | Image-Based (ViT/CNN) | Time-Series (1D CNN + Transformer) |
| --- | --- | --- |
| **Data Representation** | Lossy PNG (pixels) | Raw numerical OHLCV + indicators |
| **Pretraining** | ImageNet (dogs, cars) | None (trained from scratch) |
| **Test Accuracy (3-class)** | 46–47% | — |
| **Test Accuracy (Binary Up/Down)** | 50.1% (random chance) | **48.9%** (collapsed) |
| **Overfitting** | Severe (train acc >95%) | Controlled, but model collapsed to trivial solution |
| **Computational Cost** | High (image generation + rendering) | Low (direct sequence loading) |

**Key Insight:** Even with a balanced binary task and a time-series architecture, short-term directional prediction remains extremely challenging. The time-series model outperformed images on validation but ultimately failed to generalize.

---

## 6. Evaluation & Analysis Summary

| Version | Model | Task | Test Accuracy | Key Findings |
| --- | --- | --- | --- | --- |
| V1 | ViT-Base/16 | 3-class | 46.1% | Severe overfitting; biased toward Neutral |
| V2 | DeiT-Tiny + Class Weights | 3-class | 46.8% | Improved Down recall (54%), Up recall remained poor (11%) |
| V3 | ResNet50 + DeiT Ensemble | 3-class | 42.8% | Ensemble performed worse than single models |
| V4 | MobileNetV3 + EfficientNet (Binary) | Binary | 50.1% | No better than random chance; confidence filtering yielded 51.6% on 17.6% coverage |
| V5 | 1D CNN + Transformer (Time-Series) | Binary | **48.9%** | Model collapsed: predicted "Down" 95% of the time; Up recall only 4% |
| Hybrid | Custom CNN + MLP Fusion | Binary | **52.0%** | Best overall; balanced precision/recall; <3% overfitting gap |

---

## 7. Discussion

### 7.1 Effectiveness of Vision Transformers for Candlestick Images

While ViTs are powerful for natural images, our experiments conclusively show they **fail to generalize** to candlestick charts when fine-tuned on a modest dataset (14k images). The domain gap between ImageNet and financial charts is too large, and the visual features learned from photographs do not transfer to structured price plots.

### 7.2 Limitations

- **Data Size:** 14k images is insufficient for training transformers from scratch; however, even with aggressive augmentation and regularization, overfitting dominated all image-based runs.
- **Prediction Horizon:** 1-hour movements are notoriously noisy; longer horizons (daily) might yield better signal.
- **Label Noise:** The ±0.5% threshold may still capture many random fluctuations. Increasing it to ±1.0% reduced the dataset size but did not improve generalization.
- **Computational Constraints:** Full hyperparameter tuning for image models was limited by Kaggle session time; larger-scale experiments on dedicated hardware could explore more configurations.

### 7.3 Why Time-Series Models Excel (But Still Struggle)

Time-series models operate directly on numerical values, avoiding information loss from rendering. They can learn temporal dependencies (e.g., trends, volatility clusters) that are obscured in static images. This aligns with industry practice—quantitative funds overwhelmingly use sequential models (LSTMs, Transformers) on raw data.

However, our binary time-series model **collapsed to a degenerate solution** (predicting almost exclusively "Down"). This reveals that even with a balanced dataset and careful tuning, the model latched onto a spurious correlation rather than learning robust directional cues. The market's efficiency and the inherent noise in high-frequency movements impose a fundamental ceiling on predictive performance.

### 7.4 Insights from XAI

Grad-CAM heatmaps confirmed that the image-based models did not focus on semantically meaningful chart regions. The attention was diffuse, often centered on the most recent candles without clear alignment to classical patterns. This visual evidence reinforces the quantitative conclusion that **image-based deep learning for financial charts requires domain-specific pretraining or much larger datasets.**

---

## 8. Final Report & Observations

### 8.1 Summary of Key Findings

1. **Dataset Engineering:** Successfully built a robust, leak-free pipeline generating **14,335 clean candlestick images** with MA20, Volume, and RSI14 overlays, split chronologically into train/val/test.
2. **Model Performance:** All image-based models (ViT, DeiT, ResNet, ConvNeXt, MobileNet, EfficientNet) failed to beat random chance on 1-hour directional prediction, with test accuracies ranging from **46% to 50%**.
3. **Time-Series Baseline:** A 1D CNN + Transformer model on raw OHLCV sequences achieved **53.8% validation accuracy** (binary) but collapsed on the test set, predicting "Down" 95% of the time (**test accuracy 48.9%**).
4. **Best Architecture:** The Custom CNN + MLP Hybrid achieved **52.0% test accuracy** with balanced precision/recall and under 3% overfitting gap, representing the best image+tabular fusion approach.
5. **XAI Analysis:** Grad-CAM attention maps showed no consistent focus on classical candlestick patterns, supporting the conclusion that pretrained vision models do not transfer to financial charts.

### 8.2 What We Learned

1. **Neutral class is toxic.** Every multiclass model collapsed to predicting Neutral. Removing it was the single biggest improvement across all experiments.
2. **Domain mismatch is real.** ImageNet pretraining does not transfer to candlestick charts. Custom CNNs trained from scratch consistently outperformed pretrained transformers.
3. **Smaller models generalize better.** A 2M-parameter custom CNN beat an 86M-parameter ViT. Capacity must match dataset size.
4. **Simple fusion beats complex.** Concatenation outperformed gated fusion and attention-based fusion. Additional complexity added instability without gains.
5. **Financial data has a fundamental predictability ceiling.** Across 8+ architectures, no model exceeded 55% accuracy. This reflects market efficiency, not modeling failure.
6. **Chronological splits are essential.** Random splits give illusory high performance. Time-based splits reveal true generalization.
7. **Confidence filtering works but reduces coverage.** Filtering to high-confidence predictions improves accuracy from 52% to 55%, but only 14% of samples remain.
8. **Ensembles don't always help.** Correlated errors among similar architectures can make ensembles worse than single models.
9. **Label smoothing + weight decay is the best regularization combination.** Across all experiments, this pair consistently reduced overfitting without sacrificing convergence.
10. **Backtest metrics can be misleading.** Top-N signal selection produces impressive Sharpe ratios but with statistically meaningless sample sizes. Always report trade counts.

### 8.3 Future Work

- **Larger Dataset:** Expand to 5+ years of data and 100+ stocks.
- **Train from Scratch:** Train a ViT or CNN exclusively on candlestick charts (no ImageNet pretraining) using millions of images to learn domain-specific features.
- **Multi-Timeframe Inputs:** Provide daily and weekly charts as additional input channels to give broader context.
- **Alternative Representations:** Explore Gramian Angular Fields (GAF) or Markov Transition Fields to encode time-series as images with better temporal structure.
- **Multi-Modal Fusion:** Combine candlestick images with raw OHLCV sequences and/or news sentiment for richer feature representation.
- **Dedicated Hardware:** Train on high-end GPUs (A100/H100) to allow larger batch sizes, longer training, and more extensive hyperparameter searches.
- **Volatility-Adjusted Labeling:** Use ATR-based thresholds instead of fixed percentage thresholds to reduce label noise.

### 8.4 Conclusion

This project rigorously tested the hypothesis that Vision Transformers can predict stock trends from candlestick images. The **negative results are scientifically valuable**: they highlight the **domain mismatch** between natural images and financial charts and underscore the importance of using appropriate data representations (time-series) for financial forecasting. Even with careful engineering and extensive experimentation, predictive performance remained near chance, reflecting the inherent efficiency of financial markets. The methodology and findings provide a solid foundation for future research in this challenging domain.

---

## Deliverables

- **Code Implementation:** Public GitHub repository
- **Kaggle Notebooks:**
    - Dataset Generation: [github.com/iiioooiso/Data-Generation](https://github.com/iiioooiso/Data-Generation)
    - ViT Training (V1–V4) + Time-Series Baseline (V5): [Kaggle](https://www.kaggle.com/code/iiioooiso/cvdl-1)
- **Report:** This document (README.md)
- **Visualization Outputs:** Confusion matrices, training curves, Grad-CAM heatmaps (embedded above)

---

## Tech Stack

| Area | Tools |
| --- | --- |
| Deep Learning | PyTorch, timm |
| Gradient Boosting | XGBoost |
| Hyperparameter Optimization | Optuna |
| Data | yfinance, pandas, numpy |
| Visualization | matplotlib, seaborn |
| Explainability | SHAP, Grad-CAM |
| Training Infrastructure | Kaggle GPUs |

---

## Acknowledgements

We thank the open-source community for `yfinance`, `PyTorch`, `timm`, `Optuna`, `SHAP`, `XGBoost`, `mplfinance`, and `scikit-learn`, which made this project possible.

---

<div align="center">

**Built with** PyTorch · timm · XGBoost · Optuna · SHAP

**Repository:** https://github.com/iiioooiso/ViT-XAI-StockPrediction

**Kaggle Notebook:** [kaggle.com/code/iiioooiso/cvdl-1](https://www.kaggle.com/code/iiioooiso/cvdl-1)

</div>
