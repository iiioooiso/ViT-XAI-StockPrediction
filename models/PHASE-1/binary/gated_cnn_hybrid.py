"""
Gated Hybrid CNN-MLP for Candlestick Pattern Classification.

Architecture: EnhancedCandlestickCNN + tabular MLP with learned gating fusion.
Training: CutMix augmentation, cosine annealing warm restarts, early stopping.
Target: Binary classification (Up/Down) with macro F1 >= 0.54 on validation.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Paths & Hyperparameters
DATA_ROOT = "/kaggle/input/datasets/iiioooiso/hybrid/hybrid_dataset"
TRAIN_CSV = os.path.join(DATA_ROOT, "train", "metadata_train.csv")
VAL_CSV = os.path.join(DATA_ROOT, "val", "metadata_val.csv")
TEST_CSV = os.path.join(DATA_ROOT, "test", "metadata_test.csv")

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 2
NUM_EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
DROPOUT = 0.5
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0

USE_AMP = True
EARLY_STOP_PATIENCE = 25
F1_THRESHOLD = 0.0015

CUTMIX_PROB = 0.3
CUTMIX_ALPHA = 0.2

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Feature Engineering
BASE_FEATURES = [
    'returns', 'rsi_14', 'macd_hist', 'bb_width',
    'atr_14', 'volume_ratio', 'price_position'
]


def engineer_features(df):
    """Add lagged features and rolling statistics to the input DataFrame."""
    df.columns = df.columns.str.lower()
    df = df.sort_values(['ticker', 'timestamp']).reset_index(drop=True)

    for col in ['returns', 'volume_ratio', 'rsi_14']:
        if col in df.columns:
            df[f'{col}_lag1'] = df.groupby('ticker')[col].shift(1)

    if 'returns' in df.columns:
        df['returns_vol5'] = df.groupby('ticker')['returns'].transform(
            lambda x: x.rolling(5, min_periods=1).std()
        )

    if 'volume' in df.columns:
        df['volume_ma10'] = df.groupby('ticker')['volume'].transform(
            lambda x: x.rolling(10, min_periods=1).mean()
        )
        df['volume_momentum'] = df['volume'] / (df['volume_ma10'] + 1e-9)

    return df


def get_final_features(df):
    """Return the subset of engineered features present in the DataFrame."""
    potential = BASE_FEATURES + [
        'returns_lag1', 'volume_ratio_lag1', 'rsi_lag1',
        'returns_vol5', 'volume_momentum'
    ]
    return [c for c in potential if c in df.columns]


class BinaryDataset(Dataset):
    """Loads image paths, tabular features, and binary labels."""

    def __init__(self, root_dir, metadata_csv, transform=None,
                 scaler=None, fit_scaler=False, label_encoder=None):
        self.root_dir = root_dir
        self.transform = transform

        df = pd.read_csv(metadata_csv)
        df.columns = df.columns.str.lower()
        df = df[df['label'] != 'Neutral'].reset_index(drop=True)
        df = engineer_features(df)

        self.feature_cols = get_final_features(df)
        df = df.dropna(subset=self.feature_cols).reset_index(drop=True)

        min_cnt = df['label'].value_counts().min()
        df = df.groupby('label').sample(n=min_cnt, random_state=42).reset_index(drop=True)

        if label_encoder is None:
            self.label_encoder = LabelEncoder()
            df['label_encoded'] = self.label_encoder.fit_transform(df['label'])
        else:
            self.label_encoder = label_encoder
            df['label_encoded'] = self.label_encoder.transform(df['label'])

        self.X = df[self.feature_cols].values.astype(np.float32)
        self.y = df['label_encoded'].values

        if fit_scaler:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(self.X)
        else:
            self.scaler = scaler
            if self.scaler is not None:
                self.X = self.scaler.transform(self.X)

        self.image_paths = df['image_path'].str.replace('\\', '/', regex=False).values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root_dir, self.image_paths[idx])).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)


def rand_bbox(size, lam):
    """Generate random bounding box for CutMix."""
    W, H = size[-2:]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


def cutmix_data(images, labels, alpha=0.2):
    """Apply CutMix augmentation to a batch of images."""
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(images.size(0)).to(images.device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
    images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
    return images, labels, labels[rand_index], lam


# Transforms
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


class ResidualBlock(nn.Module):
    """Standard residual block with optional stride and shortcut projection."""

    def __init__(self, in_ch, out_ch, stride=1, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        out += self.shortcut(x)
        return F.relu(out)


class EnhancedCandlestickCNN(nn.Module):
    """Custom CNN backbone for candlestick chart images with residual layers."""

    def __init__(self, dropout=0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.layer1 = self._make_layer(32, 64, num_blocks=2, stride=2, dropout=0.2)
        self.layer2 = self._make_layer(64, 128, num_blocks=3, stride=2, dropout=0.3)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2, dropout=0.4)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 256

    def _make_layer(self, in_ch, out_ch, num_blocks, stride, dropout):
        layers = [ResidualBlock(in_ch, out_ch, stride, dropout)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_ch, out_ch, 1, dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x)
        return x.view(x.size(0), -1)


class GatedHybridModel(nn.Module):
    """Hybrid model with learned gating between CNN image features and tabular MLP."""

    def __init__(self, num_features, cnn_dropout=0.4, mlp_dropout=0.5):
        super().__init__()
        self.cnn = EnhancedCandlestickCNN(dropout=cnn_dropout)
        cnn_dim = self.cnn.feature_dim

        self.mlp = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        mlp_dim = 32

        self.gate = nn.Sequential(
            nn.Linear(cnn_dim + mlp_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(cnn_dim + mlp_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2)
        )

    def forward(self, img, feat):
        cnn_feat = self.cnn(img)
        mlp_feat = self.mlp(feat)
        combined = torch.cat([cnn_feat, mlp_feat], dim=1)
        gate = self.gate(combined)
        gated_cnn = gate * cnn_feat
        gated_mlp = (1 - gate) * mlp_feat
        fused = torch.cat([gated_cnn, gated_mlp], dim=1)
        return self.classifier(fused)


def train_epoch(model, loader, opt, crit, scaler, device, clip, cutmix_prob, cutmix_alpha):
    """Single training epoch with optional CutMix and AMP."""
    model.train()
    total_loss, preds, labels = 0, [], []

    for img, feat, y in tqdm(loader, desc='Train', leave=False):
        img, feat, y = img.to(device), feat.to(device), y.to(device)

        if np.random.rand() < cutmix_prob:
            img, y_a, y_b, lam = cutmix_data(img, y, cutmix_alpha)
        else:
            y_a, y_b, lam = y, None, 1.0

        opt.zero_grad()

        if USE_AMP and device.type == 'cuda':
            with torch.cuda.amp.autocast():
                out = model(img, feat)
                if lam < 1.0:
                    loss = lam * crit(out, y_a) + (1 - lam) * crit(out, y_b)
                else:
                    loss = crit(out, y)
            scaler.scale(loss).backward()
            if clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(img, feat)
            loss = lam * crit(out, y_a) + (1 - lam) * crit(out, y_b) if lam < 1.0 else crit(out, y)
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()

        total_loss += loss.item() * len(y)
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())

    return total_loss / len(loader.dataset), f1_score(labels, preds, average='macro')


@torch.no_grad()
def evaluate(model, loader, crit, device):
    """Evaluate model on a given data loader."""
    model.eval()
    total_loss, preds, labels = 0, [], []

    for img, feat, y in tqdm(loader, desc='Eval', leave=False):
        img, feat, y = img.to(device), feat.to(device), y.to(device)
        out = model(img, feat)
        loss = crit(out, y)
        total_loss += loss.item() * len(y)
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())

    return total_loss / len(loader.dataset), f1_score(labels, preds, average='macro'), preds, labels


def main():
    print(f"Device: {DEVICE}")
    print("Loading data...")

    train_ds = BinaryDataset(
        os.path.join(DATA_ROOT, "train"), TRAIN_CSV, train_tf, fit_scaler=True
    )
    scaler = train_ds.scaler
    le = train_ds.label_encoder

    val_ds = BinaryDataset(
        os.path.join(DATA_ROOT, "val"), VAL_CSV, eval_tf,
        scaler=scaler, label_encoder=le
    )
    test_ds = BinaryDataset(
        os.path.join(DATA_ROOT, "test"), TEST_CSV, eval_tf,
        scaler=scaler, label_encoder=le
    )

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

    print(f"Features: {train_ds.feature_cols}")

    model = GatedHybridModel(len(train_ds.feature_cols)).to(DEVICE)

    class_weights = compute_class_weight('balanced', classes=np.unique(train_ds.y), y=train_ds.y)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)

    crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    opt = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=15, T_mult=2, eta_min=1e-6)
    amp_scaler = torch.cuda.amp.GradScaler() if USE_AMP and DEVICE.type == 'cuda' else None

    best_f1 = 0.0
    best_ep = 0
    patience = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_f1 = train_epoch(
            model, train_loader, opt, crit, amp_scaler, DEVICE,
            GRAD_CLIP, CUTMIX_PROB, CUTMIX_ALPHA
        )
        val_loss, val_f1, _, _ = evaluate(model, val_loader, crit, DEVICE)
        sched.step()

        print(
            f"Epoch {epoch:2d} | Train F1: {train_f1:.4f} | "
            f"Val F1: {val_f1:.4f} | LR: {opt.param_groups[0]['lr']:.2e}",
            flush=True
        )

        if val_f1 > best_f1 + F1_THRESHOLD:
            best_f1, best_ep = val_f1, epoch
            torch.save(model.state_dict(), "/kaggle/working/best_final_push.pth")
            print(f"   New best model (val_f1: {val_f1:.4f})", flush=True)
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break

    model.load_state_dict(torch.load("/kaggle/working/best_final_push.pth"))
    _, test_f1, preds, labels = evaluate(model, test_loader, crit, DEVICE)

    print(f"\n{'='*50}\nTEST MACRO F1: {test_f1:.4f}\n{'='*50}")
    print(classification_report(labels, preds, target_names=le.classes_))

    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix')
    plt.savefig('/kaggle/working/cm_final_push.png')
    plt.show()


if __name__ == "__main__":
    main()