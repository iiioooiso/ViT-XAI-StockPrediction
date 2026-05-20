import pandas as pd
data = pd.read_csv("/kaggle/input/datasets/iiioooiso/data-3/CompleteUpdatedData.csv")
print(data.head())
print(data.size)
data["symbol"].unique()
# ============================================================
# LIGHTWEIGHT REGULARIZED HYBRID (MobileNetV3 + MLP)
# ============================================================
import os, sys, gc
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import timm
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_ROOT = "/kaggle/input/datasets/iiioooiso/hybrid/hybrid_dataset"
TRAIN_CSV = os.path.join(DATA_ROOT, "train", "metadata_train.csv")
VAL_CSV   = os.path.join(DATA_ROOT, "val", "metadata_val.csv")
TEST_CSV  = os.path.join(DATA_ROOT, "test", "metadata_test.csv")

IMG_SIZE = 224                 # MobileNetV3 default
BATCH_SIZE = 64
NUM_WORKERS = 2
NUM_EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
DROPOUT = 0.5
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0
USE_AMP = True
USE_SWA = True
SWA_START = 10
SWA_LR = 1e-5
EARLY_STOP_PATIENCE = 12
F1_THRESHOLD = 0.002

# MixUp (light augmentation)
USE_MIXUP = True
MIXUP_ALPHA = 0.2

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# ============================================================
# FEATURE ENGINEERING (same robust set)
# ============================================================
BASE_FEATURES = ['returns', 'rsi_14', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio', 'price_position']

def engineer_features(df):
    df.columns = df.columns.str.lower()
    df = df.sort_values(['ticker', 'timestamp']).reset_index(drop=True)
    for col in ['returns', 'volume_ratio', 'rsi_14']:
        src = col if col in df.columns else None
        if src:
            df[f'{col}_lag1'] = df.groupby('ticker')[src].shift(1)
    if 'returns' in df.columns:
        df['returns_vol5'] = df.groupby('ticker')['returns'].transform(lambda x: x.rolling(5, min_periods=1).std())
    if 'volume' in df.columns:
        df['volume_ma10'] = df.groupby('ticker')['volume'].transform(lambda x: x.rolling(10, min_periods=1).mean())
        df['volume_momentum'] = df['volume'] / (df['volume_ma10'] + 1e-9)
    return df

def get_final_features(df):
    potential = BASE_FEATURES + ['returns_lag1', 'volume_ratio_lag1', 'rsi_lag1', 'returns_vol5', 'volume_momentum']
    return [c for c in potential if c in df.columns]

# ============================================================
# DATASET (with optional MixUp)
# ============================================================
class BinaryDataset(Dataset):
    def __init__(self, root_dir, metadata_csv, transform=None, scaler=None, fit_scaler=False, label_encoder=None):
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
        print(f"Balanced samples: {len(df)}")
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
    
    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root_dir, self.image_paths[idx])).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, torch.tensor(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)

# ============================================================
# MIXUP FUNCTION
# ============================================================
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ============================================================
# TRANSFORMS (no heavy augmentation, but MixUp will be applied)
# ============================================================
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ============================================================
# LIGHTWEIGHT HYBRID MODEL
# ============================================================
class LightHybrid(nn.Module):
    def __init__(self, num_features, dropout=0.5):
        super().__init__()
        # Frozen MobileNetV3-Small
        self.vision = timm.create_model('mobilenetv3_small_100', pretrained=True)
        vdim = self.vision.classifier.in_features
        self.vision.classifier = nn.Identity()
        for p in self.vision.parameters(): p.requires_grad = False
        
        # Simple MLP for tabular
        self.tab_mlp = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(vdim + 32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
    def forward(self, img, feat):
        with torch.no_grad(): v = self.vision(img)
        t = self.tab_mlp(feat)
        return self.classifier(torch.cat([v, t], 1))

# ============================================================
# TRAINING
# ============================================================
def train_epoch(model, loader, opt, crit, scaler, device, clip, mixup_alpha):
    model.train()
    total_loss, preds, labels = 0, [], []
    for img, feat, y in tqdm(loader, desc='Train', leave=False):
        img, feat, y = img.to(device), feat.to(device), y.to(device)
        if mixup_alpha > 0:
            img, y_a, y_b, lam = mixup_data(img, y, mixup_alpha)
        opt.zero_grad()
        if USE_AMP and device.type=='cuda':
            with torch.cuda.amp.autocast():
                out = model(img, feat)
                if mixup_alpha > 0:
                    loss = mixup_criterion(crit, out, y_a, y_b, lam)
                else:
                    loss = crit(out, y)
            scaler.scale(loss).backward()
            if clip>0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(img, feat)
            if mixup_alpha > 0:
                loss = mixup_criterion(crit, out, y_a, y_b, lam)
            else:
                loss = crit(out, y)
            loss.backward()
            if clip>0: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        total_loss += loss.item() * len(y)
        # For accuracy, use original y (not mixed)
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())
    return total_loss/len(loader.dataset), f1_score(labels, preds, average='macro')

@torch.no_grad()
def evaluate(model, loader, crit, device):
    model.eval()
    total_loss, preds, labels = 0, [], []
    for img, feat, y in tqdm(loader, desc='Eval', leave=False):
        img, feat, y = img.to(device), feat.to(device), y.to(device)
        out = model(img, feat)
        loss = crit(out, y)
        total_loss += loss.item() * len(y)
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())
    return total_loss/len(loader.dataset), f1_score(labels, preds, average='macro'), preds, labels

# ============================================================
# MAIN
# ============================================================
def main():
    print("Loading data...")
    train_ds = BinaryDataset(os.path.join(DATA_ROOT,"train"), TRAIN_CSV, train_tf, fit_scaler=True)
    scaler = train_ds.scaler
    le = train_ds.label_encoder
    val_ds   = BinaryDataset(os.path.join(DATA_ROOT,"val"), VAL_CSV, eval_tf, scaler=scaler, label_encoder=le)
    test_ds  = BinaryDataset(os.path.join(DATA_ROOT,"test"), TEST_CSV, eval_tf, scaler=scaler, label_encoder=le)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds, BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_ds, BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    
    print(f"Features: {train_ds.feature_cols}")
    model = LightHybrid(len(train_ds.feature_cols), dropout=DROPOUT).to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    opt = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5)
    scaler = torch.cuda.amp.GradScaler() if USE_AMP and DEVICE.type=='cuda' else None
    
    swa_model, swa_sched = None, None
    if USE_SWA:
        from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
        swa_model = AveragedModel(model)
        swa_sched = SWALR(opt, swa_lr=SWA_LR)
    
    mixup_alpha = MIXUP_ALPHA if USE_MIXUP else 0.0
    best_f1, best_ep, patience = 0.0, 0, 0
    for epoch in range(1, NUM_EPOCHS+1):
        train_loss, train_f1 = train_epoch(model, train_loader, opt, crit, scaler, DEVICE, GRAD_CLIP, mixup_alpha)
        val_loss, val_f1, _, _ = evaluate(model, val_loader, crit, DEVICE)
        if USE_SWA and epoch >= SWA_START:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            sched.step(val_f1)
        print(f"Epoch {epoch:2d} | Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f} | LR: {opt.param_groups[0]['lr']:.2e}", flush=True)
        if val_f1 > best_f1 + F1_THRESHOLD:
            best_f1, best_ep = val_f1, epoch
            torch.save(model.state_dict(), "/kaggle/working/best_light_hybrid.pth")
            print(f"   ✅ Best model (val_f1: {val_f1:.4f})", flush=True)
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"⏹️ Early stopping at epoch {epoch}", flush=True)
                break
    
    # Test evaluation
    model.load_state_dict(torch.load("/kaggle/working/best_light_hybrid.pth"))
    if USE_SWA and best_ep >= SWA_START:
        update_bn(train_loader, swa_model, device=DEVICE)
        swa_model.eval()
        _, test_f1, preds, labels = evaluate(swa_model, test_loader, crit, DEVICE)
    else:
        _, test_f1, preds, labels = evaluate(model, test_loader, crit, DEVICE)
    print(f"\n{'='*50}\nTEST MACRO F1: {test_f1:.4f}\n{'='*50}")
    print(classification_report(labels, preds, target_names=le.classes_))
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix - Light Hybrid')
    plt.savefig('/kaggle/working/cm_light.png')
    plt.show()

if __name__ == "__main__":
    main()
Device: cuda
Loading data...
Balanced samples: 5916
Balanced samples: 1844
Balanced samples: 3282
Features: ['returns', 'rsi_14', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio', 'price_position', 'returns_lag1', 'volume_ratio_lag1', 'returns_vol5', 'volume_momentum']
                                                      
Epoch  1 | Train F1: 0.5099 | Val F1: 0.4183 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.4183)
                                                      
Epoch  2 | Train F1: 0.5210 | Val F1: 0.4895 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.4895)
                                                      
Epoch  3 | Train F1: 0.5341 | Val F1: 0.4887 | LR: 1.00e-03
                                                      
Epoch  4 | Train F1: 0.5313 | Val F1: 0.4925 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.4925)
                                                      
Epoch  5 | Train F1: 0.5299 | Val F1: 0.5168 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.5168)
                                                      
Epoch  6 | Train F1: 0.5351 | Val F1: 0.5170 | LR: 1.00e-03
                                                      
Epoch  7 | Train F1: 0.5447 | Val F1: 0.4963 | LR: 1.00e-03
                                                      
Epoch  8 | Train F1: 0.5429 | Val F1: 0.4940 | LR: 1.00e-03
                                                      
Epoch  9 | Train F1: 0.5540 | Val F1: 0.4615 | LR: 1.00e-03
                                                      
Epoch 10 | Train F1: 0.5436 | Val F1: 0.4925 | LR: 9.76e-04
                                                      
Epoch 11 | Train F1: 0.5488 | Val F1: 0.4917 | LR: 9.05e-04
                                                      
Epoch 12 | Train F1: 0.5572 | Val F1: 0.4921 | LR: 7.96e-04
                                                      
Epoch 13 | Train F1: 0.5494 | Val F1: 0.4845 | LR: 6.58e-04
                                                      
Epoch 14 | Train F1: 0.5591 | Val F1: 0.4845 | LR: 5.05e-04
                                                      
Epoch 15 | Train F1: 0.5639 | Val F1: 0.4729 | LR: 3.52e-04
                                                      
Epoch 16 | Train F1: 0.5449 | Val F1: 0.5026 | LR: 2.14e-04
                                                      
Epoch 17 | Train F1: 0.5544 | Val F1: 0.4676 | LR: 1.05e-04
⏹️ Early stopping at epoch 17
                                                     
==================================================
TEST MACRO F1: 0.5049
==================================================
              precision    recall  f1-score   support

        Down       0.51      0.48      0.49      1641
          Up       0.50      0.53      0.52      1641

    accuracy                           0.51      3282
   macro avg       0.51      0.51      0.50      3282
weighted avg       0.51      0.51      0.50      3282


 