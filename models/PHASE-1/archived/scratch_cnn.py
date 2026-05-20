import pandas as pd
data = pd.read_csv("/kaggle/input/datasets/iiioooiso/data-3/CompleteUpdatedData.csv")
print(data.head())
print(data.size)
data["symbol"].unique()
# ============================================================
# BREAKTHROUGH HYBRID: Custom CNN + MLP with Gated Fusion
# ============================================================
import os, sys, gc, math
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

# ============================================================
# CONFIGURATION
# ============================================================
DATA_ROOT = "/kaggle/input/datasets/iiioooiso/hybrid/hybrid_dataset"
TRAIN_CSV = os.path.join(DATA_ROOT, "train", "metadata_train.csv")
VAL_CSV   = os.path.join(DATA_ROOT, "val", "metadata_val.csv")
TEST_CSV  = os.path.join(DATA_ROOT, "test", "metadata_test.csv")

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
USE_SWA = True
SWA_START = 15
SWA_LR = 1e-5
EARLY_STOP_PATIENCE = 20
F1_THRESHOLD = 0.002

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# ============================================================
# FEATURE ENGINEERING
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
# DATASET (Binary: Up/Down)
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
# TRANSFORMS
# ============================================================
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ============================================================
# CUSTOM CNN (Trained from Scratch)
# ============================================================
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
    def forward(self, x): return self.pointwise(self.depthwise(x))

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        out += self.shortcut(x)
        return F.relu(out)

class CustomCandlestickCNN(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.layer1 = self._make_layer(32, 64, num_blocks=2, stride=2, dropout=0.2)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2, dropout=0.3)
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

# ============================================================
# GATED FUSION HYBRID MODEL
# ============================================================
class GatedHybridModel(nn.Module):
    def __init__(self, num_features, cnn_dropout=0.4, mlp_dropout=0.5):
        super().__init__()
        self.cnn = CustomCandlestickCNN(dropout=cnn_dropout)
        cnn_dim = self.cnn.feature_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(num_features, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU()
        )
        mlp_dim = 32
        
        self.gate = nn.Sequential(
            nn.Linear(cnn_dim + mlp_dim, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(cnn_dim + mlp_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(64, 2)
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

# ============================================================
# TRAINING UTILITIES
# ============================================================
def train_epoch(model, loader, opt, crit, scaler, device, clip):
    model.train()
    total_loss, preds, labels = 0, [], []
    for img, feat, y in tqdm(loader, desc='Train', leave=False):
        img, feat, y = img.to(device), feat.to(device), y.to(device)
        opt.zero_grad()
        if USE_AMP and device.type=='cuda':
            with torch.cuda.amp.autocast():
                out = model(img, feat)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            if clip>0: scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt); scaler.update()
        else:
            out = model(img, feat); loss = crit(out, y)
            loss.backward()
            if clip>0: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        total_loss += loss.item() * len(y)
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())
    return total_loss/len(loader.dataset), f1_score(labels, preds, average='macro')

@torch.no_grad()
def evaluate(model, loader, crit, device):
    model.eval()
    total_loss, preds, labels = 0, [], []
    for img, feat, y in tqdm(loader, desc='Eval', leave=False):
        img, feat, y = img.to(device), feat.to(device), y.to(device)
        out = model(img, feat); loss = crit(out, y)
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
    model = GatedHybridModel(len(train_ds.feature_cols)).to(DEVICE)
    class_weights = compute_class_weight('balanced', classes=np.unique(train_ds.y), y=train_ds.y)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    opt = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8)
    scaler = torch.cuda.amp.GradScaler() if USE_AMP and DEVICE.type=='cuda' else None
    
    swa_model, swa_sched = None, None
    if USE_SWA:
        from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
        swa_model = AveragedModel(model)
        swa_sched = SWALR(opt, swa_lr=SWA_LR)
    
    best_f1, best_ep, patience = 0.0, 0, 0
    for epoch in range(1, NUM_EPOCHS+1):
        train_loss, train_f1 = train_epoch(model, train_loader, opt, crit, scaler, DEVICE, GRAD_CLIP)
        val_loss, val_f1, _, _ = evaluate(model, val_loader, crit, DEVICE)
        if USE_SWA and epoch >= SWA_START: swa_model.update_parameters(model); swa_sched.step()
        else: sched.step(val_f1)
        print(f"Epoch {epoch:2d} | Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f} | LR: {opt.param_groups[0]['lr']:.2e}", flush=True)
        if val_f1 > best_f1 + F1_THRESHOLD:
            best_f1, best_ep = val_f1, epoch
            torch.save(model.state_dict(), "/kaggle/working/best_breakthrough.pth")
            print(f"   ✅ Best model (val_f1: {val_f1:.4f})", flush=True)
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"⏹️ Early stopping at epoch {epoch}", flush=True); break
    
    model.load_state_dict(torch.load("/kaggle/working/best_breakthrough.pth"))
    if USE_SWA and best_ep >= SWA_START:
        update_bn(train_loader, swa_model, device=DEVICE); swa_model.eval()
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
    plt.title('Confusion Matrix - Breakthrough Hybrid')
    plt.savefig('/kaggle/working/cm_breakthrough.png')
    plt.show()

if __name__ == "__main__":
    main()
Device: cuda
Loading data...
Balanced samples: 5916
Balanced samples: 1844
Balanced samples: 3282
Features: ['returns', 'rsi_14', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio', 'price_position', 'returns_lag1', 'volume_ratio_lag1', 'returns_vol5', 'volume_momentum']
                                                      
Epoch  1 | Train F1: 0.4929 | Val F1: 0.3668 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.3668)
                                                      
Epoch  2 | Train F1: 0.5095 | Val F1: 0.3917 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.3917)
                                                      
Epoch  3 | Train F1: 0.4971 | Val F1: 0.4468 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.4468)
                                                      
Epoch  4 | Train F1: 0.5122 | Val F1: 0.5053 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.5053)
                                                      
Epoch  5 | Train F1: 0.5242 | Val F1: 0.5209 | LR: 1.00e-03
   ✅ Best model (val_f1: 0.5209)
                                                      
Epoch  6 | Train F1: 0.5182 | Val F1: 0.3857 | LR: 1.00e-03
                                                      
Epoch  7 | Train F1: 0.5203 | Val F1: 0.4949 | LR: 1.00e-03
                                                      
Epoch  8 | Train F1: 0.5220 | Val F1: 0.5183 | LR: 1.00e-03
                                                      
Epoch  9 | Train F1: 0.5107 | Val F1: 0.3831 | LR: 1.00e-03
                                                      
Epoch 10 | Train F1: 0.5228 | Val F1: 0.5219 | LR: 1.00e-03
                                                      
Epoch 11 | Train F1: 0.5097 | Val F1: 0.4540 | LR: 1.00e-03
                                                      
Epoch 12 | Train F1: 0.5286 | Val F1: 0.5188 | LR: 1.00e-03
                                                      
Epoch 13 | Train F1: 0.5192 | Val F1: 0.5001 | LR: 1.00e-03
                                                      
Epoch 14 | Train F1: 0.5253 | Val F1: 0.4756 | LR: 1.00e-03
                                                      
Epoch 15 | Train F1: 0.5258 | Val F1: 0.5195 | LR: 9.76e-04
                                                      
Epoch 16 | Train F1: 0.5309 | Val F1: 0.5178 | LR: 9.05e-04
                                                      
Epoch 17 | Train F1: 0.5263 | Val F1: 0.5220 | LR: 7.96e-04
                                                      
Epoch 18 | Train F1: 0.5263 | Val F1: 0.5167 | LR: 6.58e-04
                                                      
Epoch 19 | Train F1: 0.5226 | Val F1: 0.5215 | LR: 5.05e-04
                                                      
Epoch 20 | Train F1: 0.5361 | Val F1: 0.5156 | LR: 3.52e-04
                                                      
Epoch 21 | Train F1: 0.5448 | Val F1: 0.5270 | LR: 2.14e-04
   ✅ Best model (val_f1: 0.5270)
                                                      
Epoch 22 | Train F1: 0.5352 | Val F1: 0.5246 | LR: 1.05e-04
                                                      
Epoch 23 | Train F1: 0.5362 | Val F1: 0.5227 | LR: 3.42e-05
                                                      
Epoch 24 | Train F1: 0.5387 | Val F1: 0.5239 | LR: 1.00e-05
                                                      
Epoch 25 | Train F1: 0.5360 | Val F1: 0.5201 | LR: 1.00e-05
                                                      
Epoch 26 | Train F1: 0.5387 | Val F1: 0.5247 | LR: 1.00e-05
                                                      
Epoch 27 | Train F1: 0.5393 | Val F1: 0.5219 | LR: 1.00e-05
                                                      
Epoch 28 | Train F1: 0.5466 | Val F1: 0.5242 | LR: 1.00e-05
                                                      
Epoch 29 | Train F1: 0.5427 | Val F1: 0.5226 | LR: 1.00e-05
                                                      
Epoch 30 | Train F1: 0.5447 | Val F1: 0.5243 | LR: 1.00e-05
                                                      
Epoch 31 | Train F1: 0.5450 | Val F1: 0.5190 | LR: 1.00e-05
                                                      
Epoch 32 | Train F1: 0.5477 | Val F1: 0.5231 | LR: 1.00e-05
                                                      
Epoch 33 | Train F1: 0.5397 | Val F1: 0.5233 | LR: 1.00e-05
                                                      
Epoch 34 | Train F1: 0.5421 | Val F1: 0.5215 | LR: 1.00e-05
                                                      
Epoch 35 | Train F1: 0.5449 | Val F1: 0.5281 | LR: 1.00e-05
                                                      
Epoch 36 | Train F1: 0.5480 | Val F1: 0.5233 | LR: 1.00e-05
                                                      
Epoch 37 | Train F1: 0.5414 | Val F1: 0.5268 | LR: 1.00e-05
                                                      
Epoch 38 | Train F1: 0.5332 | Val F1: 0.5245 | LR: 1.00e-05
                                                      
Epoch 39 | Train F1: 0.5389 | Val F1: 0.5259 | LR: 1.00e-05
                                                      
Epoch 40 | Train F1: 0.5388 | Val F1: 0.5245 | LR: 1.00e-05
                                                      
Epoch 41 | Train F1: 0.5352 | Val F1: 0.5238 | LR: 1.00e-05
⏹️ Early stopping at epoch 41
---------------------------------------------------------------------------
TypeError                                 Traceback (most recent call last)
/tmp/ipykernel_2302/4141261491.py in <cell line: 0>()
    317 
    318 if __name__ == "__main__":
--> 319     main()

/tmp/ipykernel_2302/4141261491.py in main()
    300     model.load_state_dict(torch.load("/kaggle/working/best_breakthrough.pth"))
    301     if USE_SWA and best_ep >= SWA_START:
--> 302         update_bn(train_loader, swa_model, device=DEVICE); swa_model.eval()
    303         _, test_f1, preds, labels = evaluate(swa_model, test_loader, crit, DEVICE)
    304     else:

/usr/local/lib/python3.12/dist-packages/torch/utils/_contextlib.py in decorate_context(*args, **kwargs)
    114     def decorate_context(*args, **kwargs):
    115         with ctx_factory():
--> 116             return func(*args, **kwargs)
    117 
    118     return decorate_context

/usr/local/lib/python3.12/dist-packages/torch/optim/swa_utils.py in update_bn(loader, model, device)
    348             input = input.to(device)
    349 
--> 350         model(input)
    351 
    352     for bn_module in momenta.keys():

/usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _wrapped_call_impl(self, *args, **kwargs)
   1734             return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
   1735         else:
-> 1736             return self._call_impl(*args, **kwargs)
   1737 
   1738     # torchrec tests the code consistency with the following code

/usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _call_impl(self, *args, **kwargs)
   1745                 or _global_backward_pre_hooks or _global_backward_hooks
   1746                 or _global_forward_hooks or _global_forward_pre_hooks):
-> 1747             return forward_call(*args, **kwargs)
   1748 
   1749         result = None

/usr/local/lib/python3.12/dist-packages/torch/optim/swa_utils.py in forward(self, *args, **kwargs)
    230     def forward(self, *args, **kwargs):
    231         """Forward pass."""
--> 232         return self.module(*args, **kwargs)
    233 
    234     def update_parameters(self, model: Module):

/usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _wrapped_call_impl(self, *args, **kwargs)
   1734             return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
   1735         else:
-> 1736             return self._call_impl(*args, **kwargs)
   1737 
   1738     # torchrec tests the code consistency with the following code

/usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _call_impl(self, *args, **kwargs)
   1745                 or _global_backward_pre_hooks or _global_backward_hooks
   1746                 or _global_forward_hooks or _global_forward_pre_hooks):
-> 1747             return forward_call(*args, **kwargs)
   1748 
   1749         result = None

TypeError: GatedHybridModel.forward() missing 1 required positional argument: 'feat'
 