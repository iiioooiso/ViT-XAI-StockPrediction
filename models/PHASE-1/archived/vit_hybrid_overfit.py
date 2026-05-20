import pandas as pd
data = pd.read_csv("/kaggle/input/datasets/iiioooiso/data-3/CompleteUpdatedData.csv")
print(data.head())
print(data.size)
data["symbol"].unique()
# ============================================================
# HYBRID MODEL: ViT + MLP for BINARY Candlestick (FINAL)
# ============================================================
# - Binary classification (Up vs Down)
# - Aligned ViT input (224x224) – vit_base_patch16_224
# - Reduced core tabular features (8 indicators)
# - No ColorJitter (preserves red/green semantics)
# - Optional Gaussian noise on tabular features (generalization)
# - Increased dropout in classifier (0.4)
# - Gradient clipping, F1-based early stopping (with threshold)
# - Safe optimizer param groups
# - Optional learnable weighted fusion (alpha)
# - Mixed precision (AMP), SWA, gradual unfreezing
# ============================================================

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import timm
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_ROOT = "/kaggle/input/datasets/iiioooiso/hybrid/hybrid_dataset"   # Update with your dataset path
TRAIN_CSV = os.path.join(DATA_ROOT, "train", "metadata_train.csv")
VAL_CSV   = os.path.join(DATA_ROOT, "val", "metadata_val.csv")
TEST_CSV  = os.path.join(DATA_ROOT, "test", "metadata_test.csv")

# Image settings (aligned with ViT)
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 2

# Training
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
DROPOUT = 0.3
CLASSIFIER_DROPOUT = 0.4        # Increased dropout for final classifier
GRAD_CLIP = 1.0

# Regularization
GRADUAL_UNFREEZE = True
UNFREEZE_START_EPOCH = 5
USE_SWA = True
SWA_START = 10
SWA_LR = 1e-5
EARLY_STOP_PATIENCE = 15
F1_IMPROVEMENT_THRESHOLD = 0.002  # Minimum F1 gain to consider improvement

# Tabular feature noise (only during training)
USE_TABULAR_NOISE = True
TABULAR_NOISE_STD = 0.01

# Fusion type: "concat" (default), "weighted" (learnable alpha), or "gate" (sigmoid gate)
FUSION_TYPE = "weighted"   # "concat", "weighted", or "gate"

# Mixed precision
USE_AMP = True

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ============================================================
# SELECTED TABULAR FEATURES (non-redundant core)
# ============================================================
CORE_FEATURES = [
    'returns',          # price change
    'rsi_14',           # momentum
    'macd',             # trend strength
    'macd_hist',        # momentum change
    'bb_width',         # volatility
    'atr_14',           # true range volatility
    'volume_ratio',     # relative volume
    'price_position'    # position within recent range
]

# ============================================================
# CUSTOM DATASET (Image + Tabular)
# ============================================================
class HybridDataset(Dataset):
    def __init__(self, root_dir, metadata_csv, transform=None, scaler=None, fit_scaler=False,
                 label_encoder=None, training=False, drop_neutral=True):
        self.root_dir = root_dir
        self.transform = transform
        self.training = training
        self.metadata = pd.read_csv(metadata_csv)
        
        # 🔥 Fix 1: Drop Neutral samples if requested (temporary workaround)
        if drop_neutral:
            self.metadata = self.metadata[self.metadata['label'] != 'Neutral'].reset_index(drop=True)
            print(f"After dropping Neutral: {len(self.metadata)} samples remain.")
        
        # Use only core features
        available_features = [f for f in CORE_FEATURES if f in self.metadata.columns]
        self.feature_cols = available_features
        print(f"Using features: {self.feature_cols}")
        
        # Label encoding (fit only on train)
        if label_encoder is None:
            self.label_encoder = LabelEncoder()
            self.metadata['label_encoded'] = self.label_encoder.fit_transform(self.metadata['label'])
        else:
            self.label_encoder = label_encoder
            self.metadata['label_encoded'] = self.label_encoder.transform(self.metadata['label'])
        self.num_classes = len(self.label_encoder.classes_)
        print(f"Classes: {self.label_encoder.classes_}")
        
        self.X = self.metadata[self.feature_cols].values.astype(np.float32)
        self.y = self.metadata['label_encoded'].values
        
        # Scale numerical features
        if fit_scaler:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(self.X)
        else:
            self.scaler = scaler
            if self.scaler is not None:
                self.X = self.scaler.transform(self.X)
        
        # 🔥 Fix 2: Convert Windows backslashes to forward slashes (Linux compatibility)
        self.image_paths = self.metadata['image_path'].str.replace('\\', '/', regex=False).values
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_paths[idx])
        # Double-check path existence (optional, helpful for debugging)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        features = torch.tensor(self.X[idx], dtype=torch.float32)
        if self.training and USE_TABULAR_NOISE:
            noise = torch.randn_like(features) * TABULAR_NOISE_STD
            features = features + noise
        
        label = torch.tensor(self.y[idx], dtype=torch.long)
        return image, features, label

# ============================================================
# TRANSFORMS (No ColorJitter – preserves candle colors)
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================================
# HYBRID MODEL (with optional weighted fusion)
# ============================================================
class HybridModel(nn.Module):
    def __init__(self, num_classes, num_features, vit_model='vit_base_patch16_224', dropout=0.3,
                 fusion_type='weighted'):
        super().__init__()
        self.fusion_type = fusion_type
        
        # ViT branch
        self.vit = timm.create_model(vit_model, pretrained=True)
        vit_dim = self.vit.head.in_features
        self.vit.head = nn.Identity()
        
        # Tabular branch (MLP)
        self.tabular_mlp = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        tabular_dim = 32
        
        fusion_dim = vit_dim + tabular_dim
        
        # Fusion mechanism
        if fusion_type == 'weighted':
            self.alpha = nn.Parameter(torch.tensor(0.5))  # learnable weight
        elif fusion_type == 'gate':
            self.gate = nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim),
                nn.Sigmoid()
            )
        
        # Classifier head (with increased dropout)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(CLASSIFIER_DROPOUT),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, image, features):
        img_feat = self.vit(image)
        tab_feat = self.tabular_mlp(features)
        # L2 normalization to balance branches
        img_feat = nn.functional.normalize(img_feat, dim=1)
        tab_feat = nn.functional.normalize(tab_feat, dim=1)
        
        if self.fusion_type == 'weighted':
            # Learnable weighted combination before concat
            combined = torch.cat([self.alpha * img_feat, (1 - self.alpha) * tab_feat], dim=1)
        elif self.fusion_type == 'gate':
            combined = torch.cat([img_feat, tab_feat], dim=1)
            combined = combined * self.gate(combined)
        else:  # 'concat'
            combined = torch.cat([img_feat, tab_feat], dim=1)
        
        return self.classifier(combined)

# ============================================================
# TRAINING UTILITIES (with AMP, Gradient Clipping)
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, scaler, device, grad_clip):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []
    
    for images, features, labels in tqdm(loader, desc='Train', leave=False):
        images = images.to(device)
        features = features.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        if USE_AMP:
            with torch.cuda.amp.autocast():
                outputs = model(images, features)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images, features)
            loss = criterion(outputs, labels)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    
    for images, features, labels in tqdm(loader, desc='Eval', leave=False):
        images = images.to(device)
        features = features.to(device)
        labels = labels.to(device)
        outputs = model(images, features)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro'
    )
    return avg_loss, accuracy, macro_f1, all_preds, all_labels

# ============================================================
# MAIN
# ============================================================
def main():
    # -----------------------------------------------------------------
    # 1. Datasets (fit LabelEncoder & Scaler on train only)
    # -----------------------------------------------------------------
    train_dataset = HybridDataset(
        root_dir=os.path.join(DATA_ROOT, "train"),
        metadata_csv=TRAIN_CSV,
        transform=train_transform,
        fit_scaler=True,
        label_encoder=None,
        training=True,
        drop_neutral=True
    )
    scaler = train_dataset.scaler
    label_encoder = train_dataset.label_encoder
    num_classes = train_dataset.num_classes
    num_features = train_dataset.X.shape[1]
    print(f"Number of numerical features: {num_features}")
    
    val_dataset = HybridDataset(
        root_dir=os.path.join(DATA_ROOT, "val"),
        metadata_csv=VAL_CSV,
        transform=eval_transform,
        scaler=scaler,
        fit_scaler=False,
        label_encoder=label_encoder,
        training=False
    )
    test_dataset = HybridDataset(
        root_dir=os.path.join(DATA_ROOT, "test"),
        metadata_csv=TEST_CSV,
        transform=eval_transform,
        scaler=scaler,
        fit_scaler=False,
        label_encoder=label_encoder,
        training=False
    )
    
    # Binary balanced → simple shuffle is fine
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    
    # -----------------------------------------------------------------
    # 2. Model, Loss, Optimizer
    # -----------------------------------------------------------------
    model = HybridModel(num_classes=num_classes, num_features=num_features,
                        vit_model='vit_base_patch16_224', dropout=DROPOUT,
                        fusion_type=FUSION_TYPE)
    # Freeze ViT initially
    for param in model.vit.parameters():
        param.requires_grad = False
    model = model.to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    
    # Safe optimizer param groups
    param_groups = [
        {'params': model.vit.parameters(), 'lr': LEARNING_RATE * 0.1},
        {'params': model.tabular_mlp.parameters(), 'lr': LEARNING_RATE},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE},
    ]
    if hasattr(model, 'alpha'):
        param_groups.append({'params': [model.alpha], 'lr': LEARNING_RATE})
    elif hasattr(model, 'gate'):
        param_groups.append({'params': model.gate.parameters(), 'lr': LEARNING_RATE})
    
    optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if USE_AMP else None
    
    if USE_SWA:
        from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR)
    
    # -----------------------------------------------------------------
    # 3. Training Loop (F1-based early stopping with threshold)
    # -----------------------------------------------------------------
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    print("\n🚀 Starting final hybrid training (Binary Up/Down)...")
    for epoch in range(NUM_EPOCHS):
        # Gradual unfreezing
        if GRADUAL_UNFREEZE and epoch == UNFREEZE_START_EPOCH:
            print("🔓 Unfreezing ViT backbone...")
            for param in model.vit.parameters():
                param.requires_grad = True
            # Rebuild optimizer with all parameters
            param_groups = [
                {'params': model.vit.parameters(), 'lr': LEARNING_RATE * 0.1},
                {'params': model.tabular_mlp.parameters(), 'lr': LEARNING_RATE},
                {'params': model.classifier.parameters(), 'lr': LEARNING_RATE},
            ]
            if hasattr(model, 'alpha'):
                param_groups.append({'params': [model.alpha], 'lr': LEARNING_RATE})
            elif hasattr(model, 'gate'):
                param_groups.append({'params': model.gate.parameters(), 'lr': LEARNING_RATE})
            optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)
            if USE_SWA:
                swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR * 0.1)
            if USE_AMP:
                scaler = torch.cuda.amp.GradScaler()
        
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler, DEVICE, GRAD_CLIP)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        
        if USE_SWA and epoch >= SWA_START:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | LR: {current_lr:.2e}")
        
        # F1-based early stopping with improvement threshold
        if val_f1 > best_val_f1 + F1_IMPROVEMENT_THRESHOLD:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), "/kaggle/working/best_hybrid_final.pth")
            print(f"   ✅ Best model saved (val_f1: {val_f1:.4f}, val_acc: {val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"⏹️ Early stopping at epoch {epoch+1}")
                break
    
    # -----------------------------------------------------------------
    # 4. Test Evaluation
    # -----------------------------------------------------------------
    print("\n📊 Evaluating on test set...")
    model.load_state_dict(torch.load("/kaggle/working/best_hybrid_final.pth"))
    # Use SWA if available and best epoch occurred after SWA start
    use_swa_final = USE_SWA and best_epoch >= SWA_START
    if use_swa_final:
        print("🔄 Updating BN for SWA model...")
        update_bn(train_loader, swa_model, device=DEVICE)
        swa_model.eval()
        test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(swa_model, test_loader, criterion, DEVICE)
    else:
        test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    
    print(f"\n{'='*50}")
    print(f"TEST ACCURACY: {test_acc:.4f} | MACRO F1: {test_f1:.4f}")
    print(f"{'='*50}")
    
    target_names = label_encoder.classes_
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=target_names))
    
    # Confusion Matrix
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix - Hybrid Final')
    plt.savefig('/kaggle/working/confusion_hybrid_final.png')
    plt.show()
    
    # Training curves
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history['val_acc'], label='Val Acc')
    plt.plot(history['val_f1'], label='Val F1')
    plt.title('Validation Metrics')
    plt.legend()
    plt.savefig('/kaggle/working/training_curves_final.png')
    plt.show()
    
    print("\n✅ Training complete.")

if __name__ == "__main__":
    main()
Using device: cuda
After dropping Neutral: 6210 samples remain.
Using features: ['returns', 'rsi_14', 'macd', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio', 'price_position']
Classes: ['Down' 'Up']
Number of numerical features: 8
After dropping Neutral: 2015 samples remain.
Using features: ['returns', 'rsi_14', 'macd', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio', 'price_position']
Classes: ['Down' 'Up']
After dropping Neutral: 3318 samples remain.
Using features: ['returns', 'rsi_14', 'macd', 'macd_hist', 'bb_width', 'atr_14', 'volume_ratio', 'price_position']
Classes: ['Down' 'Up']
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
🚀 Starting final hybrid training (Binary Up/Down)...
                                                      
Epoch  1 | Train Loss: 0.7263 Acc: 0.5058 | Val Loss: 0.7048 Acc: 0.4903 F1: 0.4884 | LR: 9.14e-06
   ✅ Best model saved (val_f1: 0.4884, val_acc: 0.4903)
                                                      
Epoch  2 | Train Loss: 0.7151 Acc: 0.5229 | Val Loss: 0.7122 Acc: 0.4898 F1: 0.4815 | LR: 6.89e-06
                                                      
Epoch  3 | Train Loss: 0.7096 Acc: 0.5377 | Val Loss: 0.7033 Acc: 0.5027 F1: 0.5026 | LR: 4.11e-06
   ✅ Best model saved (val_f1: 0.5026, val_acc: 0.5027)
                                                      
Epoch  4 | Train Loss: 0.7056 Acc: 0.5309 | Val Loss: 0.7047 Acc: 0.4973 F1: 0.4972 | LR: 1.86e-06
                                                      
Epoch  5 | Train Loss: 0.7047 Acc: 0.5349 | Val Loss: 0.7054 Acc: 0.4849 F1: 0.4792 | LR: 1.00e-05
🔓 Unfreezing ViT backbone...
                                                      
Epoch  6 | Train Loss: 0.7164 Acc: 0.5052 | Val Loss: 0.7078 Acc: 0.4834 F1: 0.4523 | LR: 9.14e-06
                                                      
Epoch  7 | Train Loss: 0.6987 Acc: 0.5456 | Val Loss: 0.7171 Acc: 0.4650 F1: 0.4516 | LR: 6.89e-06
                                                      
Epoch  8 | Train Loss: 0.6820 Acc: 0.5704 | Val Loss: 0.7360 Acc: 0.5092 F1: 0.4873 | LR: 4.11e-06
                                                      
Epoch  9 | Train Loss: 0.6395 Acc: 0.6517 | Val Loss: 0.7671 Acc: 0.5136 F1: 0.4619 | LR: 1.86e-06
                                                      
Epoch 10 | Train Loss: 0.5852 Acc: 0.7079 | Val Loss: 0.7941 Acc: 0.5002 F1: 0.4938 | LR: 1.00e-05
                                                      
Epoch 11 | Train Loss: 0.5849 Acc: 0.7132 | Val Loss: 0.8287 Acc: 0.5107 F1: 0.4964 | LR: 9.78e-06
                                                      
Epoch 12 | Train Loss: 0.4849 Acc: 0.8110 | Val Loss: 0.9150 Acc: 0.5012 F1: 0.5011 | LR: 9.14e-06
                                                      
Epoch 13 | Train Loss: 0.3522 Acc: 0.9158 | Val Loss: 1.0696 Acc: 0.5047 F1: 0.4925 | LR: 8.15e-06
                                                      
Epoch 14 | Train Loss: 0.2720 Acc: 0.9704 | Val Loss: 1.4867 Acc: 0.4809 F1: 0.4085 | LR: 6.89e-06
                                                      
Epoch 15 | Train Loss: 0.2350 Acc: 0.9915 | Val Loss: 1.1462 Acc: 0.5186 F1: 0.5105 | LR: 5.50e-06
   ✅ Best model saved (val_f1: 0.5105, val_acc: 0.5186)
                                                      
Epoch 16 | Train Loss: 0.2217 Acc: 0.9948 | Val Loss: 1.3407 Acc: 0.5211 F1: 0.4837 | LR: 4.11e-06
                                                     
---------------------------------------------------------------------------
KeyboardInterrupt                         Traceback (most recent call last)
/tmp/ipykernel_538/2196474929.py in <cell line: 0>()
    495 
    496 if __name__ == "__main__":
--> 497     main()

/tmp/ipykernel_538/2196474929.py in main()
    414                 scaler = torch.cuda.amp.GradScaler()
    415 
--> 416         train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler, DEVICE, GRAD_CLIP)
    417         val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, DEVICE)
    418 

/tmp/ipykernel_538/2196474929.py in train_one_epoch(model, loader, optimizer, criterion, scaler, device, grad_clip)
    257                 scaler.unscale_(optimizer)
    258                 torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
--> 259             scaler.step(optimizer)
    260             scaler.update()
    261         else:

/usr/local/lib/python3.12/dist-packages/torch/amp/grad_scaler.py in step(self, optimizer, *args, **kwargs)
    455         ), "No inf checks were recorded for this optimizer."
    456 
--> 457         retval = self._maybe_opt_step(optimizer, optimizer_state, *args, **kwargs)
    458 
    459         optimizer_state["stage"] = OptState.STEPPED

/usr/local/lib/python3.12/dist-packages/torch/amp/grad_scaler.py in _maybe_opt_step(self, optimizer, optimizer_state, *args, **kwargs)
    349     ) -> Optional[float]:
    350         retval: Optional[float] = None
--> 351         if not sum(v.item() for v in optimizer_state["found_inf_per_device"].values()):
    352             retval = optimizer.step(*args, **kwargs)
    353         return retval

/usr/local/lib/python3.12/dist-packages/torch/amp/grad_scaler.py in <genexpr>(.0)
    349     ) -> Optional[float]:
    350         retval: Optional[float] = None
--> 351         if not sum(v.item() for v in optimizer_state["found_inf_per_device"].values()):
    352             retval = optimizer.step(*args, **kwargs)
    353         return retval

KeyboardInterrupt: 
 