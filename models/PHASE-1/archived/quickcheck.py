import pandas as pd
data = pd.read_csv("/kaggle/input/datasets/iiioooiso/data-3/CompleteUpdatedData.csv")
print(data.head())
print(data.size)
data["symbol"].unique()
# ============================================================
# LIGHTWEIGHT HYBRID: MobileNetV3 + MLP (Binary Up/Down)
# ============================================================
import os, numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import timm
from tqdm import tqdm

# Config
DATA_ROOT = "/kaggle/input/datasets/iiioooiso/hybrid/hybrid_dataset"
BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Features
FEATURES = ['returns','rsi_14','macd_hist','bb_width','atr_14','volume_ratio','price_position']

# Dataset (Binary, balanced)
class BinaryDataset(Dataset):
    def __init__(self, root, csv_path, transform=None, scaler=None, fit_scaler=False):
        df = pd.read_csv(csv_path)
        df = df[df['label'] != 'Neutral'].reset_index(drop=True)
        # Downsample to balance
        min_cnt = df['label'].value_counts().min()
        df = df.groupby('label').sample(n=min_cnt, random_state=42).reset_index(drop=True)
        self.df = df
        self.root = root
        self.transform = transform
        self.features = df[FEATURES].values.astype(np.float32)
        self.labels = LabelEncoder().fit_transform(df['label'])
        if fit_scaler:
            self.scaler = StandardScaler().fit(self.features)
        else:
            self.scaler = scaler
        self.features = self.scaler.transform(self.features)
        self.img_paths = df['image_path'].str.replace('\\','/', regex=False).values
    
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        img = Image.open(os.path.join(self.root, self.img_paths[i])).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, torch.tensor(self.features[i]), torch.tensor(self.labels[i])

# Transforms
tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                         transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

# Load data
train_ds = BinaryDataset(os.path.join(DATA_ROOT,'train'), TRAIN_CSV, tf, fit_scaler=True)
val_ds   = BinaryDataset(os.path.join(DATA_ROOT,'val'), VAL_CSV, tf, scaler=train_ds.scaler)
test_ds  = BinaryDataset(os.path.join(DATA_ROOT,'test'), TEST_CSV, tf, scaler=train_ds.scaler)
train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds, BATCH_SIZE, num_workers=2, pin_memory=True)

# Model
class LightHybrid(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.vision = timm.create_model('mobilenetv3_small_100', pretrained=True)
        vdim = self.vision.classifier.in_features
        self.vision.classifier = nn.Identity()
        for p in self.vision.parameters(): p.requires_grad = False
        self.mlp = nn.Sequential(nn.Linear(n_feat,32), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(nn.Linear(vdim+32, 64), nn.ReLU(), nn.Dropout(0.4), nn.Linear(64,2))
    def forward(self, img, feat):
        with torch.no_grad(): v = self.vision(img)
        return self.head(torch.cat([v, self.mlp(feat)],1))

model = LightHybrid(len(FEATURES)).to(DEVICE)
opt = optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# Train
for epoch in range(EPOCHS):
    model.train()
    for img, feat, y in tqdm(train_loader, leave=False):
        img, feat, y = img.to(DEVICE), feat.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = criterion(model(img, feat), y)
        loss.backward()
        opt.step()
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for img, feat, y in val_loader:
            img, feat = img.to(DEVICE), feat.to(DEVICE)
            preds.extend(model(img, feat).argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    f1 = f1_score(labels, preds, average='macro')
    print(f"Epoch {epoch+1:2d} | Val F1: {f1:.4f}")

print("\n" + classification_report(labels, preds, target_names=['Down','Up']))
model.safetensors:   0%|          | 0.00/10.2M [00:00<?, ?B/s]
                                               
Epoch  1 | Val F1: 0.4220
                                               
Epoch  2 | Val F1: 0.3438
                                               
Epoch  3 | Val F1: 0.4804
                                               
Epoch  4 | Val F1: 0.4904
                                               
Epoch  5 | Val F1: 0.4733
                                               
Epoch  6 | Val F1: 0.5038
                                               
Epoch  7 | Val F1: 0.5024
                                               
Epoch  8 | Val F1: 0.5027
                                               
Epoch  9 | Val F1: 0.5188
                                               
Epoch 10 | Val F1: 0.4997
                                               
Epoch 11 | Val F1: 0.4897
                                               
Epoch 12 | Val F1: 0.5004
                                               
Epoch 13 | Val F1: 0.5021
                                               
Epoch 14 | Val F1: 0.4974
                                               
Epoch 15 | Val F1: 0.4906
                                               
Epoch 16 | Val F1: 0.5048
                                               
Epoch 17 | Val F1: 0.5005
                                               
Epoch 18 | Val F1: 0.4912
                                               
Epoch 19 | Val F1: 0.5029
                                               
Epoch 20 | Val F1: 0.5079

              precision    recall  f1-score   support

        Down       0.51      0.49      0.50       932
          Up       0.51      0.52      0.52       932

    accuracy                           0.51      1864
   macro avg       0.51      0.51      0.51      1864
weighted avg       0.51      0.51      0.51      1864

 