"""
Binary Candlestick Ensemble: MobileNetV3-Small + EfficientNet-B0.

Two-stage training: frozen backbone warmup then full fine-tuning.
SWA (Stochastic Weight Averaging) applied after warmup epochs.
Ensemble weights computed from validation accuracy.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import timm
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_DIR = "/kaggle/input/datasets/iiioooiso/newdata/candlestick_dataset_20k"

BATCH_SIZE = 64
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.05
DROPOUT = 0.2

SWA_START_EPOCH = 10
SWA_LR = 1e-5
PATIENCE = 20

CONFIDENCE_THRESHOLD = 0.6


class BinaryImageFolder(ImageFolder):
    """ImageFolder filtered to binary labels: Down=0, Up=1. Neutral samples excluded."""

    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)
        self.class_to_idx = {'Down': 0, 'Up': 1}
        new_samples = []
        for path, label in self.samples:
            if label == 0:   # Down
                new_samples.append((path, 0))
            elif label == 2: # Up
                new_samples.append((path, 1))
        self.samples = new_samples
        self.targets = [s[1] for s in self.samples]


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomApply([transforms.ColorJitter(0.1, 0.1)], p=0.5),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_ds = BinaryImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transform)
val_ds = BinaryImageFolder(os.path.join(DATA_DIR, 'val'), transform=eval_transform)
test_ds = BinaryImageFolder(os.path.join(DATA_DIR, 'test'), transform=eval_transform)

print(f"Device: {DEVICE}")
print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
print(f"Train class counts: {np.bincount(train_ds.targets)}")

labels = train_ds.targets
class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
print(f"Class weights: {class_weights.cpu().numpy()}")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)


def get_mobilenet():
    model = timm.create_model('mobilenetv3_small_100', pretrained=True)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(DROPOUT),
        nn.Linear(in_features, 2)
    )
    return model


def get_efficientnet():
    model = timm.create_model('efficientnet_b0', pretrained=True)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(DROPOUT),
        nn.Linear(in_features, 2)
    )
    return model


def unfreeze_backbone(model):
    """Enable gradient updates on all parameters."""
    for param in model.parameters():
        param.requires_grad = True


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, targets in tqdm(loader, desc='Train', leave=False):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == targets).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, confidence_threshold=None):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_probs, all_preds, all_labels = [], [], []
    for images, targets in tqdm(loader, desc='Eval', leave=False):
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)
        max_probs, preds = probs.max(1)
        total += images.size(0)
        correct += (preds == targets).sum().item()
        all_probs.extend(max_probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())

    acc = correct / total
    if confidence_threshold:
        mask = np.array(all_probs) > confidence_threshold
        filtered_preds = np.array(all_preds)[mask]
        filtered_labels = np.array(all_labels)[mask]
        if len(filtered_preds) > 0:
            conf_acc = accuracy_score(filtered_labels, filtered_preds)
            coverage = len(filtered_preds) / len(all_preds)
            print(f"   Confidence > {confidence_threshold}: Acc={conf_acc:.4f}, Coverage={coverage:.2%}")

    return total_loss / total, acc, all_preds, all_labels


def train_model(model, model_name, unfreeze_epoch=10):
    model = model.to(DEVICE)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR)

    best_acc = 0.0
    best_epoch = 0
    counter = 0

    print(f"\nTraining {model_name}...")

    for epoch in range(NUM_EPOCHS):
        if epoch == unfreeze_epoch:
            print(f"   Unfreezing backbone for {model_name}")
            unfreeze_backbone(model)
            optimizer = optim.AdamW(
                model.parameters(), lr=LEARNING_RATE * 0.1, weight_decay=WEIGHT_DECAY
            )
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2, eta_min=1e-6
            )
            swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR * 0.1)

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)

        if epoch >= SWA_START_EPOCH:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        print(
            f"Epoch {epoch+1:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"/kaggle/working/{model_name}_best.pth")
            print(f"   New best model (val_acc: {val_acc:.4f})")
            counter = 0
        else:
            counter += 1
            if counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if epoch >= SWA_START_EPOCH:
        update_bn(train_loader, swa_model, device=DEVICE)
        torch.save(swa_model.state_dict(), f"/kaggle/working/{model_name}_swa.pth")
        swa_model.eval()
        _, swa_acc, _, _ = evaluate(swa_model, val_loader, criterion, DEVICE)
        print(f"   SWA val_acc: {swa_acc:.4f}")
        return swa_model, swa_acc
    return model, best_acc


@torch.no_grad()
def ensemble_predict(model1, model2, loader, w1, w2, confidence_threshold=None):
    model1.eval()
    model2.eval()
    all_probs, all_preds, all_labels = [], [], []
    for images, targets in tqdm(loader, desc='Ensemble'):
        images, targets = images.to(DEVICE), targets.to(DEVICE)
        out1 = torch.softmax(model1(images), dim=1)
        out2 = torch.softmax(model2(images), dim=1)
        avg_out = w1 * out1 + w2 * out2
        max_probs, preds = avg_out.max(1)
        all_probs.extend(max_probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"\nEnsemble Test Accuracy: {acc:.4f}")

    if confidence_threshold:
        mask = np.array(all_probs) > confidence_threshold
        filtered_preds = np.array(all_preds)[mask]
        filtered_labels = np.array(all_labels)[mask]
        if len(filtered_preds) > 0:
            conf_acc = accuracy_score(filtered_labels, filtered_preds)
            coverage = len(filtered_preds) / len(all_preds)
            print(f"   Confidence > {confidence_threshold}: Acc={conf_acc:.4f}, Coverage={coverage:.2%}")

    return all_preds, all_labels


def main():
    model1, acc1 = train_model(get_mobilenet(), "MobileNetV3", unfreeze_epoch=10)
    model2, acc2 = train_model(get_efficientnet(), "EfficientNet-B0", unfreeze_epoch=10)

    w1 = acc1 / (acc1 + acc2)
    w2 = acc2 / (acc1 + acc2)
    print(f"\nEnsemble weights: MobileNetV3={w1:.3f}, EfficientNet-B0={w2:.3f}")

    print("\nFinal Ensemble Evaluation on Test Set")
    ensemble_preds, test_labels = ensemble_predict(
        model1, model2, test_loader, w1, w2, CONFIDENCE_THRESHOLD
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, ensemble_preds, average='binary'
    )
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    cm = confusion_matrix(test_labels, ensemble_preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
    plt.title('Ensemble (MobileNetV3 + EfficientNet-B0)')
    plt.savefig('/kaggle/working/ensemble_cm.png')
    plt.show()

    print("\nTraining complete.")


if __name__ == "__main__":
    main()