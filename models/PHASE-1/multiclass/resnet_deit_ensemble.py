"""
Ensemble Training: ResNet50 + DeiT-Tiny with Class Weights.

Three-class candlestick classification (Down / Neutral / Up).
Simple softmax averaging ensemble with class-balanced loss and label smoothing.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
from tqdm import tqdm
import timm
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

DATA_DIR = "/kaggle/input/datasets/iiioooiso/candle-stick/data"
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
IMG_SIZE = 224
NUM_CLASSES = 3
CLASS_NAMES = ['Down', 'Neutral', 'Up']

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.0),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_ds = ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transform)
val_ds = ImageFolder(os.path.join(DATA_DIR, 'val'), transform=eval_transform)
test_ds = ImageFolder(os.path.join(DATA_DIR, 'test'), transform=eval_transform)

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

train_labels = [label for _, label in train_ds.samples]
class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
print(f"Class weights: {class_weights}")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)


def get_resnet50():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(2048, NUM_CLASSES)
    return model


def get_deit_tiny():
    return timm.create_model('deit_tiny_patch16_224', pretrained=True, num_classes=NUM_CLASSES)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct = 0, 0
    for imgs, labels in tqdm(loader, desc='Train', leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0, 0
    all_preds, all_labels = [], []
    for imgs, labels in tqdm(loader, desc='Eval', leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / len(loader.dataset), correct / len(loader.dataset), all_preds, all_labels


def train_model(model, model_name, epochs, lr, wd, patience=5):
    model = model.to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_acc = 0
    best_epoch = 0
    counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print(f"\nTraining {model_name}...")
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_acc)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"/kaggle/working/{model_name}_best.pth")
            print(f"   Best model saved (val_acc: {val_acc:.4f})")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\n{model_name} training complete. Best val_acc: {best_acc:.4f} at epoch {best_epoch}")
    return model, history


@torch.no_grad()
def ensemble_predict(model1, model2, loader):
    model1.eval()
    model2.eval()
    all_preds, all_probs, all_labels = [], [], []

    for imgs, labels in tqdm(loader, desc='Ensemble Eval'):
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        out1 = torch.softmax(model1(imgs), dim=1)
        out2 = torch.softmax(model2(imgs), dim=1)
        avg_out = (out1 + out2) / 2
        preds = avg_out.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(avg_out.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return all_preds, all_probs, all_labels


def main():
    resnet50, hist_resnet = train_model(get_resnet50(), "ResNet50", NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY)
    deit_tiny, hist_deit = train_model(get_deit_tiny(), "DeiT-Tiny", NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY)

    print("\nEvaluating Ensemble on Test Set...")
    ensemble_preds, ensemble_probs, test_labels = ensemble_predict(resnet50, deit_tiny, test_loader)

    resnet50.load_state_dict(torch.load("/kaggle/working/ResNet50_best.pth"))
    deit_tiny.load_state_dict(torch.load("/kaggle/working/DeiT-Tiny_best.pth"))

    _, resnet_acc, resnet_preds, _ = evaluate(resnet50, test_loader, criterion, DEVICE)
    _, deit_acc, deit_preds, _ = evaluate(deit_tiny, test_loader, criterion, DEVICE)

    ensemble_acc = accuracy_score(test_labels, ensemble_preds)
    ensemble_precision, ensemble_recall, ensemble_f1, _ = precision_recall_fscore_support(
        test_labels, ensemble_preds, average='weighted'
    )

    print("\n" + "=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    print(f"ResNet50     - Accuracy: {resnet_acc:.4f}")
    print(f"DeiT-Tiny    - Accuracy: {deit_acc:.4f}")
    print(f"Ensemble     - Accuracy: {ensemble_acc:.4f}")
    print("-" * 50)
    print(f"Ensemble - Precision: {ensemble_precision:.4f}")
    print(f"Ensemble - Recall:    {ensemble_recall:.4f}")
    print(f"Ensemble - F1-score:  {ensemble_f1:.4f}")
    print("=" * 50)

    print("\nEnsemble Classification Report:")
    print(classification_report(test_labels, ensemble_preds, target_names=CLASS_NAMES))

    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(test_labels, ensemble_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Ensemble')
    plt.savefig('/kaggle/working/ensemble_confusion_matrix.png', dpi=100, bbox_inches='tight')
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ['loss', 'acc']):
        ax.plot(hist_resnet[f'val_{metric}'], label='ResNet50')
        ax.plot(hist_deit[f'val_{metric}'], label='DeiT-Tiny')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'Validation {metric.capitalize()}')
        ax.legend()
    plt.tight_layout()
    plt.savefig('/kaggle/working/ensemble_training_curves.png', dpi=100)
    plt.show()

    print("\nEnsemble evaluation complete. Outputs saved to /kaggle/working/")


if __name__ == "__main__":
    main()