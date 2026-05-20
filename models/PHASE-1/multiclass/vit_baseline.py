"""
ViT-B/16 Training Script for Candlestick Image Classification.

Three-class classification (Down / Neutral / Up) using torchvision's ViT-B/16
with ImageNet-1K pretrained weights, cosine annealing, and early stopping.
Includes safe GPU fallback and Grad-CAM interpretability.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import vit_b_16, ViT_B_16_Weights
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import seaborn as sns
from tqdm import tqdm
import cv2
import warnings
warnings.filterwarnings('ignore')


def get_device():
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1).cuda()
            print("GPU available and working.")
            return torch.device('cuda')
        except RuntimeError as e:
            print(f"GPU error: {e}\nFalling back to CPU.")
            return torch.device('cpu')
    print("Using CPU.")
    return torch.device('cpu')


device = get_device()
print(f"Training on: {device}")

DATA_DIR = "/kaggle/input/datasets/iiioooiso/candle-stick/data"
BATCH_SIZE = 32 if device.type == 'cuda' else 16
NUM_EPOCHS = 15
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2
IMG_SIZE = 224
NUM_CLASSES = 3
CLASS_NAMES = ['Down', 'Neutral', 'Up']
EARLY_STOP_PATIENCE = 5
MODEL_SAVE_PATH = "/kaggle/working/best_vit_candlestick.pth"

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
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
print(f"Classes: {train_ds.class_to_idx}")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

weights = ViT_B_16_Weights.IMAGENET1K_V1
model = vit_b_16(weights=weights)
model.heads.head = nn.Linear(model.hidden_dim, NUM_CLASSES)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)


def train_epoch(model, loader, optimizer, criterion, device):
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


best_acc = 0
patience = 0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print("\nStarting training...")
for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
    scheduler.step()

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    print(f"Epoch {epoch+1:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"   Best model saved (val_acc: {val_acc:.4f})")
        patience = 0
    else:
        patience += 1
        if patience >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

model.load_state_dict(torch.load(MODEL_SAVE_PATH))
test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)

precision, recall, f1, _ = precision_recall_fscore_support(test_labels, test_preds, average='weighted')
print(f"\nTest Results:")
print(f"   Accuracy:  {test_acc:.4f}")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f}")
print(f"   F1-score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES))

cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Test Set')
plt.savefig('/kaggle/working/confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Val')
plt.title('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train')
plt.plot(history['val_acc'], label='Val')
plt.title('Accuracy')
plt.legend()
plt.savefig('/kaggle/working/training_curves.png', dpi=100, bbox_inches='tight')
plt.show()


class ViTGradCAM:
    """Grad-CAM for ViT using the final encoder block's activations."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        weights = self.gradients[:, 1:, :].mean(dim=1, keepdim=True)
        cam = (weights * self.activations[:, 1:, :]).sum(dim=-1)
        cam = cam.reshape(1, int(np.sqrt(cam.shape[1])), -1)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy()


def visualize_gradcam(model, dataset, idx, class_names, device):
    img_tensor, label = dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_disp = img_tensor.cpu().squeeze(0) * std + mean
    img_disp = img_disp.permute(1, 2, 0).numpy()
    img_disp = np.clip(img_disp, 0, 1)

    target_layer = model.encoder.layers[-1]
    grad_cam = ViTGradCAM(model, target_layer)
    cam = grad_cam.generate_cam(img_tensor)
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img_disp)
    plt.title(f"Original: {class_names[label]}")
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.imshow(cam, cmap='jet', alpha=0.7)
    plt.imshow(img_disp, alpha=0.5)
    plt.title("Grad-CAM")
    plt.axis('off')
    plt.subplot(1, 3, 3)
    plt.imshow(img_disp)
    plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title("Overlay")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'/kaggle/working/gradcam_sample_{idx}.png', dpi=100, bbox_inches='tight')
    plt.show()


print("\nGenerating Grad-CAM visualizations...")
for i in range(3):
    visualize_gradcam(model, test_ds, i, CLASS_NAMES, device)

