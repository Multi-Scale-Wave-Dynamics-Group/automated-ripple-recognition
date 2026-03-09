import os
import time
import numpy as np
from collections import Counter
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torchvision import datasets, transforms
from nets.RippleCNN import RippleCNN
from nets.RippleSE import RippleSEModel
from nets.RippleAdvanced import AdvancedRippleNet

# ==============================================================
# DEVICE SETUP
# ==============================================================
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
print(f"📦 Using device: {device}")

# ==============================================================
# DATASET SETUP
# ==============================================================
data_dir = "rippleData"
synthetic_data_dir = "syntheticRippleData"
alo_data_dir = "cropped_ripples"

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((41, 41)),
    transforms.RandomRotation(180),
    transforms.ToTensor(),
])

# Load datasets
real_dataset = datasets.ImageFolder(data_dir, transform=transform)
synthetic_dataset = datasets.ImageFolder(synthetic_data_dir, transform=transform)
alo_dataset = datasets.ImageFolder(alo_data_dir, transform=transform)
combined_dataset = alo_dataset
#combined_dataset = ConcatDataset([real_dataset, synthetic_dataset, alo_dataset])
num_classes = len(real_dataset.classes)
label_counts = Counter([label for _, label in combined_dataset])
print(f"📊 Label distribution: {label_counts}")

# Split
train_size = int(0.8 * len(combined_dataset))
val_size = len(combined_dataset) - train_size
train_dataset, val_dataset = random_split(combined_dataset, [train_size, val_size])

# DataLoaders (pin_memory=True for GPU)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,
                          num_workers=4, pin_memory=(device.type == "cuda"))
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                        num_workers=4, pin_memory=(device.type == "cuda"))

# ==============================================================
# MODEL SETUP
# ==============================================================
criterion = nn.CrossEntropyLoss()

# Optionally wrap model in DataParallel for multi-GPU
def to_device(model):
    if torch.cuda.device_count() > 1:
        print(f"⚙️ Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    return model.to(device)

models = {
    "RippleAdvanced": to_device(AdvancedRippleNet(num_classes=num_classes)),
    "RippleSE": to_device(RippleSEModel(num_classes=num_classes)),
    # "RippleCNN": to_device(RippleCNN(num_classes=num_classes)),  # Uncomment if needed
}

# ==============================================================
# TRAINING UTILITIES
# ==============================================================
def evaluate_model(model, val_loader):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            print(outputs.argmax(1))
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total, total_loss / len(val_loader)


def train_model(model, train_loader, val_loader, epochs=30, lr=0.001):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    history = {"train_acc": [], "val_acc": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for inputs, labels in tqdm(train_loader, desc=f"🌀 Epoch {epoch}/{epochs}", leave=False):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            # Mixed precision forward
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            # Backward + optimize
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        val_acc, val_loss = evaluate_model(model, val_loader)
        scheduler.step()

        epoch_time = time.time() - start_time
        print(f"📈 Epoch {epoch:02d}/{epochs} | Train Acc: {train_acc:.3f} | "
              f"Val Acc: {val_acc:.3f} | Val Loss: {val_loss:.3f} | Time: {epoch_time:.1f}s")

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_loss"].append(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"best_{model.__class__.__name__}.pth")
            print(f"✅ Saved best model: best_{model.__class__.__name__}.pth")

        torch.cuda.empty_cache()

    return history

# ==============================================================
# RUN TRAINING
# ==============================================================
if __name__ == "__main__":
    histories = {}
    for name, model in models.items():
        print(f"\n🚀 Training model: {name}")
        histories[name] = train_model(model, train_loader, val_loader)
