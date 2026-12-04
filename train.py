"""
Features
- Reproducibility: seeds + deterministic flags (optional)
- Train/Val split with optional stratification
- Mixed precision (CUDA) support
- Metrics: accuracy, precision, recall, F1 (weighted + macro optional)
- Confusion matrix + per-class report (optional)
- CSV logging (append-safe)
- Checkpointing: model/optimizer/scheduler/scaler/epoch/best
- Resume training seamlessly
- Early stopping (optional)
- Clean structure for multi-model experiments
"""

import os
import time
import json
import random
from dataclasses import dataclass, asdict
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, ConcatDataset, Subset
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

# Your models
from nets.RippleCNN import RippleCNN
from nets.RippleSE import RippleSEModel
from nets.RippleAdvanced import AdvancedRippleNet


# ==============================================================
# CONFIG
# ==============================================================

@dataclass
class Config:
    # Data
    data_dir: str = "rippleData"
    synthetic_data_dir: str = "syntheticRippleData"
    alo_data_dir: str = "cropped_ripples"
    use_concat: bool = False  # True => concat real + synthetic + alo
    image_size: int = 41
    batch_size: int = 64
    num_workers: int = 4

    # Split
    val_fraction: float = 0.2
    stratified_split: bool = True  # recommended if class imbalance exists

    # Training
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    step_size: int = 10
    gamma: float = 0.5

    # AMP (CUDA)
    use_amp: bool = True

    # Reproducibility
    seed: int = 42
    deterministic: bool = False  # set True if you want stricter reproducibility (can slow down)

    # Logging / outputs
    out_dir: str = "runs"
    save_best_by: str = "val_loss"  # "val_loss" or "val_f1"
    early_stopping: bool = True
    patience: int = 8  # epochs without improvement before stopping

    # Metrics
    average: str = "weighted"  # "weighted" is typical for imbalance; consider "macro" too
    also_macro: bool = True    # compute macro metrics in addition to weighted


# ==============================================================
# UTILITIES
# ==============================================================

def get_device():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"📦 Using device: {device}")
    return device


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def make_out_dirs(out_dir: str, exp_name: str):
    run_dir = os.path.join(out_dir, exp_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)
    return run_dir


def save_json(path: str, obj: dict):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def to_device(model, device):
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"⚙️ Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    return model.to(device)


def unwrap_model(model):
    # For saving/loading with DataParallel
    return model.module if isinstance(model, nn.DataParallel) else model


# ==============================================================
# DATA
# ==============================================================

def build_transforms(cfg: Config):
    return transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomRotation(180),
        transforms.ToTensor(),
    ])


def load_dataset(cfg: Config, transform):
    real = datasets.ImageFolder(cfg.data_dir, transform=transform)
    synth = datasets.ImageFolder(cfg.synthetic_data_dir, transform=transform)
    #alo = datasets.ImageFolder(cfg.alo_data_dir, transform=transform)

    if cfg.use_concat:
        combined = ConcatDataset([real, synth])
        # NOTE: class_to_idx mapping is per-dataset; ConcatDataset doesn't unify class names.
        # Prefer using one root folder with same classes OR ensure labels match across sets.
        # If your datasets share identical folder/class structure, you're fine.
    else:
        combined = real

    # "num_classes" from one dataset assumes consistent class folders across all sources.
    num_classes = len(real.classes)
    class_names = real.classes

    return combined, num_classes, class_names


def get_labels_from_dataset(ds):
    # Works for ImageFolder and Subset(ImageFolder). For ConcatDataset, you'd need more care.
    if isinstance(ds, datasets.ImageFolder):
        return [y for _, y in ds.samples]
    if isinstance(ds, Subset):
        # Subset of ImageFolder
        base = ds.dataset
        idxs = ds.indices
        return [base.samples[i][1] for i in idxs]
    # Fallback: brute force (slow for large datasets)
    return [ds[i][1] for i in range(len(ds))]


def stratified_train_val_split(dataset, val_fraction: float, seed: int):
    labels = get_labels_from_dataset(dataset)
    labels = np.array(labels)

    n = len(labels)
    indices = np.arange(n)

    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []

    for c in np.unique(labels):
        c_idx = indices[labels == c]
        rng.shuffle(c_idx)
        n_val = int(np.round(val_fraction * len(c_idx)))
        val_idx.extend(c_idx[:n_val].tolist())
        train_idx.extend(c_idx[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def make_loaders(cfg: Config, dataset, device):
    if cfg.stratified_split and not isinstance(dataset, ConcatDataset):
        train_ds, val_ds = stratified_train_val_split(dataset, cfg.val_fraction, cfg.seed)
    else:
        train_size = int((1 - cfg.val_fraction) * len(dataset))
        val_size = len(dataset) - train_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                        generator=torch.Generator().manual_seed(cfg.seed))

    # Label distribution (useful for debug)
    train_counts = Counter(get_labels_from_dataset(train_ds))
    val_counts = Counter(get_labels_from_dataset(val_ds))
    print(f"📊 Train label distribution: {train_counts}")
    print(f"📊 Val label distribution:   {val_counts}")

    pin = (device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=pin)
    return train_loader, val_loader, train_ds, val_ds


# ==============================================================
# METRICS
# ==============================================================

def compute_metrics(y_true, y_pred, average="weighted", also_macro=True):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )

    out = {
        "acc": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }

    if also_macro:
        pm, rm, f1m, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        out.update({
            "precision_macro": float(pm),
            "recall_macro": float(rm),
            "f1_macro": float(f1m),
        })

    return out


# ==============================================================
# TRAIN / EVAL
# ==============================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, use_amp=True):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    amp_enabled = (use_amp and device.type == "cuda")

    for inputs, labels in tqdm(loader, desc="Train", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        if amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        preds = outputs.argmax(1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader)
    metrics = compute_metrics(all_labels, all_preds, average="weighted", also_macro=False)
    metrics["loss"] = float(epoch_loss)
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=True, average="weighted", also_macro=True):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    amp_enabled = (use_amp and device.type == "cuda")

    for inputs, labels in tqdm(loader, desc="Val", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        running_loss += loss.item()
        preds = outputs.argmax(1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader)
    metrics = compute_metrics(all_labels, all_preds, average=average, also_macro=also_macro)
    metrics["loss"] = float(epoch_loss)
    return metrics, np.array(all_labels), np.array(all_preds)


# ==============================================================
# CHECKPOINTING / LOGGING
# ==============================================================

def checkpoint_paths(run_dir: str, model_name: str):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    return {
        "last": os.path.join(ckpt_dir, f"{model_name}_last.pth"),
        "best": os.path.join(ckpt_dir, f"{model_name}_best.pth"),
    }


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_score, cfg: Config):
    payload = {
        "epoch": epoch,
        "best_score": best_score,
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "cfg": asdict(cfg),
    }
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model_state"])

    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])

    return ckpt["epoch"], ckpt.get("best_score", None), ckpt.get("cfg", None)


def init_csv_logger(path: str):
    if not os.path.exists(path):
        df = pd.DataFrame(columns=[
            "epoch",
            "train_loss", "train_acc", "train_precision", "train_recall", "train_f1",
            "val_loss", "val_acc", "val_precision", "val_recall", "val_f1",
            "val_precision_macro", "val_recall_macro", "val_f1_macro",
            "lr", "epoch_time_sec"
        ])
        df.to_csv(path, index=False)


def append_csv(path: str, row: dict):
    pd.DataFrame([row]).to_csv(path, mode="a", header=False, index=False)


# ==============================================================
# EXPERIMENT RUNNER
# ==============================================================

def run_experiment(model_name: str, model, train_loader, val_loader, class_names, cfg: Config, device):
    exp_name = f"{model_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = make_out_dirs(cfg.out_dir, exp_name)

    # Save config
    save_json(os.path.join(run_dir, "config.json"), asdict(cfg))

    # Logging files
    csv_log = os.path.join(run_dir, "metrics.csv")
    init_csv_logger(csv_log)

    # Paths
    paths = checkpoint_paths(run_dir, model_name)

    # Loss, optimizer, scheduler, scaler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))

    # Resume if last checkpoint exists
    start_epoch = 1
    best_score = None
    if os.path.exists(paths["last"]):
        last_epoch, best_score, _ = load_checkpoint(
            paths["last"], model, optimizer, scheduler, scaler, device=device
        )
        start_epoch = last_epoch + 1
        print(f"🔄 Resumed {model_name} from epoch {start_epoch}")

    # Early stopping
    epochs_no_improve = 0

    # Decide what "best" means
    def score_from_val(val_metrics):
        if cfg.save_best_by == "val_f1":
            return val_metrics["f1"]
        # default: minimize val_loss (convert to negative so higher is better)
        return -val_metrics["loss"]

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, use_amp=cfg.use_amp
        )

        val_metrics, y_true, y_pred = evaluate(
            model, val_loader, criterion, device,
            use_amp=cfg.use_amp, average=cfg.average, also_macro=cfg.also_macro
        )

        scheduler.step()

        epoch_time = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        # Print
        print(
            f"📈 {model_name} | Epoch {epoch:03d}/{cfg.epochs} | "
            f"Train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} | "
            f"Val loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.4f} f1 {val_metrics['f1']:.4f} | "
            f"lr {lr_now:.2e} | {epoch_time:.1f}s"
        )

        # Write row
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],

            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],

            "val_precision_macro": val_metrics.get("precision_macro", np.nan),
            "val_recall_macro": val_metrics.get("recall_macro", np.nan),
            "val_f1_macro": val_metrics.get("f1_macro", np.nan),

            "lr": lr_now,
            "epoch_time_sec": epoch_time,
        }
        append_csv(csv_log, row)

        # Save "last" checkpoint every epoch
        save_checkpoint(paths["last"], model, optimizer, scheduler, scaler, epoch, best_score, cfg)

        # Save best
        current_score = score_from_val(val_metrics)
        improved = (best_score is None) or (current_score > best_score)
        if improved:
            best_score = current_score
            save_checkpoint(paths["best"], model, optimizer, scheduler, scaler, epoch, best_score, cfg)
            print(f"✅ Best checkpoint updated ({cfg.save_best_by})")

            # Save a report for the best epoch
            cm = confusion_matrix(y_true, y_pred)
            report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

            np.save(os.path.join(run_dir, "reports", f"confusion_matrix_epoch{epoch}.npy"), cm)
            with open(os.path.join(run_dir, "reports", f"classification_report_epoch{epoch}.txt"), "w") as f:
                f.write(report)

            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Early stopping
        if cfg.early_stopping and epochs_no_improve >= cfg.patience:
            print(f"⏹️ Early stopping: no improvement for {cfg.patience} epochs.")
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"📁 Run saved to: {run_dir}")
    return run_dir


# ==============================================================
# MAIN
# ==============================================================

def main():
    cfg = Config()
    device = get_device()
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    transform = build_transforms(cfg)
    dataset, num_classes, class_names = load_dataset(cfg, transform)

    # Safety check: if you used alo_dataset only but num_classes came from real_dataset
    # make sure class_names match across folders.
    print(f"🧪 num_classes={num_classes} | classes={class_names}")

    train_loader, val_loader, _, _ = make_loaders(cfg, dataset, device)

    # Build models
    models = {
        "RippleAdvanced": AdvancedRippleNet(num_classes=num_classes),
        "RippleSE": RippleSEModel(num_classes=num_classes),
        "RippleCNN": RippleCNN(num_classes=num_classes),
    }

    # Run each model as its own experiment
    for name, model in models.items():
        print(f"\n🚀 Training: {name}")
        model = to_device(model, device)
        run_experiment(name, model, train_loader, val_loader, class_names, cfg, device)


if __name__ == "__main__":
    main()