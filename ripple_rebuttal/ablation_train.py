"""Train one source-linked normalization/architecture ablation run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from .utils import git_provenance, load_config, package_versions, seed_everything, write_csv, write_json


class PatchDataset:
    """Load raw float patches and apply recorded full-frame normalization."""

    def __init__(self, rows: list[dict[str, str]], normalization: str, *, augment: bool, seed: int):
        import torch

        self.rows, self.normalization, self.augment, self.seed = rows, normalization, augment, seed
        self.epoch = 0
        self._torch_dataset = torch.utils.data.Dataset

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int):
        import numpy as np
        import torch
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import rotate

        row = self.rows[index]
        patch = np.load(row["patch_path"]).astype(np.float32)
        if self.normalization == "mad":
            center, spread = float(row["frame_median"]), float(row["frame_mad"])
        elif self.normalization == "standard":
            center, spread = float(row["frame_mean"]), float(row["frame_std"])
        else:
            raise ValueError(f"unsupported normalization: {self.normalization}")
        image = np.clip(0.5 * (patch - center) / (4.0 * spread) + 0.5, 0, 1)
        tensor = torch.from_numpy(image)[None]
        if self.augment:
            token = f"{self.seed}|{self.epoch}|{row['image_or_patch_id']}"
            angle_seed = int(hashlib.sha256(token.encode()).hexdigest()[:16], 16)
            angle = random.Random(angle_seed).uniform(-180.0, 180.0)
            tensor = rotate(tensor, angle, interpolation=InterpolationMode.BILINEAR)
        return tensor, int(row["class_index"]), index


def _metrics(labels: list[int], scores: list[float]) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_recall_curve, precision_score,
                                 recall_score, roc_auc_score, auc)

    truth, score = np.asarray(labels), np.asarray(scores)
    predicted = (score >= 0.5).astype(int)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision_curve, recall_curve, _ = precision_recall_curve(truth, score)
    brier = float(np.mean((score - truth) ** 2))
    ece = 0.0
    for lower in np.linspace(0, 1, 11)[:-1]:
        upper = lower + 0.1
        selected = (score >= lower) & (score < upper if upper < 1 else score <= upper)
        if selected.any():
            ece += float(selected.mean()) * abs(float(score[selected].mean()) - float(truth[selected].mean()))
    return {
        "sample_count": int(len(truth)), "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "pr_auc": float(auc(recall_curve[::-1], precision_curve[::-1])),
        "roc_auc": float(roc_auc_score(truth, score)),
        "brier_score": brier, "expected_calibration_error": ece,
        "confusion_matrix": matrix.tolist(),
    }


def _evaluate(model, loader, device: str, criterion):
    import torch

    model.eval(); total_loss = 0.0; labels: list[int] = []; scores: list[float] = []; indices: list[int] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for inputs, targets, batch_indices in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs); total_loss += float(criterion(logits, targets)) * len(targets)
            scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels.extend(targets.cpu().tolist()); indices.extend(batch_indices.tolist())
    elapsed = time.perf_counter() - started
    return total_loss / max(1, len(labels)), labels, scores, indices, elapsed


def train_one(config_path: Path, split_manifest: Path, repeat: int, output_root: Path,
              *, device: str = "auto", resume: bool = False, dry_run: bool = False) -> Path:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from nets.RippleCNN import RippleCNN
    from nets.RippleSE import RippleSEModel

    config = load_config(config_path)
    with split_manifest.open(newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    rows = [row for row in all_rows if int(row["repeat_number"]) == repeat]
    if not rows:
        raise ValueError(f"repeat {repeat} not found in {split_manifest}")
    seed = int(rows[0]["random_seed"])
    normalization, architecture = config["normalization"]["method"], config["architecture"]
    run_dir = output_root / f"repeat_{repeat}" / f"{normalization}_{architecture}_seed{seed}"
    status_path = run_dir / "status.json"
    if resume and status_path.exists() and json.loads(status_path.read_text()).get("status") == "COMPLETED":
        print(f"SKIPPED_RESUME {run_dir}"); return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    counts = {name: sum(row["split"] == name for row in rows) for name in ("train", "validation", "test")}
    if dry_run:
        write_json(status_path, {"status": "DRY_RUN", "counts": counts, "config": config,
                                 "repeat": repeat, "seed": seed, **git_provenance()})
        return run_dir
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    seed_everything(seed, deterministic=True)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    datasets = {
        "train": PatchDataset(train_rows, normalization, augment=True, seed=seed),
        "validation": PatchDataset(validation_rows, normalization, augment=False, seed=seed),
        "test": PatchDataset(test_rows, normalization, augment=False, seed=seed),
    }
    training = config["training"]
    batch_size = int(training["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, generator=generator,
                            num_workers=0, pin_memory=device == "cuda"),
        "validation": DataLoader(datasets["validation"], batch_size=batch_size, shuffle=False, num_workers=0,
                                 pin_memory=device == "cuda"),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, num_workers=0,
                           pin_memory=device == "cuda"),
    }
    model = (RippleCNN(num_classes=2) if architecture == "vanilla" else RippleSEModel(num_classes=2)).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]),
                                 weight_decay=float(training["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(training["step_size"]),
                                                gamma=float(training["gamma"]))
    epochs, patience = int(training["epochs"]), int(training["early_stopping_patience"])
    best_loss, best_epoch, stale = float("inf"), -1, 0
    history: list[dict[str, Any]] = []
    checkpoint_path = run_dir / "best.pt"
    training_started = time.perf_counter()
    for epoch in range(epochs):
        datasets["train"].set_epoch(epoch); model.train(); train_loss = 0.0; train_n = 0
        train_labels: list[int] = []; train_scores: list[float] = []
        for inputs, targets, _ in loaders["train"]:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True); logits = model(inputs); loss = criterion(logits, targets)
            loss.backward(); optimizer.step()
            train_loss += float(loss) * len(targets); train_n += len(targets)
            train_labels.extend(targets.detach().cpu().tolist())
            train_scores.extend(torch.softmax(logits.detach(), dim=1)[:, 1].cpu().tolist())
        val_loss, val_labels, val_scores, _, _ = _evaluate(model, loaders["validation"], device, criterion)
        train_metrics, val_metrics = _metrics(train_labels, train_scores), _metrics(val_labels, val_scores)
        history.append({"epoch": epoch + 1, "learning_rate": optimizer.param_groups[0]["lr"],
                        "train_loss": train_loss / train_n, "validation_loss": val_loss,
                        "train_precision": train_metrics["precision"], "train_recall": train_metrics["recall"],
                        "train_f1": train_metrics["f1"], "validation_precision": val_metrics["precision"],
                        "validation_recall": val_metrics["recall"], "validation_f1": val_metrics["f1"]})
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch + 1, 0
            torch.save({"model_state": model.state_dict(), "epoch": best_epoch, "validation_loss": best_loss,
                        "config": config, "repeat": repeat, "seed": seed,
                        "split_manifest": str(split_manifest.resolve())}, checkpoint_path)
        else:
            stale += 1
        scheduler.step()
        if stale >= patience:
            break
    training_time = time.perf_counter() - training_started
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    predictions: list[dict[str, Any]] = []
    split_metrics: dict[str, Any] = {}
    total_inference = 0.0
    for split_name, split_rows in (("validation", validation_rows), ("test", test_rows)):
        loss, labels, scores, indices, elapsed = _evaluate(model, loaders[split_name], device, criterion)
        total_inference += elapsed
        split_metrics[split_name] = {"loss": loss, **_metrics(labels, scores)}
        for label, score, index in zip(labels, scores, indices):
            row = split_rows[index]
            predictions.append({"split": split_name, "image_or_patch_id": row["image_or_patch_id"],
                                "observing_night_id": row["observing_night_id"], "event_id": row["event_id"],
                                "class_label": row["class_label"], "class_index": label, "model_score": score})
    stopping_epoch = history[-1]["epoch"]
    result = {"status": "COMPLETED", "split_repeat": repeat, "random_seed": seed,
              "normalization": normalization, "architecture": architecture,
              "negative_set": "spatially_separated_unadjudicated_background",
              "counts": counts, "metrics": split_metrics, "best_epoch": best_epoch,
              "stopping_epoch": stopping_epoch, "training_time_seconds": training_time,
              "inference_time_seconds": total_inference, "trainable_parameters": parameter_count,
              "checkpoint_path": str(checkpoint_path.resolve()), "config_path": str(config_path.resolve()),
              "split_manifest": str(split_manifest.resolve()), "device": device,
              "versions": package_versions(), **git_provenance()}
    write_csv(run_dir / "history.csv", history)
    write_csv(run_dir / "predictions.csv", predictions)
    write_json(run_dir / "metrics.json", result)
    write_json(status_path, result)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = train_one(args.config.resolve(), args.split_manifest.resolve(), args.repeat,
                     args.output_root.resolve(), device=args.device, resume=args.resume, dry_run=args.dry_run)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
