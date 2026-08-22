#!/usr/bin/env python3
"""Diagnostic patch evaluation for the checkpoint used in full-frame deployment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if not total:
        return [math.nan, math.nan]
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, object]:
    predictions = [int(score > threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    accuracy = (tp + tn) / len(labels)
    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    specificity = tn / (tn + fp) if tn + fp else math.nan
    precision = tp / (tp + fp) if tp + fp else math.nan
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else math.nan
    balanced = (sensitivity + specificity) / 2
    return {
        "threshold": threshold,
        "patches": len(labels),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "accuracy": accuracy,
        "accuracy_wilson95": wilson(tp + tn, len(labels)),
        "balanced_accuracy": balanced,
        "ripple_precision": precision,
        "ripple_recall_sensitivity": sensitivity,
        "non_ripple_specificity": specificity,
        "ripple_f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ripple_rebuttal.manual_validation import _load_model

    classes = [("none", 0), ("ripple", 1)]
    rng = np.random.default_rng(args.seed)
    validation: list[tuple[Path, int]] = []
    class_counts: dict[str, dict[str, int]] = {}
    for class_name, label in classes:
        paths = sorted(path for path in (args.patch_root / class_name).iterdir() if path.is_file())
        indices = np.arange(len(paths))
        rng.shuffle(indices)
        count = int(round(args.validation_fraction * len(paths)))
        selected = sorted(int(index) for index in indices[:count])
        validation.extend((paths[index], label) for index in selected)
        class_counts[class_name] = {"all": len(paths), "validation": count}
    validation.sort(key=lambda item: str(item[0]))

    model = _load_model(args.checkpoint.resolve(), "cpu")
    labels: list[int] = []
    scores: list[float] = []
    rows: list[dict[str, object]] = []
    for start in range(0, len(validation), args.batch_size):
        batch = validation[start : start + args.batch_size]
        arrays = []
        for path, _ in batch:
            image = Image.open(path).convert("L").resize((41, 41))
            arrays.append(np.asarray(image, dtype=np.float32) / 255.0)
        tensor = torch.from_numpy(np.stack(arrays)[:, None, :, :])
        with torch.no_grad():
            batch_scores = torch.softmax(model(tensor), dim=1)[:, 1].numpy()
        for (path, label), score in zip(batch, batch_scores):
            labels.append(label)
            scores.append(float(score))
            rows.append({
                "patch_path": str(path.resolve()),
                "class_name": classes[label][0],
                "label": label,
                "ripple_score": float(score),
                f"predicted_at_{args.threshold:g}": int(score > args.threshold),
                "predicted_at_0.5": int(score > 0.5),
            })

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "patch_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_DIAGNOSTIC_RECOVERABLE_PATCH_VALIDATION",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "patch_root": str(args.patch_root.resolve()),
        "split": {
            "definition": "seed-42 class-stratified 20% patch-level validation reconstruction",
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "class_counts": class_counts,
            "validation_patches": len(validation),
        },
        "preprocessing": "PIL grayscale, resize 41x41, uint8 divided by 255; no stochastic rotation",
        "metrics": {
            f"threshold_{args.threshold:g}": metrics(labels, scores, args.threshold),
            "threshold_0.5": metrics(labels, scores, 0.5),
        },
        "limitations": [
            "This is a reconstructed patch-level validation split, not an independently identified test set.",
            "Patch source frames, nights, events, and adjacent-frame provenance are absent, so leakage cannot be excluded.",
            "The current deployment checkpoint's training membership is not recoverable; these patches may overlap its training data.",
            "The non-ripple patch composition may not represent difficult full-frame false positives.",
            "No stochastic validation rotation is applied, unlike the saved historical trainer.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    primary = result["metrics"][f"threshold_{args.threshold:g}"]
    ordinary = result["metrics"]["threshold_0.5"]
    (output / "README.md").write_text(
        "# Diagnostic patch-level evaluation\n\n"
        f"At threshold {args.threshold:g}, diagnostic accuracy is {100*primary['accuracy']:.1f}% "
        f"(TP={primary['true_positives']}, FP={primary['false_positives']}, "
        f"TN={primary['true_negatives']}, FN={primary['false_negatives']}). "
        f"At threshold 0.5 it is {100*ordinary['accuracy']:.1f}% "
        f"(TP={ordinary['true_positives']}, FP={ordinary['false_positives']}, "
        f"TN={ordinary['true_negatives']}, FN={ordinary['false_negatives']}).\n\n"
        "This is a reconstructed 194-patch validation diagnostic, not an independent test result. "
        "Patch provenance and deployment-checkpoint training membership are unavailable, so leakage "
        "cannot be excluded and this number should not be presented as held-out test accuracy.\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
