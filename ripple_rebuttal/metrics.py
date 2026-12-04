"""Patch metrics, score calibration, and validation-only selection controls."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from .utils import RebuttalError


def binary_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> dict[str, Any]:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have equal non-zero length")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("binary labels must be 0 or 1")
    predictions = [int(float(score) >= threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    accuracy = (tp + tn) / len(labels)
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return {"sample_count": len(labels), "accuracy": accuracy, "balanced_accuracy": balanced, "precision": precision,
            "recall": recall, "specificity": specificity, "f1": f1, "true_positive": tp, "false_positive": fp,
            "true_negative": tn, "false_negative": fn, "confusion_matrix": [[tn, fp], [fn, tp]],
            "pr_auc": precision_recall_auc(labels, scores), "roc_auc": roc_auc(labels, scores)}


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    positives = [float(score) for label, score in zip(labels, scores) if label == 1]
    negatives = [float(score) for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return None
    wins = sum((positive > negative) + 0.5 * (positive == negative) for positive in positives for negative in negatives)
    return wins / (len(positives) * len(negatives))


def precision_recall_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Average precision, the step-wise area under the precision-recall curve."""
    positives = sum(label == 1 for label in labels)
    if not positives:
        return None
    ranked = sorted(zip((float(score) for score in scores), labels), key=lambda item: item[0], reverse=True)
    true_positive = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ranked, 1):
        if label == 1:
            true_positive += 1
            precision_sum += true_positive / rank
    return precision_sum / positives


def brier_score(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have equal non-zero length")
    return sum((float(score) - int(label)) ** 2 for label, score in zip(labels, scores)) / len(labels)


def reliability(labels: Sequence[int], scores: Sequence[float], bins: int = 10) -> tuple[list[dict[str, Any]], float]:
    if bins < 1 or len(labels) != len(scores) or not labels:
        raise ValueError("invalid reliability inputs")
    rows, ece = [], 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(int(y), float(s)) for y, s in zip(labels, scores) if low <= float(s) <= high and (index == bins - 1 or float(s) < high)]
        if members:
            mean_score = sum(score for _, score in members) / len(members)
            fraction_positive = sum(label for label, _ in members) / len(members)
            ece += len(members) / len(labels) * abs(mean_score - fraction_positive)
        else:
            mean_score = fraction_positive = None
        rows.append({"bin": index, "lower": low, "upper": high, "count": len(members), "mean_score": mean_score, "fraction_positive": fraction_positive})
    return rows, ece


class PlattCalibrator:
    """One-dimensional logistic calibrator fit only to validation data."""
    def __init__(self) -> None:
        self.a, self.b, self.fit_split = 1.0, 0.0, None

    def fit(self, scores: Sequence[float], labels: Sequence[int], *, split: str, iterations: int = 500, learning_rate: float = 0.05) -> "PlattCalibrator":
        if split != "validation":
            raise RebuttalError("calibration models may be fit only on validation data")
        if len(scores) != len(labels) or not scores:
            raise ValueError("invalid calibration data")
        self.a, self.b = 0.0, math.log((sum(labels) + 1) / (len(labels) - sum(labels) + 1))
        for _ in range(iterations):
            probabilities = [1 / (1 + math.exp(-max(-40, min(40, self.a * float(score) + self.b)))) for score in scores]
            grad_a = sum((p - y) * float(s) for p, y, s in zip(probabilities, labels, scores)) / len(scores)
            grad_b = sum(p - y for p, y in zip(probabilities, labels)) / len(scores)
            self.a -= learning_rate * grad_a; self.b -= learning_rate * grad_b
        self.fit_split = split
        return self

    def transform(self, scores: Sequence[float]) -> list[float]:
        if self.fit_split is None:
            raise RebuttalError("calibrator is not fitted")
        return [1 / (1 + math.exp(-max(-40, min(40, self.a * float(score) + self.b)))) for score in scores]


class IsotonicCalibrator:
    """Pool-adjacent-violators isotonic regression."""
    def __init__(self) -> None:
        self.points: list[tuple[float, float]] = []
        self.fit_split: str | None = None

    def fit(self, scores: Sequence[float], labels: Sequence[int], *, split: str) -> "IsotonicCalibrator":
        if split != "validation":
            raise RebuttalError("calibration models may be fit only on validation data")
        pairs = sorted((float(score), int(label)) for score, label in zip(scores, labels))
        if len(pairs) != len(labels) or not pairs:
            raise ValueError("invalid calibration data")
        blocks = [{"sum": float(label), "count": 1, "low": score, "high": score} for score, label in pairs]
        index = 0
        while index < len(blocks) - 1:
            if blocks[index]["sum"] / blocks[index]["count"] > blocks[index + 1]["sum"] / blocks[index + 1]["count"]:
                blocks[index] = {"sum": blocks[index]["sum"] + blocks[index + 1]["sum"], "count": blocks[index]["count"] + blocks[index + 1]["count"], "low": blocks[index]["low"], "high": blocks[index + 1]["high"]}
                blocks.pop(index + 1); index = max(0, index - 1)
            else:
                index += 1
        self.points = [(float(block["high"]), block["sum"] / block["count"]) for block in blocks]
        self.fit_split = split
        return self

    def transform(self, scores: Sequence[float]) -> list[float]:
        if not self.points:
            raise RebuttalError("calibrator is not fitted")
        return [next((value for high, value in self.points if float(score) <= high), self.points[-1][1]) for score in scores]


def select_operating_point(rows: Iterable[Mapping[str, Any]], *, source_split: str, minimum_recovery: float = 0.90) -> dict[str, Any]:
    if source_split != "validation":
        raise RebuttalError("threshold and post-processing selection may use validation data only")
    candidates = [dict(row) for row in rows]
    eligible = [row for row in candidates if float(row["manual_catalog_recovery"]) >= minimum_recovery]
    if not eligible:
        raise RebuttalError(f"no validation operating point reaches recovery constraint {minimum_recovery}")
    return min(eligible, key=lambda row: (float(row["automated_only_per_100_hours"]), -float(row["manual_catalog_recovery"]), float(row["threshold"])))
