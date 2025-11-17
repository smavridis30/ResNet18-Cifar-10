"""Shared utilities for reporting CIFAR-10 classification results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

Array = np.ndarray

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass
class ClassificationReport:
    """Container for per-class precision/recall/F1 along with confusion matrix."""

    confusion: Array
    precision: Array
    recall: Array
    f1: Array
    support: Array
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float

    def to_dict(self) -> dict:
        return {
            "confusion_matrix": self.confusion.tolist(),
            "precision_per_class": self.precision.tolist(),
            "recall_per_class": self.recall.tolist(),
            "f1_per_class": self.f1.tolist(),
            "support_per_class": self.support.astype(int).tolist(),
            "accuracy": float(self.accuracy),
            "macro_precision": float(self.macro_precision),
            "macro_recall": float(self.macro_recall),
            "macro_f1": float(self.macro_f1),
            "weighted_precision": float(self.weighted_precision),
            "weighted_recall": float(self.weighted_recall),
            "weighted_f1": float(self.weighted_f1),
        }


def compute_classification_report(
    y_true: Array,
    y_pred: Array,
    num_classes: int = 10,
) -> ClassificationReport:
    """Compute confusion matrix plus precision/recall/F1 statistics."""

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    support = confusion.sum(axis=1)
    pred_counts = confusion.sum(axis=0)
    diag = np.diag(confusion).astype(np.float64)
    support_safe = np.maximum(support, 1)
    pred_safe = np.maximum(pred_counts, 1)
    precision = diag / pred_safe
    recall = diag / support_safe
    denom = np.maximum(precision + recall, 1e-12)
    f1 = 2.0 * precision * recall / denom
    accuracy = float(diag.sum() / np.maximum(support.sum(), 1))
    weights = support / np.maximum(support.sum(), 1)
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))
    weighted_precision = float(np.sum(precision * weights))
    weighted_recall = float(np.sum(recall * weights))
    weighted_f1 = float(np.sum(f1 * weights))
    return ClassificationReport(
        confusion=confusion,
        precision=precision,
        recall=recall,
        f1=f1,
        support=support,
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_precision=weighted_precision,
        weighted_recall=weighted_recall,
        weighted_f1=weighted_f1,
    )


def format_classification_report(
    report: ClassificationReport,
    class_names: Sequence[str] = CLASS_NAMES,
) -> str:
    """Create a sklearn-style textual classification report."""

    header = "              precision    recall  f1-score   support"
    lines = [header]
    for idx, name in enumerate(class_names):
        lines.append(
            f"{name:>12s}"
            f" {report.precision[idx]:9.4f}"
            f" {report.recall[idx]:9.4f}"
            f" {report.f1[idx]:9.4f}"
            f" {int(report.support[idx]):9d}"
        )
    total_support = int(report.support.sum())
    lines.append("")
    lines.append(
        f"accuracy{'':>24} {report.accuracy:9.4f}"
        f" {total_support:9d}"
    )
    lines.append(
        f"macro avg {report.macro_precision:9.4f}"
        f" {report.macro_recall:9.4f}"
        f" {report.macro_f1:9.4f}"
        f" {total_support:9d}"
    )
    lines.append(
        f"weighted avg {report.weighted_precision:9.4f}"
        f" {report.weighted_recall:9.4f}"
        f" {report.weighted_f1:9.4f}"
        f" {total_support:9d}"
    )
    return "\n".join(lines)


def save_text_report(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(text)


def plot_confusion_matrix(
    confusion: Array,
    class_names: Sequence[str],
    path: Path,
    normalize: bool = False,
) -> None:
    """Plot and save a confusion matrix heatmap."""

    matrix = confusion.astype(np.float64)
    if normalize:
        row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        matrix = matrix / row_sums
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    # Heatmap annotations should handle both integer and floating-point matrices.
    # When ``normalize`` is False we still use a float formatter so NumPy arrays
    # backed by ``float64`` (e.g., after averaging multiple confusion matrices)
    # don't trigger ``ValueError: Unknown format code 'd' for object of type
    # 'float'`` on Windows/Python.
    fmt = ".2f" if normalize else ".0f"
    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                format(value, fmt),
                ha="center",
                va="center",
                color="white" if value > thresh else "black",
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class_metrics(
    report: ClassificationReport,
    path: Path,
    class_names: Sequence[str] = CLASS_NAMES,
) -> None:
    """Plot per-class precision/recall/F1 as grouped bar chart."""

    x = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, report.precision, width, label="Precision")
    ax.bar(x, report.recall, width, label="Recall")
    ax.bar(x + width, report.f1, width, label="F1-score")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class metrics")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(
    history: Sequence[object],
    path: Path,
) -> None:
    """Plot training/validation loss and accuracy curves."""

    if not history:
        return

    def _get(entry: object, key: str) -> float:
        if isinstance(entry, dict):
            return float(entry[key])
        return float(getattr(entry, key))

    epochs = [_get(entry, "epoch") for entry in history]
    train_loss = [_get(entry, "train_loss") for entry in history]
    val_loss = [_get(entry, "val_loss") for entry in history]
    train_acc = [_get(entry, "train_acc") for entry in history]
    val_acc = [_get(entry, "val_acc") for entry in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label="Train")
    axes[0].plot(epochs, val_loss, label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="Train")
    axes[1].plot(epochs, val_acc, label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
