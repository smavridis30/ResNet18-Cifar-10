"""Train a ResNet-18 classifier on CIFAR-10 using PyTorch."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from loading_cifar10 import Cifar10Loader
from report_utils import (
    CLASS_NAMES,
    compute_classification_report,
    format_classification_report,
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_training_curves,
    save_text_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet-18 on CIFAR-10")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing cifar-10-python.tar.gz",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/resnet18"),
        help="Directory where reports/models will be saved",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of training data used for validation",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="Standardize dataset using Cifar10Loader stats",
    )
    parser.add_argument(
        "--num-workers", type=int, default=2, help="PyTorch DataLoader workers",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device",
    )
    return parser.parse_args()


@dataclass
class HistoryEntry:
    epoch: int
    train_loss: float
    val_loss: float
    train_acc: float
    val_acc: float
    epoch_time_sec: float


def build_model(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def numpy_to_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()
    return TensorDataset(X_tensor, y_tensor)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = F.cross_entropy(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * targets.size(0)
        running_correct += (outputs.argmax(dim=1) == targets).sum().item()
        running_total += targets.size(0)
    avg_loss = running_loss / max(1, running_total)
    avg_acc = running_correct / max(1, running_total)
    return avg_loss, avg_acc


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = F.cross_entropy(outputs, targets)
            running_loss += loss.item() * targets.size(0)
            running_correct += (outputs.argmax(dim=1) == targets).sum().item()
            running_total += targets.size(0)
    avg_loss = running_loss / max(1, running_total)
    avg_acc = running_correct / max(1, running_total)
    return avg_loss, avg_acc


def create_dataloaders(
    data_dir: Path,
    batch_size: int,
    val_split: float,
    num_workers: int,
    standardize: bool,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    loader = Cifar10Loader(
        data_dir,
        channels_last=False,
        normalize=True,
        standardize=standardize,
    )
    X_train, y_train, X_test, y_test = loader
    num_train = X_train.shape[0]
    val_size = int(num_train * val_split)
    indices = np.random.permutation(num_train)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    train_dataset = numpy_to_dataset(X_train[train_idx], y_train[train_idx])
    val_dataset = numpy_to_dataset(X_train[val_idx], y_train[val_idx])
    test_dataset = numpy_to_dataset(X_test, y_test)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
        standardize=args.standardize,
    )

    model = build_model()
    model.to(device)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history: list[HistoryEntry] = []

    total_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        epoch_time = time.perf_counter() - epoch_start
        history.append(
            HistoryEntry(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_acc=train_acc,
                val_acc=val_acc,
                epoch_time_sec=epoch_time,
            )
        )
        print(
            f"Epoch {epoch:03d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} epoch_time={epoch_time:.2f}s"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break
    total_time = time.perf_counter() - total_start
    print(f"Total training time: {total_time:.2f}s")

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), results_dir / "resnet18_best.pt")

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"Test loss={test_loss:.4f} test_acc={test_acc:.4f}")

    # Gather predictions for reporting
    y_true = []
    y_pred = []
    model.eval()
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            y_pred.append(preds)
            y_true.append(targets.numpy())
    y_true_np = np.concatenate(y_true)
    y_pred_np = np.concatenate(y_pred)

    report = compute_classification_report(y_true_np, y_pred_np)
    report_text = format_classification_report(report)
    save_text_report(report_text, results_dir / "classification_report.txt")
    plot_confusion_matrix(
        report.confusion, CLASS_NAMES, results_dir / "confusion_matrix.png"
    )
    plot_confusion_matrix(
        report.confusion,
        CLASS_NAMES,
        results_dir / "confusion_matrix_normalized.png",
        normalize=True,
    )
    plot_per_class_metrics(report, results_dir / "per_class_metrics.png")
    plot_training_curves(history, results_dir / "training_curves.png")

    history_path = results_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump([entry.__dict__ for entry in history], fh, indent=2)

    metrics_path = results_dir / "summary.json"
    summary = {
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "best_val_loss": best_val_loss,
        "total_time_sec": total_time,
        "epochs_ran": len(history),
    }
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("Classification report:\n" + report_text)


if __name__ == "__main__":
    main()