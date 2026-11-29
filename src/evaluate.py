"""Model evaluation on validation split and unseen test images."""

from __future__ import annotations

import argparse
import json
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    MODEL_SPECS,
    ModelSpec,
    REPORTS_DIR,
    get_model_spec,
)
from src.data import (
    FastUint8LeafDataset,
    create_dataloaders,
    load_test_samples,
    make_norm_tensors,
    prepare_batch_on_device,
)
from src.models import count_parameters, load_model_from_checkpoint


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    spec: ModelSpec,
    device: torch.device,
    desc: str = "",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference over a uint8 DataLoader and return (y_true, y_pred, avg_loss)."""
    model.eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    mean_t, std_t = make_norm_tensors(spec, device)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    use_amp = device.type == "cuda"
    iterator = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True) if desc else loader
    for raw_images, labels in iterator:
        images = prepare_batch_on_device(raw_images, mean_t, std_t, device, is_train=False)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits, dim=1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    return np.array(y_true), np.array(y_pred), avg_loss


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_path,
) -> None:
    """Plot and save a 38x38 confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
        cm,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        fmt="d",
        cmap="Blues",
        linewidths=0.3,
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=6)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model_key: str,
    split_mode: Literal["official", "grouped"] = "grouped",
    batch_size: int | None = None,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = DEFAULT_SEED,
    training_summary: dict | None = None,
) -> dict:
    """Evaluate a saved checkpoint on validation split and unseen test_images."""
    spec = get_model_spec(model_key)
    effective_batch_size = batch_size if batch_size is not None else spec.default_batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model_from_checkpoint(model_key, device=device)
    total_params, _ = count_parameters(model)

    _, val_loader, split_stats = create_dataloaders(
        spec=spec,
        split_mode=split_mode,
        batch_size=effective_batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    y_true, y_pred, val_loss = predict_loader(
        model, val_loader, spec, device, desc=f"Eval {spec.display_name} [val]"
    )
    val_accuracy = float((y_true == y_pred).mean())

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    test_samples = load_test_samples()
    test_ds = FastUint8LeafDataset(test_samples)
    test_loader = DataLoader(test_ds, batch_size=effective_batch_size, shuffle=False, num_workers=0)
    t_true, t_pred, test_loss = predict_loader(model, test_loader, spec, device)
    test_correct = int((t_true == t_pred).sum())
    test_total = int(len(t_true))
    test_accuracy = float(test_correct / max(test_total, 1))

    save_confusion_matrix(
        y_true,
        y_pred,
        title=f"{spec.display_name} - Confusion Matrix ({split_mode} split)",
        output_path=spec.figures_dir / "confusion_matrix.png",
    )

    metrics = {
        "model_key": spec.key,
        "model_name": spec.display_name,
        "params": int(total_params),
        "split_mode": split_mode,
        "train_images": split_stats["train_images"],
        "val_images": split_stats["val_images"],
        "best_epoch": int(training_summary["best_epoch"]) if training_summary else None,
        "train_accuracy": float(training_summary["train_accuracy"]) if training_summary else None,
        "train_loss": float(training_summary["train_loss"]) if training_summary else None,
        "val_accuracy": val_accuracy,
        "val_loss": float(val_loss),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "test_accuracy": test_accuracy,
        "test_loss": float(test_loss),
        "test_correct": test_correct,
        "test_total": test_total,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(spec.metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print(
        f"[{spec.display_name}] val_acc={val_accuracy*100:.2f}% | "
        f"val_loss={val_loss:.4f} | f1_macro={metrics['f1_macro']*100:.2f}% | "
        f"test_acc={test_accuracy*100:.2f}% ({test_correct}/{test_total})"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained PyTorch plant disease models.")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[*MODEL_SPECS.keys(), "all"],
        help="Model key to evaluate or 'all'.",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        default="grouped",
        choices=["official", "grouped"],
        help="Validation split mode.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    keys = list(MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    for key in keys:
        evaluate_model(
            model_key=key,
            split_mode=args.split_mode,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
