"""Local GPU training pipeline for BaselineCNN, MobileNetV2, and EfficientNetV2-S.

Resume support
--------------
Every epoch a resume snapshot (.resume.pt) is written atomically beside the
best-model file (.pt). If that snapshot exists when you start training, you
are asked whether to resume. Pass --resume / --no-resume to skip the prompt.

Resume file convention
  models/baseline_cnn.pt            <- best model weights (inference / Grad-CAM)
  models/baseline_cnn.pt.resume.pt  <- full training & EarlyStopping state

The resume file is deleted automatically when training finishes normally so
the directory stays clean.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    MODEL_SPECS,
    ModelSpec,
    get_model_spec,
)
from src.data import create_dataloaders, make_norm_tensors, prepare_batch_on_device
from src.evaluate import evaluate_model
from src.models import (
    build_model,
    count_parameters,
    load_model_from_checkpoint,
    load_resume_checkpoint,
    resume_checkpoint_path,
    save_checkpoint,
    save_resume_checkpoint,
)


@dataclass
class PhaseConfig:
    """Hyperparameters for a single training phase."""

    name: str
    epochs: int
    lr: float
    patience: int
    unfreeze_blocks: int | None = None


class EarlyStopping:
    """Stop training when validation loss fails to improve for `patience` epochs.

    Parameters
    ----------
    patience : int
        Number of epochs without a meaningful improvement before stopping.
        Set to 0 to disable early stopping.
    min_delta : float
        Minimum decrease in validation loss required to reset the counter.
    best_score : float
        Initial best validation loss (used when continuing across phases or resuming).
    counter : int
        Initial number of consecutive non-improving epochs.
    stopped : bool
        Whether stopping has already been triggered.
    enabled : bool
        Master toggle; when False, `step()` never triggers stopping.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        best_score: float = float("inf"),
        counter: int = 0,
        stopped: bool = False,
        enabled: bool = True,
    ) -> None:
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score = float(best_score)
        self.counter = int(counter)
        self.stopped = bool(stopped)
        self.enabled = bool(enabled and self.patience > 0)

    def step(self, val_loss: float) -> bool:
        """Record the epoch's validation loss and return True if training should stop."""
        is_finite = math.isfinite(val_loss)
        if not self.enabled:
            if is_finite and val_loss < self.best_score:
                self.best_score = float(val_loss)
            return False

        threshold = (
            float("inf")
            if math.isinf(self.best_score) and self.best_score > 0
            else self.best_score - self.min_delta
        )
        if is_finite and val_loss < threshold:
            self.best_score = float(val_loss)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True
        return self.stopped

    def status_label(self, improved_checkpoint: bool) -> str:
        """Return a concise log suffix showing checkpoint and EarlyStopping status."""
        ckpt_tag = " [saved]" if improved_checkpoint else ""
        if not self.enabled or self.counter == 0:
            return ckpt_tag
        return f"{ckpt_tag} [early_stop {self.counter}/{self.patience}]"

    def state_dict(self) -> dict[str, float | int | bool]:
        """Serialize EarlyStopping state for resume snapshots."""
        return {
            "best_score": self.best_score,
            "counter": self.counter,
            "stopped": self.stopped,
        }

    def load_state_dict(self, state: dict[str, float | int | bool]) -> None:
        """Restore EarlyStopping state from a resume snapshot."""
        if not state:
            return
        self.best_score = float(state.get("best_score", self.best_score))
        self.counter = int(state.get("counter", 0))
        self.stopped = bool(self.enabled and state.get("stopped", False) and self.counter >= self.patience)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    desc: str = "",
) -> tuple[float, float]:
    """Run one training or validation epoch with GPU augmentation and AMP."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        iterator = (
            tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
            if desc
            else loader
        )
        num_batches = len(loader)
        for step, (raw_images, labels) in enumerate(iterator, start=1):
            images = prepare_batch_on_device(
                raw_images, mean_t, std_t, device, is_train=is_train
            )
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = torch.argmax(logits, dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

            if desc and (step % 10 == 0 or step == num_batches):
                iterator.set_postfix(
                    loss=f"{total_loss / total_samples:.4f}",
                    acc=f"{(total_correct / total_samples) * 100:.2f}%",
                    refresh=False,
                )

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = total_correct / max(total_samples, 1)
    return avg_loss, accuracy


def _train_phase(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    spec: ModelSpec,
    phase: PhaseConfig,
    checkpoint_path: str | Path,
    device: torch.device,
    history: dict[str, list[float]],
    best_val_loss: float,
    phase_idx: int,
    start_epoch: int = 1,
    min_delta: float = 1e-4,
    early_stopping_enabled: bool = True,
    completed_phase_lengths: list[int] | None = None,
) -> tuple[float, int, int]:
    """Execute one training phase with ReduceLROnPlateau, EarlyStopping, checkpointing,
    and per-epoch resume snapshots.

    Returns (best_val_loss, best_epoch_idx, epochs_completed_in_phase).
    """
    ckpt_path = Path(checkpoint_path)
    prior_lengths = list(completed_phase_lengths) if completed_phase_lengths is not None else []

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=phase.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=2
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    mean_t, std_t = make_norm_tensors(spec, device)

    early_stopping = EarlyStopping(
        patience=phase.patience,
        min_delta=min_delta,
        best_score=best_val_loss,
        enabled=early_stopping_enabled,
    )

    if start_epoch > 1:
        try:
            meta = load_resume_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )
            early_stopping.load_state_dict(meta.get("early_stop_state", {}))
            print(
                f"Resumed optimizer/scheduler/scaler/EarlyStopping state "
                f"(counter={early_stopping.counter}/{early_stopping.patience}) "
                f"from epoch {start_epoch - 1} of phase '{phase.name}'."
            )
        except FileNotFoundError:
            print(
                f"Warning: no resume snapshot found; starting phase '{phase.name}' "
                f"from epoch {start_epoch} with fresh optimizer state."
            )

    best_epoch_idx = int(np.argmin(history["val_loss"])) if history["val_loss"] else 0
    epochs_completed = max(0, start_epoch - 1)

    for epoch in range(start_epoch, phase.epochs + 1):
        global_epoch = len(history["loss"]) + 1
        train_loss, train_acc = _run_epoch(
            model,
            train_loader,
            criterion,
            mean_t,
            std_t,
            device,
            optimizer=optimizer,
            scaler=scaler,
            desc=f"{phase.name} {epoch}/{phase.epochs} [train]",
        )
        val_loss, val_acc = _run_epoch(
            model,
            val_loader,
            criterion,
            mean_t,
            std_t,
            device,
            desc=f"{phase.name} {epoch}/{phase.epochs} [val]",
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        improved = math.isfinite(val_loss) and val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch_idx = global_epoch - 1
            save_checkpoint(model, ckpt_path)

        should_stop = early_stopping.step(val_loss)
        epochs_completed = epoch
        phase_finished = should_stop or (epoch >= phase.epochs)
        saved_lengths = [*prior_lengths, epochs_completed] if phase_finished else prior_lengths

        marker = early_stopping.status_label(improved_checkpoint=improved)
        print(
            f"Epoch {global_epoch:02d} ({phase.name}) | lr={current_lr:.1e} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%{marker}"
        )

        save_resume_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            history=history,
            best_val_loss=best_val_loss,
            phase_idx=phase_idx,
            epoch_in_phase=epoch,
            checkpoint_path=ckpt_path,
            early_stop_state=early_stopping.state_dict(),
            phase_completed=phase_finished,
            phase_lengths=saved_lengths,
        )

        if should_stop:
            print(
                f"EarlyStopping triggered in {phase.name} after {epoch} epoch(s) "
                f"(no val_loss drop >= {early_stopping.min_delta:g} for "
                f"{early_stopping.patience} epochs; best_val_loss={best_val_loss:.4f})."
            )
            if ckpt_path.exists():
                best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
                model.load_state_dict(best_state)
                print(f"Restored best model weights from {ckpt_path.name}.")
            break

    return best_val_loss, best_epoch_idx, epochs_completed


def _save_learning_curves(
    history: dict[str, list[float]],
    display_name: str,
    figures_dir,
    phase1_epochs: int | None = None,
) -> None:
    """Plot and save accuracy and loss training curves."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["accuracy"]) + 1))

    for metric, title, ylabel, filename in [
        ("accuracy", f"{display_name} - Accuracy", "Accuracy", "accuracy.png"),
        ("loss", f"{display_name} - Loss", "Loss", "loss.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(epochs, history[metric], label=f"Train {ylabel}")
        ax.plot(epochs, history[f"val_{metric}"], label=f"Val {ylabel}")
        if phase1_epochs is not None and phase1_epochs < len(epochs):
            ax.axvline(x=phase1_epochs, color="gray", linestyle="--", label="Fine-tune start")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(figures_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)


def _get_phase_schedule(
    model_key: str,
    baseline_epochs: int,
    phase1_epochs: int,
    phase2_epochs: int,
    patience: int | None = None,
) -> list[PhaseConfig]:
    """Return the training phase schedule for a given model key."""
    if model_key == "baseline":
        eff_patience = 5 if patience is None else patience
        return [PhaseConfig(name="Train", epochs=baseline_epochs, lr=1e-3, patience=eff_patience)]

    unfreeze_map = {
        "mobilenet": 5,
        "efficientnet": 2,
    }
    p1_patience = 3 if patience is None else patience
    p2_patience = 5 if patience is None else patience
    return [
        PhaseConfig(name="Phase1-Head", epochs=phase1_epochs, lr=1e-3, patience=p1_patience, unfreeze_blocks=0),
        PhaseConfig(
            name="Phase2-FineTune",
            epochs=phase2_epochs,
            lr=1e-4,
            patience=p2_patience,
            unfreeze_blocks=unfreeze_map[model_key],
        ),
    ]


def _load_resume_meta(checkpoint_path) -> dict | None:
    """Read resume metadata without touching model or optimizer objects.

    Returns None if no resume file exists.
    """
    rpath = resume_checkpoint_path(checkpoint_path)
    if not rpath.exists():
        return None
    data = torch.load(rpath, map_location="cpu", weights_only=True)
    return {
        "history": data["history"],
        "best_val_loss": data["best_val_loss"],
        "phase_idx": data["phase_idx"],
        "epoch_in_phase": data["epoch_in_phase"],
        "early_stop_state": data.get("early_stop_state", {}),
        "phase_completed": bool(data.get("phase_completed", False)),
        "phase_lengths": list(data.get("phase_lengths", [])),
    }


def train_model(
    model_key: str,
    split_mode: Literal["official", "grouped"] = "grouped",
    batch_size: int | None = None,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = DEFAULT_SEED,
    baseline_epochs: int = 20,
    phase1_epochs: int = 6,
    phase2_epochs: int = 12,
    patience: int | None = None,
    min_delta: float = 1e-4,
    early_stopping: bool = True,
    resume: bool | None = None,
) -> dict:
    """Train a single model architecture on GPU/CPU and run full evaluation.

    Parameters
    ----------
    patience : int or None
        EarlyStopping patience override. None uses per-phase defaults
        (5 for baseline / fine-tuning, 3 for phase-1 head adaptation).
    min_delta : float
        Minimum validation loss improvement to reset EarlyStopping.
    early_stopping : bool
        Enable EarlyStopping (disable with --no-early-stopping).
    resume : bool or None
        True  -> resume automatically when a snapshot exists (otherwise start fresh).
        False -> always start fresh (deletes any existing resume snapshot).
        None  -> ask interactively if a snapshot exists (default).
    """
    set_seed(seed)
    spec = get_model_spec(model_key)
    effective_batch_size = batch_size if batch_size is not None else spec.default_batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_label = f"{device} ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "cpu"

    print("\n" + "=" * 72)
    print(f"Training {spec.display_name} ({spec.key}) | device={device_label} | split={split_mode}")
    print("=" * 72)

    phases = _get_phase_schedule(
        model_key,
        baseline_epochs=baseline_epochs,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        patience=patience,
    )

    if early_stopping and all(p.patience > 0 for p in phases):
        es_summary = (
            f"enabled (patience={[p.patience for p in phases]}, min_delta={min_delta:g})"
        )
    else:
        es_summary = "disabled"
    print(f"EarlyStopping: {es_summary}")

    # ------------------------------------------------------------------
    # Resume detection
    # ------------------------------------------------------------------
    resume_meta = _load_resume_meta(spec.checkpoint_path)
    start_phase_idx = 0
    start_epoch_in_phase = 1
    history: dict[str, list[float]] = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")
    phase_lengths: list[int] = []

    if resume_meta is not None:
        completed_global = len(resume_meta["history"]["loss"])
        completed_phase = resume_meta["phase_idx"]
        completed_epoch = resume_meta["epoch_in_phase"]
        phase_name = phases[completed_phase].name if completed_phase < len(phases) else "?"

        print(
            f"\nResume snapshot found: {completed_global} epoch(s) completed "
            f"(phase '{phase_name}', epoch {completed_epoch} in that phase)."
        )

        do_resume: bool
        if resume is True:
            do_resume = True
        elif resume is False:
            do_resume = False
            print("--no-resume flag set: starting fresh and discarding snapshot.")
            resume_checkpoint_path(spec.checkpoint_path).unlink(missing_ok=True)
        else:
            answer = input("Resume from this snapshot? [Y/n]: ").strip().lower()
            do_resume = answer in ("", "y", "yes")

        if do_resume:
            history = resume_meta["history"]
            best_val_loss = resume_meta["best_val_loss"]
            phase_lengths = list(resume_meta.get("phase_lengths", []))

            current_phase = resume_meta["phase_idx"]
            epoch_done = resume_meta["epoch_in_phase"]
            current_phase_total = (
                phases[current_phase].epochs if current_phase < len(phases) else 0
            )
            phase_done = resume_meta.get("phase_completed", False) or (
                epoch_done >= current_phase_total
            )

            if phase_done:
                start_phase_idx = current_phase + 1
                start_epoch_in_phase = 1
                if len(phase_lengths) <= current_phase:
                    phase_lengths.append(epoch_done)
            else:
                start_phase_idx = current_phase
                start_epoch_in_phase = epoch_done + 1

            if start_phase_idx >= len(phases):
                print("All training phases already completed in snapshot; proceeding to evaluation.")
            else:
                print(
                    f"Resuming at phase index {start_phase_idx} "
                    f"('{phases[start_phase_idx].name}'), "
                    f"epoch {start_epoch_in_phase}."
                )
        else:
            print("Starting fresh.")
            resume_checkpoint_path(spec.checkpoint_path).unlink(missing_ok=True)
    else:
        print("No resume snapshot found. Starting fresh.")

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------
    train_loader, val_loader, split_stats = create_dataloaders(
        spec=spec,
        split_mode=split_mode,
        batch_size=effective_batch_size,
        num_workers=num_workers,
        seed=seed,
    )
    print(
        f"Dataset: train={split_stats['train_images']:,} imgs ({split_stats['train_groups']:,} groups) | "
        f"val={split_stats['val_images']:,} imgs ({split_stats['val_groups']:,} groups) | "
        f"batch_size={effective_batch_size} | num_workers={num_workers}"
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    if start_phase_idx > 0 or start_epoch_in_phase > 1:
        if spec.checkpoint_path.exists():
            model = load_model_from_checkpoint(model_key, spec.checkpoint_path, device=device)
            print(f"Loaded best weights from {spec.checkpoint_path}")
        else:
            model = build_model(model_key, pretrained=spec.is_pretrained).to(device)
            print("Best-model file not found; initialising fresh model weights.")
    else:
        model = build_model(model_key, pretrained=spec.is_pretrained).to(device)

    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    total_params, _ = count_parameters(model)
    print(f"Total parameters: {total_params:,}")

    # ------------------------------------------------------------------
    # Training loop over phases
    # ------------------------------------------------------------------
    best_epoch_idx = int(np.argmin(history["val_loss"])) if history["val_loss"] else 0

    for idx, phase in enumerate(phases):
        if idx < start_phase_idx:
            print(f"Skipping phase '{phase.name}' (already completed).")
            continue

        if phase.unfreeze_blocks is not None:
            if idx > 0:
                model = load_model_from_checkpoint(model_key, spec.checkpoint_path, device=device)
                if device.type == "cuda":
                    model = model.to(memory_format=torch.channels_last)
            if phase.unfreeze_blocks == 0:
                model.freeze_backbone()
            else:
                model.unfreeze_top_blocks(phase.unfreeze_blocks)
            _, trainable_params = count_parameters(model)
            print(f"\nStarting {phase.name}: trainable_params={trainable_params:,}")

        epoch_offset = start_epoch_in_phase if idx == start_phase_idx else 1

        best_val_loss, best_epoch_idx, epochs_completed = _train_phase(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            spec=spec,
            phase=phase,
            checkpoint_path=spec.checkpoint_path,
            device=device,
            history=history,
            best_val_loss=best_val_loss,
            phase_idx=idx,
            start_epoch=epoch_offset,
            min_delta=min_delta,
            early_stopping_enabled=early_stopping,
            completed_phase_lengths=phase_lengths,
        )
        phase_lengths.append(epochs_completed)
        start_epoch_in_phase = 1

    phase1_len: int | None = phase_lengths[0] if len(phases) > 1 and phase_lengths else None

    # Training finished cleanly: remove resume snapshot.
    rpath = resume_checkpoint_path(spec.checkpoint_path)
    if rpath.exists():
        rpath.unlink()
        print(f"Resume snapshot deleted (training complete): {rpath.name}")

    _save_learning_curves(
        history=history,
        display_name=spec.display_name,
        figures_dir=spec.figures_dir,
        phase1_epochs=phase1_len,
    )

    training_summary = {
        "best_epoch": best_epoch_idx + 1,
        "train_accuracy": history["accuracy"][best_epoch_idx],
        "train_loss": history["loss"][best_epoch_idx],
    }

    return evaluate_model(
        model_key=model_key,
        split_mode=split_mode,
        batch_size=effective_batch_size,
        num_workers=num_workers,
        seed=seed,
        training_summary=training_summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train plant disease classification models locally.")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[*MODEL_SPECS.keys(), "all"],
        help="Model to train or 'all'.",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        default="grouped",
        choices=["official", "grouped"],
        help="Use 'grouped' (leak-free) or 'official' (Kaggle train/valid).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override per-model default batch size (64 for baseline/mobilenet, 32 for efficientnet).",
    )
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--baseline-epochs", type=int, default=20)
    parser.add_argument("--phase1-epochs", type=int, default=6)
    parser.add_argument("--phase2-epochs", type=int, default=12)
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Override EarlyStopping patience per phase (default: 5 for baseline/phase2, 3 for phase1).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation loss decrease to count as an improvement for EarlyStopping.",
    )
    parser.add_argument(
        "--no-early-stopping",
        dest="early_stopping",
        action="store_false",
        default=True,
        help="Disable EarlyStopping and always run all configured epochs.",
    )

    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=None,
        help="Automatically resume from existing snapshot without prompting.",
    )
    resume_group.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Always start fresh, discarding any existing snapshot.",
    )

    args = parser.parse_args()

    keys = list(MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    for key in keys:
        train_model(
            model_key=key,
            split_mode=args.split_mode,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            baseline_epochs=args.baseline_epochs,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            patience=args.patience,
            min_delta=args.min_delta,
            early_stopping=args.early_stopping,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
