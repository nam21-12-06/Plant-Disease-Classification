"""PyTorch model definitions, parameter helpers, and checkpoint utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_V2_S_Weights,
    MobileNet_V2_Weights,
)

from src.config import NUM_CLASSES, get_model_spec


def _build_classifier_head(
    in_features: int,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.3,
) -> nn.Sequential:
    """Create a uniform classification head shared across all architectures."""
    return nn.Sequential(
        nn.Linear(in_features, 256, bias=False),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(256, num_classes),
    )


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Standard Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class BaselineCNN(nn.Module):
    """Compact 4-block convolutional network trained from scratch."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = _build_classifier_head(256, num_classes=num_classes, dropout=dropout)

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Return the final post-ReLU layer before the last MaxPool2d."""
        return self.features[-1][2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class _PretrainedBackboneClassifier(nn.Module):
    """Base wrapper providing uniform fine-tuning controls and Grad-CAM hooks."""

    def __init__(
        self,
        backbone: nn.Module,
        in_features: int,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone.classifier = nn.Identity()
        self.classifier = _build_classifier_head(in_features, num_classes=num_classes, dropout=dropout)
        self._backbone_frozen = False

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional stage of the torchvision backbone."""
        return self.backbone.features[-1]

    def freeze_backbone(self) -> None:
        """Freeze all feature extractor parameters for phase-1 head training."""
        self._backbone_frozen = True
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        self.backbone.features.eval()

    def unfreeze_top_blocks(self, n_blocks: int) -> None:
        """Unfreeze the last n_blocks modules of backbone.features for fine-tuning."""
        self.freeze_backbone()
        self._backbone_frozen = False
        blocks = list(self.backbone.features.children())
        if n_blocks <= 0:
            return
        for block in blocks[-n_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    def train(self, mode: bool = True) -> _PretrainedBackboneClassifier:
        """Keep frozen backbone in eval mode so BatchNorm running stats do not drift."""
        super().train(mode)
        if mode and self._backbone_frozen:
            self.backbone.features.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


class MobileNetV2Classifier(_PretrainedBackboneClassifier):
    """ImageNet-pretrained MobileNetV2 with custom classification head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        super().__init__(
            backbone=backbone,
            in_features=backbone.last_channel,
            num_classes=num_classes,
            dropout=dropout,
        )


class EfficientNetV2Classifier(_PretrainedBackboneClassifier):
    """ImageNet-pretrained EfficientNetV2-S with custom classification head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_v2_s(weights=weights)
        in_features = backbone.classifier[1].in_features
        super().__init__(
            backbone=backbone,
            in_features=in_features,
            num_classes=num_classes,
            dropout=dropout,
        )


_MODEL_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "baseline": lambda num_classes, pretrained: BaselineCNN(num_classes=num_classes),
    "mobilenet": lambda num_classes, pretrained: MobileNetV2Classifier(
        num_classes=num_classes, pretrained=pretrained
    ),
    "efficientnet": lambda num_classes, pretrained: EfficientNetV2Classifier(
        num_classes=num_classes, pretrained=pretrained
    ),
}


def build_model(
    model_key: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate a model by registry key."""
    get_model_spec(model_key)
    return _MODEL_BUILDERS[model_key](num_classes=num_classes, pretrained=pretrained)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _atomic_torch_save(payload: object, out_path: Path) -> None:
    """Write a PyTorch file atomically via a temp file so interruptions never corrupt it."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_checkpoint(model: nn.Module, path: str | Path) -> None:
    """Persist model weights safely as a state_dict (best-model file)."""
    _atomic_torch_save(model.state_dict(), Path(path))


# ---------------------------------------------------------------------------
# Resume checkpoint helpers
# A resume checkpoint is a richer snapshot stored alongside the best-model
# file so that an interrupted training run can continue from the exact epoch
# and optimizer state where it stopped.
# File convention: models/<checkpoint_name>.resume.pt
# ---------------------------------------------------------------------------

def resume_checkpoint_path(checkpoint_path: str | Path) -> Path:
    """Return the path of the resume snapshot file for a given model checkpoint."""
    p = Path(checkpoint_path)
    return p.parent / (p.name + ".resume.pt")


def save_resume_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    history: dict[str, list[float]],
    best_val_loss: float,
    phase_idx: int,
    epoch_in_phase: int,
    checkpoint_path: str | Path,
    early_stop_state: dict[str, float | int | bool] | None = None,
    phase_completed: bool = False,
    phase_lengths: list[int] | None = None,
) -> None:
    """Save a full training state so training can be resumed after interruption.

    Stored keys
    -----------
    model_state       : model weights at the end of the last completed epoch
    optimizer_state   : optimizer momentum / adaptive LR buffers
    scheduler_state   : LR scheduler internal step counter
    scaler_state      : AMP GradScaler scale factor
    history           : loss / accuracy lists for all completed epochs
    best_val_loss     : lowest validation loss seen so far
    phase_idx         : index of the phase that was running when interrupted
    epoch_in_phase    : number of epochs completed inside that phase
    early_stop_state  : serialized EarlyStopping counter and best score
    phase_completed   : whether the phase finished normally or via early stopping
    phase_lengths     : epochs completed in each finished phase
    """
    out_path = resume_checkpoint_path(checkpoint_path)
    _atomic_torch_save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
            "phase_idx": phase_idx,
            "epoch_in_phase": epoch_in_phase,
            "early_stop_state": early_stop_state or {},
            "phase_completed": bool(phase_completed),
            "phase_lengths": list(phase_lengths) if phase_lengths is not None else [],
        },
        out_path,
    )


def load_resume_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
) -> dict:
    """Load a resume snapshot into the given objects in-place.

    Returns the metadata dict with keys: history, best_val_loss,
    phase_idx, epoch_in_phase, early_stop_state, phase_completed,
    and phase_lengths.
    Raises FileNotFoundError if no resume file exists.
    """
    path = resume_checkpoint_path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"No resume checkpoint found at: {path}")

    data = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(data["model_state"])
    optimizer.load_state_dict(data["optimizer_state"])
    scheduler.load_state_dict(data["scheduler_state"])
    scaler.load_state_dict(data["scaler_state"])
    return {
        "history": data["history"],
        "best_val_loss": data["best_val_loss"],
        "phase_idx": data["phase_idx"],
        "epoch_in_phase": data["epoch_in_phase"],
        "early_stop_state": data.get("early_stop_state", {}),
        "phase_completed": bool(data.get("phase_completed", False)),
        "phase_lengths": list(data.get("phase_lengths", [])),
    }


def load_model_from_checkpoint(
    model_key: str,
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Instantiate model architecture and load weights_only state_dict."""
    spec = get_model_spec(model_key)
    path = Path(checkpoint_path) if checkpoint_path is not None else spec.checkpoint_path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = build_model(model_key, pretrained=False)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
