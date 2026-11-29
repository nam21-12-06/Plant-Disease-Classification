"""Unified PyTorch hook-based Grad-CAM implementation."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import IMG_SIZE, ModelSpec
from src.data import build_transform


def prepare_image(
    image: Image.Image,
    spec: ModelSpec,
) -> tuple[torch.Tensor, np.ndarray]:
    """Prepare both the normalized model input tensor and uint8 RGB array for overlay."""
    from PIL import ImageOps

    transposed = ImageOps.exif_transpose(image)
    rgb = transposed.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    original_rgb = np.array(rgb, dtype=np.uint8)
    tensor = build_transform(spec, is_train=False)(rgb).unsqueeze(0)
    return tensor, original_rgb


class GradCAM:
    """Compute Gradient-weighted Class Activation Maps using forward/backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.gradcam_target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module: nn.Module, _inputs, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _backward_hook(self, _module: nn.Module, _grad_input, grad_output: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_output[0].detach()

    def remove(self) -> None:
        """Detach registered hooks to avoid retaining references."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.remove()

    def generate_with_probs(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, float, np.ndarray]:
        """Return (normalized_heatmap, predicted_idx, predicted_confidence, probabilities)."""
        self.model.eval()
        device = next(self.model.parameters()).device
        x = input_tensor.to(device)

        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            probs_t = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs_t).item())
            confidence = float(probs_t[pred_idx].item())

            class_idx = pred_idx if target_class_idx is None else int(target_class_idx)
            score = logits[0, class_idx]
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1).squeeze(0)
        cam = F.relu(cam)

        max_val = float(cam.max().item())
        if max_val > 0.0:
            cam = cam / (max_val + 1e-8)

        return cam.cpu().numpy(), pred_idx, confidence, probs_t.detach().cpu().numpy()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Return (normalized_heatmap, predicted_idx, predicted_confidence)."""
        heatmap, pred_idx, confidence, _ = self.generate_with_probs(
            input_tensor, target_class_idx=target_class_idx
        )
        return heatmap, pred_idx, confidence


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Convenience wrapper that registers hooks, computes Grad-CAM, and cleans up."""
    with GradCAM(model) as cam_engine:
        return cam_engine.generate(input_tensor, target_class_idx=target_class_idx)


def generate_gradcam_with_probs(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[np.ndarray, int, float, np.ndarray]:
    """Compute Grad-CAM and class probabilities in a single forward/backward pass."""
    with GradCAM(model) as cam_engine:
        return cam_engine.generate_with_probs(input_tensor, target_class_idx=target_class_idx)


def overlay_heatmap(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over a uint8 RGB image."""
    heatmap_resized = cv2.resize(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(original_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
