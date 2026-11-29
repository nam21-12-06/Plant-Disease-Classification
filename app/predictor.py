"""Model loading, atomic checkpoint downloads, cached metrics, and single-pass Grad-CAM."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import MODEL_SPECS, get_model_spec  # noqa: E402
from src.data import build_transform  # noqa: E402
from src.gradcam import (  # noqa: E402
    generate_gradcam_with_probs,
    overlay_heatmap,
    prepare_image,
)
from src.models import load_model_from_checkpoint  # noqa: E402


def _ensure_checkpoint_available(model_key: str) -> Path:
    """Ensure local checkpoint exists, downloading atomically if a URL is configured."""
    spec = get_model_spec(model_key)
    ckpt_path = spec.checkpoint_path
    if ckpt_path.exists():
        return ckpt_path

    if not spec.download_url:
        raise FileNotFoundError(
            f"Checkpoint for '{spec.display_name}' not found at {ckpt_path}. "
            f"Run 'python -m src.train --model {spec.key}' locally to generate it."
        )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    try:
        with st.spinner(f"Downloading model weights ({ckpt_path.name})..."):
            with urllib.request.urlopen(spec.download_url, timeout=120) as resp, open(tmp_path, "wb") as out:
                shutil.copyfileobj(resp, out)
        os.replace(tmp_path, ckpt_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return ckpt_path


@st.cache_resource(show_spinner=False)
def load_selected_model(model_key: str) -> torch.nn.Module:
    """Load and cache the requested PyTorch model on the active device."""
    ckpt_path = _ensure_checkpoint_available(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_model_from_checkpoint(model_key, checkpoint_path=ckpt_path, device=device)


def predict_image(
    model: torch.nn.Module,
    model_key: str,
    image: Image.Image,
) -> tuple[int, float, np.ndarray]:
    """Run inference on a PIL image and return (pred_idx, confidence, probabilities)."""
    spec = get_model_spec(model_key)
    device = next(model.parameters()).device
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    tensor = build_transform(spec, is_train=False)(rgb).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    return pred_idx, confidence, probs


@st.cache_data(max_entries=48, show_spinner=False)
def analyze_image_bytes(
    image_bytes: bytes,
    model_key: str,
    with_gradcam: bool,
) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray | None]:
    """Run cached prediction and optional single-pass Grad-CAM for raw image bytes.

    Returns (pred_idx, confidence, probs, aligned_rgb_256, gradcam_overlay_or_None).
    """
    spec = get_model_spec(model_key)
    model = load_selected_model(model_key)

    with Image.open(io.BytesIO(image_bytes)) as img:
        tensor, original_rgb = prepare_image(img, spec)

    if with_gradcam:
        heatmap, pred_idx, confidence, probs = generate_gradcam_with_probs(model, tensor)
        overlay = overlay_heatmap(original_rgb, heatmap)
        return pred_idx, confidence, probs, original_rgb, overlay

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    return pred_idx, confidence, probs, original_rgb, None


@st.cache_data(show_spinner=False)
def load_metrics_summary() -> dict[str, dict]:
    """Load available model evaluation JSON files keyed by model_key."""
    summary: dict[str, dict] = {}
    for key, spec in MODEL_SPECS.items():
        if spec.metrics_path.exists():
            with open(spec.metrics_path, encoding="utf-8") as f:
                summary[key] = json.load(f)
    return summary
