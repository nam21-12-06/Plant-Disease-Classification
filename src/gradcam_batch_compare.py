"""Batch Grad-CAM comparison across all trained models on data/test_images/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    MODEL_SPECS,
    TEST_IMAGES_DIR,
    infer_test_image_label,
)
from src.data import IMAGE_EXTENSIONS
from src.gradcam import generate_gradcam, overlay_heatmap, prepare_image
from src.models import load_model_from_checkpoint


def load_available_models(device: torch.device) -> dict[str, tuple]:
    """Load every model checkpoint present in models/."""
    loaded = {}
    for key, spec in MODEL_SPECS.items():
        if spec.checkpoint_path.exists():
            model = load_model_from_checkpoint(key, device=device)
            loaded[key] = (spec, model)
        else:
            print(f"Skipping '{key}': checkpoint not found at {spec.checkpoint_path}")
    if not loaded:
        raise FileNotFoundError("No trained checkpoints found in models/.")
    return loaded


def process_image(image_path: Path, loaded_models: dict[str, tuple]) -> dict:
    """Compute Grad-CAM overlays and predictions for a single test image."""
    true_label = infer_test_image_label(image_path.name)
    with Image.open(image_path) as img:
        rgb_copy = img.convert("RGB")
        result: dict = {
            "filename": image_path.name,
            "true_label": true_label,
            "original": None,
            "models": {},
        }
        for key, (spec, model) in loaded_models.items():
            tensor, original_rgb = prepare_image(rgb_copy, spec)
            if result["original"] is None:
                result["original"] = original_rgb
            heatmap, pred_idx, conf = generate_gradcam(model, tensor)
            pred_label = CLASS_NAMES[pred_idx]
            result["models"][key] = {
                "display_name": spec.display_name,
                "overlay": overlay_heatmap(original_rgb, heatmap),
                "pred_label": pred_label,
                "correct": pred_label == true_label,
                "confidence": conf,
            }
    return result


def save_single_comparison(result: dict, output_dir: Path) -> None:
    """Save a multi-panel comparison figure for one test image."""
    model_items = list(result["models"].items())
    ncols = 1 + len(model_items)
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4.8))

    axes[0].imshow(result["original"])
    axes[0].set_title(f"Original\nTrue: {result['true_label']}", fontsize=8)
    axes[0].axis("off")

    for ax, (_key, info) in zip(axes[1:], model_items):
        status = "OK" if info["correct"] else "MISS"
        ax.imshow(info["overlay"])
        ax.set_title(
            f"{info['display_name']} [{status}]\n"
            f"{info['pred_label']} ({info['confidence'] * 100:.1f}%)",
            fontsize=8,
        )
        ax.axis("off")

    plt.tight_layout()
    out_path = output_dir / f"compare_{Path(result['filename']).stem}.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_full_grid(results: list[dict], output_dir: Path) -> None:
    """Save a combined grid covering all test images and loaded models."""
    model_keys = list(results[0]["models"].keys())
    nrows = len(results)
    ncols = 1 + len(model_keys)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, ncols)

    for row, res in enumerate(results):
        axes[row, 0].imshow(res["original"])
        axes[row, 0].set_ylabel(res["filename"], fontsize=7, rotation=0, ha="right", va="center")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        if row == 0:
            axes[row, 0].set_title("Original", fontsize=10)

        for col, key in enumerate(model_keys, start=1):
            info = res["models"][key]
            axes[row, col].imshow(info["overlay"])
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(info["display_name"], fontsize=10)

    plt.tight_layout()
    out_path = output_dir / "gradcam_full_grid.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved full grid: {out_path}")


def main() -> None:
    output_dir = FIGURES_DIR / "gradcam_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in TEST_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No test images found in {TEST_IMAGES_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models = load_available_models(device)

    results = []
    for image_path in tqdm(image_paths, desc="Grad-CAM batch", dynamic_ncols=True):
        res = process_image(image_path, loaded_models)
        results.append(res)
        save_single_comparison(res, output_dir)

    save_full_grid(results, output_dir)
    print(f"Done. Saved {len(results)} comparisons to {output_dir}")


if __name__ == "__main__":
    main()
