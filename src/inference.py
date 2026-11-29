"""CLI single-image inference pipeline for PyTorch plant disease models."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch

from src.config import CLASS_NAMES, FIGURES_DIR, MODEL_SPECS, get_model_spec
from src.data import build_transform
from src.models import load_model_from_checkpoint


def predict_image_file(
    image_path: str | Path,
    model_key: str,
    top_k: int = 3,
) -> list[dict]:
    """Run top-k inference on a single image file."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    spec = get_model_spec(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(model_key, device=device)

    with Image.open(path) as img:
        tensor = build_transform(spec, is_train=False)(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu()

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(CLASS_NAMES)))
    return [
        {
            "rank": rank + 1,
            "class": CLASS_NAMES[int(idx)],
            "confidence": float(prob) * 100.0,
        }
        for rank, (prob, idx) in enumerate(zip(top_probs, top_indices))
    ]


def print_results(results: list[dict], model_name: str) -> None:
    """Print ranked predictions to stdout using ASCII progress bars."""
    print("=" * 60)
    print(f"  PREDICTION ({model_name})")
    print("=" * 60)
    for item in results:
        filled = int(item["confidence"] / 2.5)
        bar = "#" * filled + "-" * (40 - filled)
        print(f"  #{item['rank']}  {item['class']}")
        print(f"       [{bar}] {item['confidence']:.2f}%\n")
    print("=" * 60)


def save_result_image(image_path: str | Path, results: list[dict], model_key: str) -> Path:
    """Save an annotated prediction figure to figures/."""
    path = Path(image_path)
    with Image.open(path) as img:
        rgb = img.convert("RGB")

    top = results[0]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb)
    ax.axis("off")
    ax.set_title(f"{top['class']}\n{top['confidence']:.2f}%", fontsize=11, fontweight="bold", pad=10)

    annotation = "\n".join(
        f"#{r['rank']} {r['class']} ({r['confidence']:.2f}%)" for r in results
    )
    fig.text(0.5, 0.01, annotation, ha="center", fontsize=8, color="dimgray")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / f"inference_{path.stem}_{model_key}.png"
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-image plant disease inference.")
    parser.add_argument("--image", type=str, required=True, help="Path to leaf image.")
    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet",
        choices=list(MODEL_SPECS.keys()),
        help="Model key to run.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to display.")
    parser.add_argument("--save", action="store_true", help="Save annotated output to figures/.")
    args = parser.parse_args()

    spec = get_model_spec(args.model)
    results = predict_image_file(args.image, model_key=args.model, top_k=args.top_k)
    print_results(results, spec.display_name)

    if args.save:
        out_path = save_result_image(args.image, results, args.model)
        print(f"Saved annotated prediction: {out_path}")


if __name__ == "__main__":
    main()
