"""Generate crisp 300-DPI 2D/3D architecture, data pipeline, and Grad-CAM diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURES_DIR


DIAGRAMS_DIR = FIGURES_DIR / "diagrams"
SAVE_DPI = 300

BG_PARCHMENT = "#F5F1E8"
CARD_CREAM = "#FFFEFA"
INK_FOREST = "#2D3A2E"
SAGE = "#6B8E4E"
TERRACOTTA = "#8B5E3C"
SLATE_BLUE = "#4A6FA5"
WHEAT = "#C9A876"
ALERT_RED = "#A33D2C"


def _shade(hex_color: str, factor: float) -> tuple[float, float, float]:
    """Scale RGB brightness of a hex color (<1 darker, >1 lighter)."""
    rgb = np.array(mcolors.to_rgb(hex_color))
    if factor >= 1.0:
        out = rgb + (1.0 - rgb) * min(factor - 1.0, 0.85)
    else:
        out = rgb * max(factor, 0.0)
    return tuple(np.clip(out, 0.0, 1.0))


def _draw_3d_tensor(
    ax: plt.Axes,
    x_center: float,
    y_center: float,
    height: float,
    width: float,
    depth: float,
    color: str,
    top_label: str = "",
    bottom_label: str = "",
    highlight: bool = False,
) -> tuple[float, float]:
    """Draw a 3D isometric cuboid representing a (H x W x C) tensor."""
    iso_dx = depth * 0.68
    iso_dy = depth * 0.42

    x0 = x_center - width / 2.0 - iso_dx / 2.0
    y0 = y_center - height / 2.0 - iso_dy / 2.0

    front = [(x0, y0), (x0 + width, y0), (x0 + width, y0 + height), (x0, y0 + height)]
    top = [
        (x0, y0 + height),
        (x0 + width, y0 + height),
        (x0 + width + iso_dx, y0 + height + iso_dy),
        (x0 + iso_dx, y0 + height + iso_dy),
    ]
    side = [
        (x0 + width, y0),
        (x0 + width + iso_dx, y0 + iso_dy),
        (x0 + width + iso_dx, y0 + height + iso_dy),
        (x0 + width, y0 + height),
    ]

    edge_color = ALERT_RED if highlight else INK_FOREST
    lw = 2.0 if highlight else 1.15

    ax.add_patch(Polygon(front, closed=True, facecolor=color, edgecolor=edge_color, linewidth=lw, joinstyle="round", zorder=3))
    ax.add_patch(Polygon(top, closed=True, facecolor=_shade(color, 1.32), edgecolor=edge_color, linewidth=lw, joinstyle="round", zorder=3))
    ax.add_patch(Polygon(side, closed=True, facecolor=_shade(color, 0.76), edgecolor=edge_color, linewidth=lw, joinstyle="round", zorder=3))

    if top_label:
        ax.text(
            x0 + (width + iso_dx) / 2.0,
            y0 + height + iso_dy + 0.22,
            top_label,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=ALERT_RED if highlight else INK_FOREST,
            zorder=5,
        )
    if bottom_label:
        ax.text(
            x0 + (width + iso_dx) / 2.0,
            y0 - 0.22,
            bottom_label,
            ha="center",
            va="top",
            fontsize=8.8,
            fontfamily="monospace",
            color=INK_FOREST,
            zorder=5,
        )

    return x0 - 0.06, x0 + width + iso_dx + 0.06


def _straight_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    label_dx: float = 0.0,
    label_dy: float = 0.14,
    ha: str = "center",
    va: str = "bottom",
) -> None:
    """Draw a straight line arrow with optional label."""
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color=INK_FOREST,
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            (x1 + x2) / 2.0 + label_dx,
            (y1 + y2) / 2.0 + label_dy,
            label,
            ha=ha,
            va=va,
            fontsize=8.2,
            color="#3B473C",
            zorder=5,
        )


def _ortho_elbow_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
) -> None:
    """Draw a multi-segment strictly horizontal/vertical orthogonal polyline ending in an arrowhead."""
    xs = [p[0] for p in points[:-1]]
    ys = [p[1] for p in points[:-1]]
    if len(xs) >= 2:
        ax.plot(xs, ys, color=INK_FOREST, linewidth=1.4, solid_capstyle="round", zorder=4)
    _straight_arrow(ax, points[-2][0], points[-2][1], points[-1][0], points[-1][1])


def _new_canvas(
    figsize: tuple[float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize, dpi=SAVE_DPI)
    fig.patch.set_facecolor(BG_PARCHMENT)
    ax.set_facecolor(BG_PARCHMENT)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=INK_FOREST, pad=10, loc="left")
    return fig, ax


def _legend_badge(ax: plt.Axes, items: list[tuple[str, str]], x_start: float, y: float) -> None:
    x = x_start
    for color, text in items:
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.13),
                0.34,
                0.26,
                boxstyle="round,pad=0.02",
                facecolor=color,
                edgecolor=INK_FOREST,
                linewidth=1.0,
                zorder=5,
            )
        )
        ax.text(x + 0.44, y, text, va="center", ha="left", fontsize=8.8, color=INK_FOREST, zorder=5)
        x += 0.65 + len(text) * 0.145


def build_pipeline_diagram(out_path: Path) -> None:
    """Render the leak-free grouped split and GPU batch pipeline with straight orthogonal paths."""
    fig, ax = _new_canvas(
        figsize=(10.8, 4.1),
        xlim=(0.0, 12.6),
        ylim=(0.15, 4.35),
        title="Leak-Free Grouped Split and GPU Training Dataflow",
    )

    boxes = [
        (0.25, 1.95, 2.15, 1.45, WHEAT, "Source Dataset", "87,867 RGB images\n38 disease classes\n256x256 resolution"),
        (2.85, 1.95, 2.35, 1.45, CARD_CREAM, "Source ID Grouping", "Strip aug suffixes\n(_270deg, _flipLR, ...)\n45,840 unique leaves"),
        (5.85, 2.85, 2.55, 1.15, SAGE, "Grouped Train (80%)", "36,675 leaf groups\n70,270 images\n0 source overlap"),
        (5.85, 1.10, 2.55, 1.15, SLATE_BLUE, "Grouped Val (20%)", "9,165 leaf groups\n17,597 images\n0 source overlap"),
        (9.05, 2.85, 3.25, 1.15, CARD_CREAM, "GPU Pipeline (CUDA AMP)", "uint8 libjpeg -> H2D\nGPU flip + rot (+/-7 deg)\nFP16 autocast + AdamW"),
        (9.05, 1.10, 3.25, 1.15, TERRACOTTA, "Held-Out Test Set", "33 unseen leaf photos\nDeterministic 256x256 eval\n+ Grad-CAM verification"),
    ]

    for x, y, w, h, color, heading, body in boxes:
        text_color = CARD_CREAM if color in (SAGE, SLATE_BLUE, TERRACOTTA) else INK_FOREST
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.05,rounding_size=0.1",
                facecolor=color,
                edgecolor=INK_FOREST,
                linewidth=1.3,
                zorder=3,
            )
        )
        ax.text(x + w / 2, y + h - 0.16, heading, ha="center", va="top", fontsize=9.8, fontweight="bold", color=text_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.37, body, ha="center", va="center", fontsize=8.4, color=text_color, linespacing=1.35, zorder=4)

    # Straight horizontal arrow: Source -> Grouping
    _straight_arrow(ax, 2.45, 2.68, 2.80, 2.68)

    # Orthogonal trunk split: Grouping -> Grouped Train & Grouped Val
    ax.plot([5.25, 5.52], [2.68, 2.68], color=INK_FOREST, linewidth=1.4, zorder=4)
    ax.plot([5.52, 5.52], [1.68, 3.42], color=INK_FOREST, linewidth=1.4, zorder=4)
    _straight_arrow(ax, 5.52, 3.42, 5.80, 3.42)
    _straight_arrow(ax, 5.52, 1.68, 5.80, 1.68)

    # Orthogonal collector: Train & Val -> GPU Pipeline
    ax.plot([8.45, 8.72], [3.42, 3.42], color=INK_FOREST, linewidth=1.4, zorder=4)
    ax.plot([8.45, 8.72], [1.68, 1.68], color=INK_FOREST, linewidth=1.4, zorder=4)
    ax.plot([8.72, 8.72], [1.68, 3.42], color=INK_FOREST, linewidth=1.4, zorder=4)
    _straight_arrow(ax, 8.72, 3.42, 9.00, 3.42)

    # Straight vertical arrow: GPU Pipeline -> Held-Out Test Set
    _straight_arrow(
        ax,
        10.68,
        2.80,
        10.68,
        2.30,
        label="Best Checkpoint",
        label_dx=0.12,
        label_dy=0.0,
        ha="left",
        va="center",
    )

    ax.text(
        6.3,
        0.45,
        "Key invariant: All augmented variants derived from a single physical leaf remain strictly confined to either train or val.",
        ha="center",
        va="center",
        fontsize=9.0,
        style="italic",
        color=INK_FOREST,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor=BG_PARCHMENT)
    plt.close(fig)


def build_baseline_3d(out_path: Path) -> None:
    """Render 3D volumetric architecture diagram for BaselineCNN."""
    fig, ax = _new_canvas(
        figsize=(10.8, 4.1),
        xlim=(0.2, 14.3),
        ylim=(0.35, 4.95),
        title="Baseline CNN -- 3D Volumetric Feature Hierarchy (464,710 Parameters)",
    )

    stages = [
        (1.1, 2.65, 2.05, 0.55, 0.22, WHEAT, "Input", "256x256x3", False),
        (3.25, 2.65, 1.70, 0.52, 0.42, SAGE, "Block 1", "128x128x32", False),
        (5.35, 2.65, 1.38, 0.48, 0.62, SAGE, "Block 2", "64x64x64", False),
        (7.45, 2.65, 1.05, 0.45, 0.85, SAGE, "Block 3", "32x32x128", False),
        (9.65, 2.65, 0.78, 0.42, 1.12, SAGE, "Block 4\n(Grad-CAM)", "16x16x256", True),
        (11.75, 2.65, 0.50, 0.30, 0.88, TERRACOTTA, "GAP + FC\n(BN+Drop 0.3)", "256 -> 256", False),
        (13.45, 2.65, 0.85, 0.28, 0.35, INK_FOREST, "Logits", "38 classes", False),
    ]

    bounds = [_draw_3d_tensor(ax, *s) for s in stages]
    ops = ["Conv3x3\nPool", "Conv3x3\nPool", "Conv3x3\nPool", "Conv3x3\nPool", "GAP", "Linear\nSoftmax"]
    for i, op in enumerate(ops):
        _straight_arrow(ax, bounds[i][1] + 0.04, 2.65, bounds[i + 1][0] - 0.04, 2.65, op, label_dy=0.14)

    _legend_badge(
        ax,
        [(WHEAT, "RGB Input [0, 1]"), (SAGE, "Trainable Conv+BN+ReLU+Pool"), (TERRACOTTA, "Classifier Head"), (ALERT_RED, "Grad-CAM Target")],
        0.5,
        0.72,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor=BG_PARCHMENT)
    plt.close(fig)


def build_mobilenet_3d(out_path: Path) -> None:
    """Render 3D volumetric + two-phase fine-tuning diagram for MobileNetV2."""
    fig, ax = _new_canvas(
        figsize=(10.8, 4.2),
        xlim=(0.2, 14.6),
        ylim=(0.35, 5.15),
        title="MobileNetV2 -- Inverted Residuals & Two-Phase Fine-Tuning (2,561,830 Params)",
    )

    stages = [
        (1.05, 2.65, 2.05, 0.52, 0.22, WHEAT, "Input", "256x256x3", False),
        (3.10, 2.65, 1.70, 0.50, 0.40, SLATE_BLUE, "Stem + B1\nfeatures[0..1]", "128x128x16", False),
        (5.15, 2.65, 1.38, 0.48, 0.52, SLATE_BLUE, "IR Stages\nfeatures[2..6]", "32x32x32", False),
        (7.25, 2.65, 1.05, 0.44, 0.72, SLATE_BLUE, "IR Mid\nfeatures[7..13]", "16x16x96", False),
        (9.45, 2.65, 0.72, 0.42, 1.02, TERRACOTTA, "Top 5 Blocks\nfeatures[14..17]", "8x8x320", False),
        (11.35, 2.65, 0.65, 0.36, 1.22, TERRACOTTA, "Conv 1x1\nfeatures[18]", "8x8x1280", True),
        (13.45, 2.65, 0.85, 0.30, 0.45, INK_FOREST, "Shared Head", "1280->256->38", False),
    ]

    bounds = [_draw_3d_tensor(ax, *s) for s in stages]
    ops = ["ImageNet\nNorm", "Stride 2", "Inverted\nRes.", "Unfreeze\nPhase 2", "1x1\nExpand", "GAP +\nHead"]
    for i, op in enumerate(ops):
        _straight_arrow(ax, bounds[i][1] + 0.04, 2.65, bounds[i + 1][0] - 0.04, 2.65, op, label_dy=0.14)

    ax.text(5.2, 4.72, "Phase 1 & 2 Frozen Backbone (eval BatchNorm stats)", ha="center", va="center", fontsize=9.2, color=SLATE_BLUE, fontweight="bold")
    ax.text(11.3, 4.72, "Phase 2 Fine-Tuned (lr=1e-4) + Grad-CAM Target", ha="center", va="center", fontsize=9.2, color=TERRACOTTA, fontweight="bold")

    _legend_badge(
        ax,
        [(SLATE_BLUE, "Frozen ImageNetV2 Backbone"), (TERRACOTTA, "Fine-Tuned Top 5 Blocks"), (INK_FOREST, "Phase 1 Head (lr=1e-3)"), (ALERT_RED, "Grad-CAM Target")],
        0.5,
        0.72,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor=BG_PARCHMENT)
    plt.close(fig)


def build_efficientnet_3d(out_path: Path) -> None:
    """Render 3D volumetric + two-phase fine-tuning diagram for EfficientNetV2-S."""
    fig, ax = _new_canvas(
        figsize=(10.8, 4.2),
        xlim=(0.2, 14.6),
        ylim=(0.35, 5.15),
        title="EfficientNetV2-S -- Fused-MBConv + SE & Two-Phase Fine-Tuning (20,515,446 Params)",
    )

    stages = [
        (1.05, 2.65, 2.05, 0.52, 0.22, WHEAT, "Input", "256x256x3", False),
        (3.10, 2.65, 1.70, 0.50, 0.40, SLATE_BLUE, "Fused-MBConv\nfeatures[0..1]", "128x128x24", False),
        (5.15, 2.65, 1.38, 0.48, 0.60, SLATE_BLUE, "Fused-MBConv\nfeatures[2..3]", "32x32x64", False),
        (7.30, 2.65, 1.05, 0.44, 0.85, SLATE_BLUE, "MBConv + SE\nfeatures[4..5]", "16x16x160", False),
        (9.55, 2.65, 0.72, 0.42, 1.02, TERRACOTTA, "Stage 6 MBConv\nfeatures[6]", "8x8x256", False),
        (11.45, 2.65, 0.65, 0.36, 1.22, TERRACOTTA, "Head Conv\nfeatures[7]", "8x8x1280", True),
        (13.50, 2.65, 0.85, 0.30, 0.45, INK_FOREST, "Shared Head", "1280->256->38", False),
    ]

    bounds = [_draw_3d_tensor(ax, *s) for s in stages]
    ops = ["ImageNet\nNorm", "Fused\nStages", "Depthwise\n+ SE", "Unfreeze\nPhase 2", "1x1\nProj.", "GAP +\nHead"]
    for i, op in enumerate(ops):
        _straight_arrow(ax, bounds[i][1] + 0.04, 2.65, bounds[i + 1][0] - 0.04, 2.65, op, label_dy=0.14)

    ax.text(5.2, 4.72, "Phase 1 & 2 Frozen Stages (eval BatchNorm stats)", ha="center", va="center", fontsize=9.2, color=SLATE_BLUE, fontweight="bold")
    ax.text(11.3, 4.72, "Phase 2 Fine-Tuned Top 2 Stages (lr=1e-4) + Grad-CAM", ha="center", va="center", fontsize=9.2, color=TERRACOTTA, fontweight="bold")

    _legend_badge(
        ax,
        [(SLATE_BLUE, "Frozen ImageNetV1 Stages"), (TERRACOTTA, "Fine-Tuned Top 2 Stages"), (INK_FOREST, "Phase 1 Head (lr=1e-3)"), (ALERT_RED, "Grad-CAM Target")],
        0.5,
        0.72,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor=BG_PARCHMENT)
    plt.close(fig)


def build_gradcam_diagram(out_path: Path) -> None:
    """Render crossing-free orthogonal Grad-CAM attribution diagram."""
    fig, ax = _new_canvas(
        figsize=(10.8, 4.3),
        xlim=(0.0, 13.0),
        ylim=(0.15, 4.55),
        title="Gradient-Weighted Class Activation Mapping (Grad-CAM) Attribution Flow",
    )

    # Col 1 & Col 2 centered vertically at y=2.40
    b_in = _draw_3d_tensor(ax, 0.9, 2.40, 1.80, 0.50, 0.20, WHEAT, "Leaf Input", "256x256x3", False)
    b_feat = _draw_3d_tensor(ax, 3.15, 2.40, 1.05, 0.46, 1.02, SLATE_BLUE, r"Target Conv $A^k$", r"$H' \times W' \times C$", True)
    _straight_arrow(ax, b_in[1] + 0.04, 2.40, b_feat[0] - 0.04, 2.40, "Forward\nFeatures", label_dy=0.14)

    # Col 3 Upper (y=3.45): GAP + Classifier
    ax.add_patch(
        FancyBboxPatch(
            (4.95, 2.95),
            2.35,
            1.00,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=CARD_CREAM,
            edgecolor=INK_FOREST,
            linewidth=1.3,
            zorder=3,
        )
    )
    ax.text(6.12, 3.64, "GAP + Classifier", ha="center", va="center", fontsize=9.6, fontweight="bold", color=INK_FOREST, zorder=4)
    ax.text(6.12, 3.24, r"Target class logit $y^c$", ha="center", va="center", fontsize=8.8, color=TERRACOTTA, zorder=4)

    # Col 4 Upper (y=3.45): Backprop Gradients
    ax.add_patch(
        FancyBboxPatch(
            (7.95, 2.95),
            2.45,
            1.00,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=TERRACOTTA,
            edgecolor=INK_FOREST,
            linewidth=1.3,
            zorder=3,
        )
    )
    ax.text(9.18, 3.64, "Backprop Gradients", ha="center", va="center", fontsize=9.6, fontweight="bold", color=CARD_CREAM, zorder=4)
    ax.text(9.18, 3.22, r"$\alpha_k^c = \mathrm{GAP}(\partial y^c / \partial A^k)$", ha="center", va="center", fontsize=9.0, color=CARD_CREAM, zorder=4)

    # Col 4 Lower (y=1.35): Saliency Map L^c
    ax.add_patch(
        FancyBboxPatch(
            (7.95, 0.80),
            2.45,
            1.15,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=SAGE,
            edgecolor=INK_FOREST,
            linewidth=1.3,
            zorder=3,
        )
    )
    ax.text(9.18, 1.72, r"Saliency Map $L^c$", ha="center", va="center", fontsize=9.6, fontweight="bold", color=CARD_CREAM, zorder=4)
    ax.text(9.18, 1.33, r"$\mathrm{ReLU}(\sum_k \alpha_k^c A^k)$", ha="center", va="center", fontsize=8.6, color=CARD_CREAM, zorder=4)
    ax.text(9.18, 0.96, "Normalize to [0, 1]", ha="center", va="center", fontsize=8.2, color=CARD_CREAM, zorder=4)

    # Col 5 Lower (y=1.35): Heatmap Overlay
    b_out = _draw_3d_tensor(ax, 12.05, 1.40, 1.65, 0.46, 0.20, ALERT_RED, "Overlay", "256x256x3", False)

    # Non-crossing orthogonal connections:
    # 1. Target Conv A^k (right-top) -> L-bend -> GAP + Classifier (y=3.45)
    feat_right = b_feat[1] + 0.02
    _ortho_elbow_arrow(ax, [(feat_right, 2.75), (4.42, 2.75), (4.42, 3.45), (4.90, 3.45)])

    # 2. GAP + Classifier -> straight horizontal -> Backprop Gradients (y=3.45)
    _straight_arrow(ax, 7.35, 3.45, 7.90, 3.45)

    # 3. Backprop Gradients -> straight vertical down -> Saliency Map L^c (x=9.18)
    _straight_arrow(ax, 9.18, 2.90, 9.18, 1.95, label="Weights", label_dx=0.14, label_dy=0.0, ha="left", va="center")

    # 4. Target Conv A^k (right-bottom) -> L-bend -> straight horizontal into Saliency Map L^c (y=1.38)
    _ortho_elbow_arrow(ax, [(feat_right, 2.05), (4.42, 2.05), (4.42, 1.38), (7.90, 1.38)])
    ax.text(6.12, 1.50, r"Spatial feature maps $A^k$", ha="center", va="bottom", fontsize=8.5, color="#3B473C", zorder=5)

    # 5. Saliency Map L^c -> straight horizontal -> Heatmap Overlay (y=1.40)
    _straight_arrow(ax, 10.45, 1.40, b_out[0] - 0.04, 1.40, "Bilinear\nUpsample", label_dy=0.14)

    ax.text(
        6.5,
        0.35,
        r"Single-pass hook captures activations $A^k$ and gradients $\partial y^c / \partial A^k$ simultaneously under exact inference preprocessing.",
        ha="center",
        va="center",
        fontsize=8.8,
        style="italic",
        color=INK_FOREST,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", facecolor=BG_PARCHMENT)
    plt.close(fig)


def generate_all_diagrams(output_dir: Path = DIAGRAMS_DIR) -> list[Path]:
    """Generate all architecture, pipeline, and Grad-CAM schematic PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (output_dir / "pipeline_leak_free.png", build_pipeline_diagram),
        (output_dir / "arch_baseline_3d.png", build_baseline_3d),
        (output_dir / "arch_mobilenet_3d.png", build_mobilenet_3d),
        (output_dir / "arch_efficientnet_3d.png", build_efficientnet_3d),
        (output_dir / "gradcam_mechanism.png", build_gradcam_diagram),
    ]
    paths: list[Path] = []
    for path, builder in targets:
        builder(path)
        paths.append(path)
        print(f"Generated: {path}")
    return paths


if __name__ == "__main__":
    generate_all_diagrams()
