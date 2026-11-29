"""Compare metrics across all trained models and generate summary charts."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, MODEL_SPECS, REPORTS_DIR


PALETTE = ["#3B6E52", "#8B5E3C", "#4A6FA5"]


def load_metrics() -> pd.DataFrame:
    """Load available model metrics JSON files in canonical MODEL_SPECS order."""
    records = []
    for spec in MODEL_SPECS.values():
        if spec.metrics_path.exists():
            with open(spec.metrics_path, encoding="utf-8") as f:
                records.append(json.load(f))
    if not records:
        raise FileNotFoundError(f"No metrics JSON files found in {REPORTS_DIR}")
    return pd.DataFrame(records)


def print_comparison_table(df: pd.DataFrame) -> None:
    """Print a formatted comparison table to stdout."""
    print("\n" + "=" * 86)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 86)
    table = pd.DataFrame({
        "Model": df["model_name"],
        "Params": df["params"].apply(lambda x: f"{x:,}"),
        "Best Epoch": df["best_epoch"].apply(lambda x: "-" if pd.isna(x) else str(int(x))),
        "Val Acc": df["val_accuracy"].apply(lambda x: f"{x * 100:.2f}%"),
        "Val Loss": df["val_loss"].apply(lambda x: f"{x:.4f}"),
        "F1 (Macro)": df["f1_macro"].apply(lambda x: f"{x * 100:.2f}%"),
        "Test Acc": df["test_accuracy"].apply(lambda x: f"{x * 100:.2f}%"),
    }).set_index("Model")
    print(table.to_string())
    print("=" * 86 + "\n")


def _annotate_bars(ax, bars, fmt: str) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )


def plot_accuracy_f1(df: pd.DataFrame) -> None:
    """Plot validation accuracy, macro F1, and unseen test accuracy side by side."""
    models = df["model_name"].tolist()
    val_acc = (df["val_accuracy"] * 100).tolist()
    f1 = (df["f1_macro"] * 100).tolist()
    test_acc = (df["test_accuracy"] * 100).tolist()

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width, val_acc, width, label="Val Accuracy", color="#3B6E52")
    b2 = ax.bar(x, f1, width, label="Macro F1", color="#8B5E3C")
    b3 = ax.bar(x + width, test_acc, width, label="Unseen Test Accuracy", color="#4A6FA5")

    min_score = min(val_acc + f1 + test_acc)
    y_min = max(0.0, np.floor(min_score / 5.0) * 5.0 - 5.0)
    ax.set_ylim(y_min, 102.0)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison - Validation & Test Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bars in (b1, b2, b3):
        _annotate_bars(ax, bars, "{:.2f}%")

    plt.tight_layout()
    out = FIGURES_DIR / "comparison_accuracy_f1.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_single_metric(
    df: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
    fmt: str,
    filename: str,
) -> None:
    """Plot a single scalar comparison bar chart across models."""
    models = df["model_name"].tolist()
    values = df[column].tolist()
    colors = PALETTE[: len(models)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(models, values, color=colors)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(values) * 1.15 if values else 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    _annotate_bars(ax, bars, fmt)

    plt.tight_layout()
    out = FIGURES_DIR / filename
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_metrics()
    print_comparison_table(df)

    plot_accuracy_f1(df)
    plot_single_metric(
        df,
        column="params",
        ylabel="Number of Parameters",
        title="Model Comparison - Parameter Count",
        fmt="{:,.0f}",
        filename="comparison_params.png",
    )
    plot_single_metric(
        df,
        column="val_loss",
        ylabel="Validation Loss",
        title="Model Comparison - Validation Loss",
        fmt="{:.4f}",
        filename="comparison_val_loss.png",
    )

    summary_path = REPORTS_DIR / "comparison_summary.json"
    df.to_json(summary_path, orient="records", indent=4)
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
