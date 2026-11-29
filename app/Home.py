"""Streamlit landing page for the Plant Disease Classifier."""

from __future__ import annotations

import html
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
for p in (str(ROOT_DIR), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from predictor import load_metrics_summary  # noqa: E402
from src.config import MODEL_SPECS  # noqa: E402
from styles import field_divider, field_label, inject_css, stat_block  # noqa: E402


st.set_page_config(
    page_title="Plant Disease Classifier",
    layout="wide",
)

inject_css()
metrics_map = load_metrics_summary()

# Hero
field_label("COMPUTER VISION | PYTORCH")

st.html(
    """
    <h1 style="font-size:3.0rem; line-height:1.12; border-bottom:none; margin-bottom:0.4rem;">
        Reading the leaf<br>before the harvest fails
    </h1>
    <p style="font-size:1.06rem; color:#2D3A2E; max-width:680px; opacity:0.85; margin-top:0.5rem;">
        A PyTorch deep learning system trained to recognize 38 plant disease conditions
        from a single leaf photograph, comparing a lightweight custom CNN against
        MobileNetV2 and EfficientNetV2-S transfer learning with Grad-CAM visual explanations.
    </p>
    """
)

col_cta, _ = st.columns([1, 3])
with col_cta:
    if st.button("Open Interactive Demo", width="stretch"):
        st.switch_page("pages/2_Demo.py")

field_divider()

# Key stats row
field_label("AT A GLANCE")

best_val_acc = "--"
if metrics_map:
    top_val = max(m["val_accuracy"] for m in metrics_map.values())
    best_val_acc = f"{top_val * 100:.2f}%"

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.html(stat_block("38", "Disease classes"))
with c2:
    st.html(stat_block("87,867", "Total dataset images"))
with c3:
    st.html(stat_block(best_val_acc, "Best val accuracy"))
with c4:
    st.html(stat_block(str(len(MODEL_SPECS)), "Models compared"))

field_divider()

# Model cards
field_label("THE THREE APPROACHES")
st.markdown("### Custom CNN vs. ImageNet Transfer Learning")

descriptions = {
    "baseline": (
        "healthy",
        "4-block convolutional network trained from scratch with BatchNorm, ReLU, "
        "and Global Average Pooling. Fast inference and compact parameter footprint.",
    ),
    "mobilenet": (
        "",
        "Depthwise-separable transfer learning initialized from ImageNet weights "
        "and fine-tuned in two phases with standard ImageNet normalization.",
    ),
    "efficientnet": (
        "",
        "Modern fused-MBConv architecture pretrained on ImageNet and fine-tuned "
        "to capture fine-grained lesion textures across visually similar diseases.",
    ),
}

cols = st.columns(len(MODEL_SPECS))
for col, (key, spec) in zip(cols, MODEL_SPECS.items()):
    card_variant, desc = descriptions[key]
    m = metrics_map.get(key)
    if m:
        subtitle = (
            f"{m['params']:,} params | val acc {m['val_accuracy']*100:.2f}% | "
            f"test acc {m['test_accuracy']*100:.2f}%"
        )
    else:
        subtitle = "Pending evaluation"

    with col:
        st.html(
            f"""
            <div class="field-card {card_variant}">
                <h3 style="margin-top:0;">{html.escape(spec.display_name)}</h3>
                <p style="font-family:var(--font-mono); font-size:0.78rem;
                          opacity:0.78; margin-bottom:0.8rem;">
                    {html.escape(subtitle)}
                </p>
                <p style="margin-bottom:0;">{html.escape(desc)}</p>
            </div>
            """
        )

field_divider()

st.html(
    """
    <p style="opacity:0.68; font-size:0.85rem;">
    Use the sidebar to read the dataset and methodology details in
    <strong>About</strong>, or switch to <strong>Demo</strong> to classify leaf images
    and inspect Grad-CAM heatmaps.
    </p>
    """
)
