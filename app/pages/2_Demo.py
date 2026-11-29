"""Interactive Streamlit demo for leaf disease classification and Grad-CAM."""

from __future__ import annotations

import html
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = APP_DIR.parent
for p in (str(ROOT_DIR), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from predictor import (  # noqa: E402
    analyze_image_bytes,
    load_metrics_summary,
)
from src.config import (  # noqa: E402
    CLASS_NAMES,
    MODEL_SPECS,
    TEST_IMAGES_DIR,
    format_class_name,
    get_model_spec,
    infer_test_image_label,
)
from src.data import IMAGE_EXTENSIONS  # noqa: E402
from styles import (  # noqa: E402
    field_divider,
    field_label,
    inject_css,
    render_top_predictions,
)


st.set_page_config(
    page_title="Demo | Plant Disease Classifier",
    layout="wide",
)

inject_css()
metrics_map = load_metrics_summary()


@st.cache_data(show_spinner=False)
def _list_sample_files() -> list[Path]:
    if not TEST_IMAGES_DIR.exists():
        return []
    return sorted(
        p for p in TEST_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


@st.cache_data(show_spinner=False)
def _read_sample_bytes(file_path_str: str) -> bytes:
    return Path(file_path_str).read_bytes()


field_label("LIVE DEMO")
st.markdown("# Identify a leaf")
st.html(
    """
    <p style="opacity:0.82; max-width:660px; margin-top:0;">
    Upload a leaf photograph or pick a sample from the test set. The model returns
    top class probabilities across 38 categories along with a Grad-CAM overlay
    computed from the exact same normalized input tensor.
    </p>
    """
)

# Sidebar controls
st.sidebar.markdown("### Model")
model_keys = list(MODEL_SPECS.keys())
selected_key = st.sidebar.selectbox(
    "Choose model",
    model_keys,
    format_func=lambda k: MODEL_SPECS[k].display_name,
    label_visibility="collapsed",
)

compare_all = st.sidebar.checkbox("Compare all available models", value=False)
show_gradcam = st.sidebar.checkbox("Show Grad-CAM", value=True)

st.sidebar.markdown("---")
sidebar_lines = []
for key, spec in MODEL_SPECS.items():
    m = metrics_map.get(key)
    if m:
        sidebar_lines.append(
            f"<strong>{html.escape(spec.display_name)}</strong><br>"
            f"{m['params']:,} params | {m['val_accuracy']*100:.2f}% val acc"
        )
    else:
        sidebar_lines.append(f"<strong>{html.escape(spec.display_name)}</strong><br>Not trained yet")

st.sidebar.html(
    f'<p style="font-size:0.75rem; opacity:0.85; line-height:1.55; color:var(--parchment);">'
    f'{"<br><br>".join(sidebar_lines)}</p>'
)

field_divider()


def _render_status_card(predicted_class: str, ground_truth: str | None) -> None:
    is_healthy = "healthy" in predicted_class.lower()
    card_class = "healthy" if is_healthy else "disease"
    status_word = "Healthy" if is_healthy else "Disease detected"
    label = format_class_name(predicted_class)
    gt_note = ""
    if ground_truth is not None:
        match_text = (
            "Matches ground truth"
            if predicted_class == ground_truth
            else f"Ground truth: {format_class_name(ground_truth)}"
        )
        gt_note = (
            f"<p style='margin:0.4rem 0 0 0; font-size:0.85rem; opacity:0.78;'>"
            f"{html.escape(match_text)}</p>"
        )

    st.html(
        f"""
        <div class="field-card {card_class}">
            <p style="font-family:var(--font-mono); font-size:0.72rem;
                      text-transform:uppercase; letter-spacing:0.08em; opacity:0.7; margin:0 0 0.3rem 0;">
                {html.escape(status_word)}
            </p>
            <h2 style="margin:0; font-size:1.35rem; line-height:1.25;">{html.escape(label)}</h2>
            {gt_note}
        </div>
        """
    )


def _render_single_model(
    model_key: str,
    image_bytes: bytes,
    ground_truth: str | None,
    gradcam_enabled: bool,
) -> None:
    spec = get_model_spec(model_key)
    try:
        with st.spinner(f"Running {spec.display_name}..."):
            idx, conf, probs, input_rgb, overlay = analyze_image_bytes(
                image_bytes, model_key, gradcam_enabled
            )
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    predicted_class = CLASS_NAMES[idx]

    if gradcam_enabled and overlay is not None:
        col_img, col_cam = st.columns(2)
        with col_img:
            field_label("MODEL INPUT (256x256)")
            st.image(input_rgb, width="stretch")
        with col_cam:
            field_label("MODEL ATTENTION (GRAD-CAM)")
            st.image(overlay, width="stretch")
    else:
        field_label("MODEL INPUT (256x256)")
        col_preview, _ = st.columns([1, 1])
        with col_preview:
            st.image(input_rgb, width="stretch")

    field_divider()

    _render_status_card(predicted_class, ground_truth)

    col_conf, col_model = st.columns(2)
    with col_conf:
        st.metric("Confidence", f"{conf * 100:.2f}%")
    with col_model:
        st.metric("Model used", spec.display_name)

    field_divider()
    field_label("TOP 5 PREDICTIONS")
    top5_idx = probs.argsort()[-5:][::-1]
    top5_items = [
        (format_class_name(CLASS_NAMES[int(i)]), float(probs[int(i)]))
        for i in top5_idx
    ]
    render_top_predictions(top5_items)


def _render_comparison(
    image_bytes: bytes,
    ground_truth: str | None,
    gradcam_enabled: bool,
) -> None:
    available_keys = [k for k, spec in MODEL_SPECS.items() if spec.checkpoint_path.exists()]
    if not available_keys:
        st.error("No trained model checkpoints are currently available.")
        return

    field_label("SIDE-BY-SIDE COMPARISON")
    if ground_truth is not None:
        st.caption(f"Ground truth: {format_class_name(ground_truth)}")

    with st.spinner("Running inference across all available models..."):
        results = [
            (key, *analyze_image_bytes(image_bytes, key, gradcam_enabled))
            for key in available_keys
        ]

    cols = st.columns(len(results))
    for col, (key, idx, conf, _probs, input_rgb, overlay) in zip(cols, results):
        spec = get_model_spec(key)
        predicted_class = CLASS_NAMES[idx]

        with col:
            st.markdown(f"### {spec.display_name}")
            display_img = overlay if (gradcam_enabled and overlay is not None) else input_rgb
            st.image(display_img, width="stretch")
            _render_status_card(predicted_class, ground_truth)
            st.metric("Confidence", f"{conf * 100:.2f}%")


@st.fragment
def _demo_workspace(
    active_model_key: str,
    compare_mode: bool,
    gradcam_mode: bool,
) -> None:
    source_mode = st.radio(
        "Image source",
        ["Upload an image", "Use sample test image"],
        horizontal=True,
    )

    image_bytes: bytes | None = None
    ground_truth: str | None = None

    if source_mode == "Upload an image":
        uploaded_file = st.file_uploader(
            "Upload a leaf image",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
    else:
        sample_files = _list_sample_files()
        if not sample_files:
            st.warning(f"No sample test images found in {TEST_IMAGES_DIR}")
        else:
            selected_sample = st.selectbox(
                "Select a sample image",
                sample_files,
                format_func=lambda p: p.name,
            )
            image_bytes = _read_sample_bytes(str(selected_sample))
            ground_truth = infer_test_image_label(selected_sample.name)

    if image_bytes is not None:
        if compare_mode:
            _render_comparison(image_bytes, ground_truth, gradcam_mode)
        else:
            _render_single_model(active_model_key, image_bytes, ground_truth, gradcam_mode)
    else:
        st.html(
            """
            <div class="field-card">
                Upload a leaf image or choose a sample test image above to run classification.
            </div>
            """
        )


_demo_workspace(selected_key, compare_all, show_gradcam)
