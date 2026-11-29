"""About page documenting dataset integrity, 3D architectures, results, and Grad-CAM."""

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

from predictor import load_metrics_summary  # noqa: E402
from src.config import FIGURES_DIR, MODEL_SPECS  # noqa: E402
from styles import field_divider, field_label, inject_css, stat_block  # noqa: E402


st.set_page_config(
    page_title="About | Plant Disease Classifier",
    layout="wide",
)

inject_css()
metrics_map = load_metrics_summary()
DIAGRAMS_DIR = FIGURES_DIR / "diagrams"
GRADCAM_DIR = FIGURES_DIR / "gradcam_comparison"

field_label("TECHNICAL OVERVIEW")
st.markdown("# Methodology & Architecture")

st.html(
    """
    <p style="font-size:1.05rem; max-width:780px; opacity:0.86;">
    This system benchmarks a custom four-stage Convolutional Neural Network against two
    ImageNet-pretrained transfer learning architectures across 38 botanical pathology
    categories, combining leak-free group partitioning with Gradient-weighted Class
    Activation Mapping (Grad-CAM) for spatially grounded interpretability.
    </p>
    """
)

field_divider()

# Dataset & Split Integrity
field_label("DATASET & SPLIT INTEGRITY")
st.markdown("## New Plant Diseases Dataset (Augmented)")

st.markdown(
    """
    The corpus comprises 87,867 RGB leaf micrographs (`256 x 256`) spanning 14 crop
    species and 38 healthy or symptomatic classes. A structural audit of the original
    benchmark partition revealed substantial **source-level data leakage**: augmented
    rotations and reflections generated from the same physical specimen appeared across
    both training and validation sets, inflating naive validation accuracy.
    """
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.html(stat_block("38", "Disease classes"))
with c2:
    st.html(stat_block("70,270", "Grouped train images"))
with c3:
    st.html(stat_block("17,597", "Grouped val images"))
with c4:
    st.html(stat_block("33", "Unseen held-out test"))

st.html(
    """
    <div class="field-card">
        <strong>Leak-free group-stratified splitting.</strong> By parsing canonical
        specimen identifiers prior to partitioning, all geometric derivatives belonging to a
        single source photograph remain strictly confined to either the training subset
        (36,675 source groups) or the validation subset (9,165 source groups), yielding
        zero group overlap. An independent 33-image held-out test benchmark provides an
        additional out-of-distribution generalization check.
    </div>
    """
)

pipeline_fig = DIAGRAMS_DIR / "pipeline_leak_free.png"
if pipeline_fig.exists():
    st.image(str(pipeline_fig), width="stretch")

field_divider()

# Methodology & 3D Architecture Diagrams
field_label("ARCHITECTURES & TRAINING PROTOCOL")
st.markdown("## Training pipeline and model architectures")

tab1, tab2, tab3, tab4 = st.tabs([
    "Data Pipeline",
    "Baseline CNN",
    "MobileNetV2",
    "EfficientNetV2-S",
])

with tab1:
    st.markdown(
        """
        All three models operate under an identical preprocessing and regularization
        regime so performance differences reflect representational capacity rather than
        augmentation variance:

        - **Training augmentation (GPU-accelerated):** random horizontal flip (`p = 0.5`)
          and bilinear affine rotation (`+/- 7 degrees`) applied on-device after `uint8`
          transfer.
        - **Deterministic evaluation:** fixed `256 x 256` resizing without stochastic
          perturbation during validation, testing, and Grad-CAM attribution.
        - **Input scaling:** `[0, 1]` normalization for the custom CNN trained from
          scratch; ImageNet channel statistics (`mean = [0.485, 0.456, 0.406]`,
          `std = [0.229, 0.224, 0.225]`) for pretrained backbones.
        - **Optimization & scheduling:** `AdamW` (`weight_decay = 1e-4`), CUDA mixed
          precision (`AMP`), `ReduceLROnPlateau`, and `EarlyStopping` monitoring
          validation cross-entropy loss.
        """
    )

with tab2:
    st.markdown(
        """
        A compact, four-stage convolutional encoder trained end-to-end from random
        initialization (`256 x 256 x 3 -> 16 x 16 x 256`), designed as a low-parameter
        reference architecture (`464,710` parameters):

        - **Feature extractor:** four sequential `Conv2d (3x3, bias=False) -> BatchNorm2d
          -> ReLU -> MaxPool2d (2x2)` stages expanding channel capacity `32 -> 64 -> 128
          -> 256`. Non-in-place `ReLU` is preserved in the final stage to keep backward
          hook gradients exact for Grad-CAM.
        - **Classification head:** Global Adaptive Average Pooling (`256-D`) followed by
          `Linear(256, 256) -> BatchNorm1d -> ReLU -> Dropout(0.3) -> Linear(256, 38)`.
        - **Schedule:** single-phase optimization for up to 20 epochs (`lr = 1e-3`).
        """
    )
    arch_base = DIAGRAMS_DIR / "arch_baseline_3d.png"
    if arch_base.exists():
        st.image(str(arch_base), width="stretch")
    if "baseline" in metrics_map:
        m = metrics_map["baseline"]
        st.html(stat_block(f"{m['params']:,}", f"Parameters | Best epoch {m.get('best_epoch', '-')} | Val Acc {m['val_accuracy']*100:.2f}%"))

with tab3:
    st.markdown(
        """
        Lightweight mobile architecture initialized from `IMAGENET1K_V2` pretrained
        weights (`2,561,830` total parameters), leveraging **depthwise separable
        convolutions** and **inverted residual blocks with linear bottlenecks**:

        - **Phase 1 (Head Adaptation, up to 6 epochs, `lr = 1e-3`):** freezes all 19
          convolutional feature blocks (`features[0..18]`) while locking `BatchNorm`
          layers in `eval()` mode so pretrained ImageNet running statistics remain
          uncorrupted while the 38-way head stabilizes.
        - **Phase 2 (Top-Block Fine-Tuning, up to 12 epochs, `lr = 1e-4`):** reloads
          the best Phase-1 weights and unfreezes the final 5 inverted residual blocks
          (`features[14..18]`, `8 x 8 x 320 -> 1280`) for domain-specific leaf texture
          refinement.
        """
    )
    arch_mob = DIAGRAMS_DIR / "arch_mobilenet_3d.png"
    if arch_mob.exists():
        st.image(str(arch_mob), width="stretch")
    if "mobilenet" in metrics_map:
        m = metrics_map["mobilenet"]
        st.html(stat_block(f"{m['params']:,}", f"Parameters | Best epoch {m.get('best_epoch', '-')} | Val Acc {m['val_accuracy']*100:.2f}%"))

with tab4:
    st.markdown(
        """
        High-capacity compound-scaled architecture initialized from `IMAGENET1K_V1`
        weights (`20,515,446` parameters), combining **Fused-MBConv** blocks in early
        high-resolution stages with **MBConv + Squeeze-and-Excitation (SE)** channel
        attention in deeper semantic stages:

        - **Phase 1 (Head Adaptation, up to 6 epochs, `lr = 1e-3`):** trains the shared
          dense classification head with frozen `backbone.features[0..7]` and fixed
          ImageNet `BatchNorm` statistics.
        - **Phase 2 (Top-Stage Fine-Tuning, up to 12 epochs, `lr = 1e-4`):** reloads
          the best Phase-1 checkpoint and unfreezes the top 2 semantic stages
          (`features[6..7]`, `8 x 8 x 256 -> 1280`) under mixed precision (`AMP`),
          capturing fine necrotic margin cues between visually similar pathologies.
        """
    )
    arch_eff = DIAGRAMS_DIR / "arch_efficientnet_3d.png"
    if arch_eff.exists():
        st.image(str(arch_eff), width="stretch")
    if "efficientnet" in metrics_map:
        m = metrics_map["efficientnet"]
        st.html(stat_block(f"{m['params']:,}", f"Parameters | Best epoch {m.get('best_epoch', '-')} | Val Acc {m['val_accuracy']*100:.2f}%"))

field_divider()

# Results table & charts
field_label("EMPIRICAL BENCHMARK")
st.markdown("## Model comparison")

if metrics_map:
    rows_html = []
    for key, spec in MODEL_SPECS.items():
        m = metrics_map.get(key)
        if not m:
            continue
        best_ep = "-" if m.get("best_epoch") is None else str(int(m["best_epoch"]))
        rows_html.append(
            f'<tr style="border-bottom:1px solid #EDE6D6;">'
            f'<td style="padding:0.6rem 0.4rem;">{html.escape(spec.display_name)}</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{html.escape(m["split_mode"])}</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{m["params"]:,}</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{best_ep}</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{m["val_accuracy"]*100:.2f}%</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{m["val_loss"]:.4f}</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{m["f1_macro"]*100:.2f}%</td>'
            f'<td style="text-align:right; padding:0.6rem 0.4rem;">{m["test_accuracy"]*100:.2f}% ({m["test_correct"]}/{m["test_total"]})</td>'
            f"</tr>"
        )

    st.html(
        f"""
        <div class="field-card" style="padding:0.8rem 1.2rem; overflow-x:auto;">
            <table style="width:100%; border-collapse:collapse; font-size:0.92rem;">
                <thead>
                    <tr style="border-bottom:2px solid #C9A876;">
                        <th style="text-align:left; padding:0.6rem 0.4rem;">Model</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Split</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Params</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Best Epoch</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Val Acc</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Val Loss</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Macro F1</th>
                        <th style="text-align:right; padding:0.6rem 0.4rem;">Test Acc</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(rows_html)}
                </tbody>
            </table>
        </div>
        """
    )

    comp_acc = FIGURES_DIR / "comparison_accuracy_f1.png"
    comp_loss = FIGURES_DIR / "comparison_val_loss.png"
    if comp_acc.exists() and comp_loss.exists():
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.image(str(comp_acc), caption="Validation accuracy, macro F1, and held-out test accuracy", width="stretch")
        with col_c2:
            st.image(str(comp_loss), caption="Validation cross-entropy loss across architectures", width="stretch")
else:
    st.info("Evaluation metrics are not yet available.")

field_divider()

# Interpretability & Visual Grad-CAM Explanation
field_label("EXPLAINABILITY & SALIENCY ANALYSIS")
st.markdown("## Why Grad-CAM matters")

st.markdown(
    """
    Headline classification accuracy alone cannot verify whether a convolutional model
    identifies genuine foliar pathology (chlorosis, necrotic rings, rust pustules)
    or exploits spurious shortcuts such as background texture, lighting gradients, or
    zero-padding border artifacts. **Gradient-weighted Class Activation Mapping (Grad-CAM)**
    exposes spatial evidence directly from the final convolutional feature maps $A^k$
    using gradients flowing back from the predicted class logit $y^c$:
    """
)

st.latex(
    r"\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A^k_{ij}}, \qquad "
    r"L^c_{\text{Grad-CAM}} = \operatorname{ReLU}\!\left(\sum_{k} \alpha_k^c A^k\right)"
)

gradcam_diag = DIAGRAMS_DIR / "gradcam_mechanism.png"
if gradcam_diag.exists():
    st.image(str(gradcam_diag), width="stretch")

st.html(
    """
    <div class="field-card disease">
        <strong>Empirical finding across architectures.</strong> Applying Grad-CAM under
        identical inference preprocessing shows that ImageNet-pretrained models
        (<em>MobileNetV2</em> and <em>EfficientNetV2-S</em>) form coherent saliency regions
        anchored to diseased leaf lesions, whereas the shallow from-scratch <em>Baseline CNN</em>
        exhibits fragmented spot responses accompanied by faint border-padding artifacts.
    </div>
    """
)

case_potato = GRADCAM_DIR / "compare_PotatoEarlyBlight1.png"
case_tomato = GRADCAM_DIR / "compare_TomatoEarlyBlight1.png"
if case_potato.exists() or case_tomato.exists():
    st.markdown("### Qualitative Grad-CAM Case Studies")
    if case_potato.exists():
        st.image(
            str(case_potato),
            caption="Potato Early Blight: transfer-learned backbones localize across necrotic lesions, whereas Baseline CNN shows isolated spot activations and faint image-border responses.",
            width="stretch",
        )
    if case_tomato.exists():
        st.image(
            str(case_tomato),
            caption="Diagnostic ambiguity on severe blight (Tomato Early Blight): even when MobileNetV2 and EfficientNetV2-S confuse Early vs. Late Blight (EfficientNetV2-S split 60.9% vs. 39.1%), their attention remains concentrated on damaged leaf tissue rather than background edges.",
            width="stretch",
        )
