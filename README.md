<div align="center">

# Plant Disease Classification

**End-to-end PyTorch computer vision pipeline for 38-class foliar disease recognition, benchmarking a custom 4-block CNN against MobileNetV2 and EfficientNetV2-S with single-pass Grad-CAM visual explanations.**

<p>
  <img src="https://img.shields.io/badge/Python-3.11.9-2D3A2E?style=flat-square&labelColor=EDE6D6" alt="Python 3.11.9" />
  <img src="https://img.shields.io/badge/PyTorch-2.14.1%2BCUDA_12.6-8B5E3C?style=flat-square&labelColor=EDE6D6" alt="PyTorch 2.14.1+cu126" />
  <img src="https://img.shields.io/badge/TorchVision-0.29.1-8B5E3C?style=flat-square&labelColor=EDE6D6" alt="TorchVision 0.29.1" />
  <img src="https://img.shields.io/badge/Streamlit-1.58.0-6B8E4E?style=flat-square&labelColor=EDE6D6" alt="Streamlit 1.58.0" />
  <img src="https://img.shields.io/badge/OpenCV-4.13.0-4A6FA5?style=flat-square&labelColor=EDE6D6" alt="OpenCV 4.13.0" />
</p>

<p>
  <img src="https://img.shields.io/badge/scikit--learn-1.9.1-4A6FA5?style=flat-square&labelColor=EDE6D6" alt="scikit-learn 1.9.1" />
  <img src="https://img.shields.io/badge/Dataset-87%2C867_Leaf_Images-2D3A2E?style=flat-square&labelColor=C9A876" alt="Dataset 87,867 Images" />
  <img src="https://img.shields.io/badge/Classes-38_Categories-2D3A2E?style=flat-square&labelColor=C9A876" alt="38 Plant Disease Classes" />
  <img src="https://img.shields.io/badge/Explainability-Grad--CAM-A33D2C?style=flat-square&labelColor=EDE6D6" alt="Grad-CAM Explainability" />
</p>

</div>

---

## Project Pipeline Overview

1. **Phase 1 -- Exploratory Data Analysis (EDA) & Data Partitioning:** Audit class balance, species coverage, and specimen grouping across 87,867 images.
2. **Phase 2 -- Data Loading & Preprocessing:** C++ JPEG decoding (`uint8`), host-to-device transfer, on-GPU augmentation, and per-architecture normalization.
3. **Phase 3 -- Model Architectures & Training:** Custom 4-block CNN vs. two-phase ImageNet transfer learning (`MobileNetV2`, `EfficientNetV2-S`) with `AdamW`, CUDA `AMP`, `EarlyStopping`, and atomic resume checkpoints.
4. **Phase 4 -- Evaluation & Quantitative Comparison:** Macro F1, validation loss, 38x38 confusion matrices, and unseen held-out test error analysis.
5. **Phase 5 -- Interpretability (Grad-CAM) & Demo:** Single-pass gradient-weighted saliency visualization, qualitative case studies, CLI inference, and Streamlit web app.

---

## Phase 1: Exploratory Data Analysis (EDA) & Data Partitioning

Source dataset: **New Plant Diseases Dataset (Augmented)** (`256x256` RGB images).

| Exploratory Metric | Observed Value |
| :--- | :--- |
| Plant species | 14 crop and fruit species |
| Total categories | 38 classes (26 diseased, 12 healthy) |
| Combined augmented images | 87,867 (`70,295` official train + `17,572` official valid) |
| Class balance (`min / median / max`) | `2,052` (`Corn Cercospora`) / `2,306` / `2,527` (`Soybean healthy`), mean `2,312.3` |
| Unique physical source leaves | 45,840 specimen groups |
| Independent held-out test set | 33 unseen leaf photos across 8 disease/healthy categories |

During EDA, filename inspection showed that pre-augmented derivatives of the same source photograph (suffixes such as `_270deg` and `_flipLR`) were spread across both the official `train/` and `valid/` folders, which causes validation accuracy inflation if evaluated directly. To prevent data leakage, `src/data.py` extracts canonical specimen identifiers before splitting and assigns all augmented variants of a leaf together into either training (`70,270` images, `36,675` groups) or validation (`17,597` images, `9,165` groups) with zero group overlap (`--split-mode grouped`, while retaining `--split-mode official` for baseline comparison).

<div align="center">
  <img src="figures/diagrams/pipeline_leak_free.png" alt="Grouped Split and GPU Training Dataflow" width="95%" />
  <br />
  <sub><em>Figure 1: Specimen-grouped dataset partitioning and CUDA AMP training/evaluation workflow.</em></sub>
</div>

---

## Phase 2: Data Loading & Preprocessing Pipeline

- **Fast Disk I/O & Decoding (`FastUint8LeafDataset`):** Scans class folders with `os.scandir` and decodes JPEGs directly to `(3, 256, 256)` `uint8` tensors via C++ `libjpeg` (`torchvision.io.decode_image`), minimizing CPU overhead and Windows DataLoader memory duplication (`num_workers=2`, `prefetch_factor=2`, pinned memory).
- **On-GPU Batch Augmentation (`prepare_batch_on_device`):** Transfers compact `uint8` batches to CUDA (`non_blocking=True`), casts to `float32` scaled in `[0, 1]`, applies stochastic horizontal flips (`p=0.5`) and bilinear affine rotations (`+/-7 degrees`) directly on GPU (`gpu_augment_batch`), and converts tensors to `channels_last` memory format.
- **Model-Specific Normalization:**
  - `Baseline CNN`: `[0, 1]` scaling (`mean=(0, 0, 0)`, `std=(1, 1, 1)`).
  - `MobileNetV2` & `EfficientNetV2-S`: ImageNet channel normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- **Deterministic Evaluation & Inference (`build_transform`):** Applies EXIF orientation correction (`ImageOps.exif_transpose`), bilinear `256x256` resizing, and exact model normalization without stochastic perturbation.

---

## Phase 3: Model Architectures & Training Strategy

| Model Key | Architecture | Initialization | Training Schedule | Grad-CAM Target Layer |
| :--- | :--- | :--- | :--- | :--- |
| `baseline` | Custom 4-Block CNN (`32->64->128->256`) | Random (`from scratch`) | 1 phase (`AdamW`, `lr=1e-3`, max 20 epochs, `patience=5`) | `features[-1][2]` (Block 4 ReLU) |
| `mobilenet` | MobileNetV2 | `IMAGENET1K_V2` | Phase 1 head (`1e-3`, 6 ep) -> Phase 2 top 5 blocks (`1e-4`, 12 ep) | `backbone.features[-1]` (`8x8x1280`) |
| `efficientnet` | EfficientNetV2-S | `IMAGENET1K_V1` | Phase 1 head (`1e-3`, 6 ep) -> Phase 2 top 2 stages (`1e-4`, 12 ep) | `backbone.features[-1]` (`8x8x1280`) |

**Transfer Learning & Optimization Controls:**
- Both pretrained backbones share a unified classification head (`Linear(in_features, 256) -> BatchNorm1d -> ReLU -> Dropout(0.3) -> Linear(256, 38)`).
- In **Phase 1**, `freeze_backbone()` keeps `backbone.features` in `eval()` mode so ImageNet `BatchNorm` running statistics do not drift while the randomly initialized classifier adapts.
- In **Phase 2**, the best Phase-1 checkpoint is reloaded and the top semantic blocks (`features[14..18]` for MobileNetV2, `features[6..7]` for EfficientNetV2-S) are unfrozen at a 10x lower learning rate (`1e-4`).
- Training uses CUDA mixed precision (`torch.amp`), `ReduceLROnPlateau` (`factor=0.2, patience=2`), `EarlyStopping` (`min_delta=1e-4`), and atomic `.resume.pt` snapshots written after each epoch (`--resume` / `--no-resume`).

<div align="center">
  <img src="figures/diagrams/arch_baseline_3d.png" alt="Baseline CNN 3D Architecture" width="95%" />
  <br />
  <sub><em>Figure 2: Baseline CNN 3D volumetric tensor progression across four Conv-BN-ReLU-MaxPool stages.</em></sub>
  <br /><br />
  <img src="figures/diagrams/arch_mobilenet_3d.png" alt="MobileNetV2 3D Architecture" width="95%" />
  <br />
  <sub><em>Figure 3: MobileNetV2 inverted residual hierarchy with frozen ImageNet stem/mid-stages and top-5 block fine-tuning.</em></sub>
  <br /><br />
  <img src="figures/diagrams/arch_efficientnet_3d.png" alt="EfficientNetV2-S 3D Architecture" width="95%" />
  <br />
  <sub><em>Figure 4: EfficientNetV2-S Fused-MBConv + MBConv+SE pipeline fine-tuning the top two semantic stages.</em></sub>
</div>

---

## Phase 4: Evaluation, Quantitative Comparison & Error Analysis

Measured locally on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`70,270` train / `17,597` val / `33` unseen test images):

| Model | Parameters | Best Epoch | Train Acc | Val Acc | Val Loss | Macro F1 | Unseen Test Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline CNN** | 464,710 | 20 | 99.62% | 99.06% | 0.0332 | 99.06% | **100.00% (33/33)** |
| **MobileNetV2** | 2,561,830 | 18 | 99.89% | 99.36% | 0.0216 | 99.35% | 96.97% (32/33) |
| **EfficientNetV2-S** | 20,515,446 | 17 | **99.94%** | **99.76%** | **0.0125** | **99.75%** | 96.97% (32/33) |

**Key Quantitative Takeaways:**
- **EfficientNetV2-S** achieves the strongest generalization on the `17,597`-image validation set (`99.76%` accuracy, `0.0125` loss, `99.75%` macro F1).
- On the 33 unseen test images, `Baseline CNN` scores `33/33` while `MobileNetV2` and `EfficientNetV2-S` score `32/33`, both misclassifying only `TomatoEarlyBlight1.JPG` (`Tomato___Early_blight` predicted as `Tomato___Late_blight`: MobileNetV2 `87.57%` vs. `11.79%`; EfficientNetV2-S `60.86%` vs. `39.07%`).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="figures/comparison_accuracy_f1.png" alt="Accuracy and Macro F1 Comparison" width="100%" />
      <br />
      <sub><em>Validation Accuracy, Macro F1, and Unseen Test Accuracy</em></sub>
    </td>
    <td width="50%" align="center">
      <img src="figures/comparison_val_loss.png" alt="Validation Loss Comparison" width="100%" />
      <br />
      <sub><em>Validation Cross-Entropy Loss</em></sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="figures/comparison_params.png" alt="Parameter Count Comparison" width="60%" />
      <br />
      <sub><em>Model Parameter Footprint Comparison</em></sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>Training Curves &amp; Confusion Matrices (All 3 Models)</strong></summary>

<br />

<table>
  <tr>
    <th align="center">Model</th>
    <th align="center">Accuracy Curve</th>
    <th align="center">Loss Curve</th>
    <th align="center">38x38 Confusion Matrix</th>
  </tr>
  <tr>
    <td align="center"><strong>Baseline CNN</strong></td>
    <td align="center"><img src="figures/baseline/accuracy.png" alt="Baseline Accuracy" width="100%" /></td>
    <td align="center"><img src="figures/baseline/loss.png" alt="Baseline Loss" width="100%" /></td>
    <td align="center"><img src="figures/baseline/confusion_matrix.png" alt="Baseline Confusion Matrix" width="100%" /></td>
  </tr>
  <tr>
    <td align="center"><strong>MobileNetV2</strong></td>
    <td align="center"><img src="figures/mobilenet/accuracy.png" alt="MobileNetV2 Accuracy" width="100%" /></td>
    <td align="center"><img src="figures/mobilenet/loss.png" alt="MobileNetV2 Loss" width="100%" /></td>
    <td align="center"><img src="figures/mobilenet/confusion_matrix.png" alt="MobileNetV2 Confusion Matrix" width="100%" /></td>
  </tr>
  <tr>
    <td align="center"><strong>EfficientNetV2-S</strong></td>
    <td align="center"><img src="figures/efficientnet/accuracy.png" alt="EfficientNetV2-S Accuracy" width="100%" /></td>
    <td align="center"><img src="figures/efficientnet/loss.png" alt="EfficientNetV2-S Loss" width="100%" /></td>
    <td align="center"><img src="figures/efficientnet/confusion_matrix.png" alt="EfficientNetV2-S Confusion Matrix" width="100%" /></td>
  </tr>
</table>

</details>

---

## Phase 5: Interpretability (Grad-CAM) & Demo Gallery

<div align="center">
  <img src="figures/diagrams/gradcam_mechanism.png" alt="Grad-CAM Attribution Flow" width="95%" />
  <br />
  <sub><em>Figure 5: Single-pass hook-based Grad-CAM computation pairing target activations with class-score gradients.</em></sub>
</div>

<br />

Grad-CAM overlays expose what headline accuracy omits: **MobileNetV2** and **EfficientNetV2-S** anchor attention coherently on necrotic lesions and pustules, whereas **Baseline CNN** exhibits fragmented spot activations accompanied by faint zero-padding border artifacts.

<table>
  <tr>
    <td width="65%" align="center">
      <img src="figures/gradcam_comparison/compare_PotatoEarlyBlight1.png" alt="Grad-CAM Comparison Potato Early Blight" width="100%" />
      <br />
      <sub><em>Potato Early Blight: transfer backbones concentrate on lesions while Baseline CNN shows border artifacts</em></sub>
      <br /><br />
      <img src="figures/gradcam_comparison/compare_AppleCedarRust1.png" alt="Grad-CAM Comparison Apple Cedar Rust" width="100%" />
      <br />
      <sub><em>Apple Cedar Apple Rust: clean rust-spot localization across pretrained architectures</em></sub>
    </td>
    <td width="35%" align="center" valign="middle">
      <img src="figures/inference_PotatoEarlyBlight1_efficientnet.png" alt="CLI Inference Demo Output" width="100%" />
      <br />
      <sub><em>CLI Inference Demo (EfficientNetV2-S, Top-3 Ranked Confidence)</em></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="figures/gradcam_comparison/compare_TomatoYellowCurlVirus1.png" alt="Grad-CAM Comparison Tomato Yellow Leaf Curl Virus" width="100%" />
      <br />
      <sub><em>Tomato Yellow Leaf Curl Virus: broad foliar lamina attention on EfficientNetV2-S and MobileNetV2</em></sub>
    </td>
    <td width="50%" align="center">
      <img src="figures/gradcam_comparison/compare_TomatoEarlyBlight1.png" alt="Grad-CAM Case Study Tomato Early Blight" width="100%" />
      <br />
      <sub><em>Severe Blight Case Study: MobileNetV2 &amp; EfficientNetV2-S confuse Early vs. Late Blight (60.9% vs. 39.1%) while still attending to damaged leaf tissue</em></sub>
    </td>
  </tr>
</table>

---

## Phase 6: Project Structure, Installation & Usage

```text
Plant_Disease_Classification/
|-- app/
|   |-- Home.py                     # Landing page (reads cached reports/*.json)
|   |-- predictor.py                # Cached model loader + single-pass Grad-CAM
|   |-- styles.py                   # Shared Streamlit CSS & HTML components
|   `-- pages/
|       |-- 1_About.py              # EDA, 3D architectures, benchmark & Grad-CAM
|       `-- 2_Demo.py               # Interactive classification + side-by-side Grad-CAM
|-- .streamlit/
|   `-- config.toml                 # Theme + Windows PyTorch watcher optimization
|-- src/
|   |-- __init__.py
|   |-- config.py                   # Root-anchored paths, MODEL_SPECS, CLASS_NAMES
|   |-- data.py                     # Fast C++ JPEG decode, GPU augment, grouped split
|   |-- models.py                   # BaselineCNN, MobileNetV2, EfficientNetV2-S, resume I/O
|   |-- train.py                    # Local CUDA training (AMP, tqdm, EarlyStopping, resume)
|   |-- evaluate.py                 # Validation + test_images evaluation
|   |-- compare_models.py           # Comparison charts & summary JSON
|   |-- gradcam.py                  # PyTorch hook-based Grad-CAM (1-pass + wrapper)
|   |-- gradcam_batch_compare.py    # Batch Grad-CAM across data/test_images/
|   |-- generate_diagrams.py        # 300-DPI 2D/3D architecture & pipeline diagram builder
|   `-- inference.py                # Single-image CLI prediction
|-- tests/
|   `-- test_pipeline.py            # Automated data, model, EarlyStopping, resume & Grad-CAM checks
|-- data/
|   `-- test_images/                # 33 tracked unseen test images
|-- models/                         # Saved .pt checkpoints (git-ignored)
|-- reports/                        # Evaluation JSON metrics
|-- figures/                        # Curves, confusion matrices, diagrams, Grad-CAM grids
|-- pyproject.toml
|-- requirements.txt
`-- requirements-train.txt
```

### Installation

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-train.txt
```

For inference or Streamlit deployment only:

```bash
pip install -r requirements.txt
```

### Commands

```bash
# 1. Train models locally on GPU
python -m src.train --model baseline --split-mode grouped
python -m src.train --model mobilenet --split-mode grouped
python -m src.train --model efficientnet --split-mode grouped

# 2. Evaluate, generate comparison figures, batch Grad-CAM, and diagrams
python -m src.evaluate --model all --split-mode grouped
python -m src.compare_models
python -m src.gradcam_batch_compare
python -m src.generate_diagrams

# 3. Single-image CLI inference
python -m src.inference --image data/test_images/PotatoEarlyBlight1.JPG --model efficientnet --top-k 3 --save

# 4. Launch Streamlit web interface
streamlit run app/Home.py

# 5. Run automated checks
pytest -v
```
