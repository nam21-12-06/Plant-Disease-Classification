"""Shared configuration, paths, model specifications, and class mappings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATASET_DIR = DATA_DIR / "New Plant Diseases Dataset(Augmented)"
TRAIN_DIR = RAW_DATASET_DIR / "train"
VALID_DIR = RAW_DATASET_DIR / "valid"
TEST_IMAGES_DIR = DATA_DIR / "test_images"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = ROOT_DIR / "figures"

IMG_SIZE: tuple[int, int] = (256, 256)
NUM_CLASSES: int = 38
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_NUM_WORKERS: int = 2
DEFAULT_SEED: int = 42

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
BASELINE_MEAN: tuple[float, float, float] = (0.0, 0.0, 0.0)
BASELINE_STD: tuple[float, float, float] = (1.0, 1.0, 1.0)

CLASS_NAMES: list[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

TEST_PREFIX_TO_CLASS: dict[str, str] = {
    "AppleCedarRust": "Apple___Cedar_apple_rust",
    "AppleScab": "Apple___Apple_scab",
    "CornCommonRust": "Corn_(maize)___Common_rust_",
    "PotatoEarlyBlight": "Potato___Early_blight",
    "PotatoHealthy": "Potato___healthy",
    "TomatoEarlyBlight": "Tomato___Early_blight",
    "TomatoHealthy": "Tomato___healthy",
    "TomatoYellowCurlVirus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and preprocessing specification for a supported architecture."""

    key: str
    display_name: str
    checkpoint_name: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    is_pretrained: bool
    default_batch_size: int = DEFAULT_BATCH_SIZE
    download_url: str | None = None

    @property
    def checkpoint_path(self) -> Path:
        return MODELS_DIR / self.checkpoint_name

    @property
    def metrics_path(self) -> Path:
        return REPORTS_DIR / f"{self.key}_metrics.json"

    @property
    def figures_dir(self) -> Path:
        return FIGURES_DIR / self.key


MODEL_SPECS: dict[str, ModelSpec] = {
    "baseline": ModelSpec(
        key="baseline",
        display_name="Baseline CNN",
        checkpoint_name="baseline_cnn.pt",
        mean=BASELINE_MEAN,
        std=BASELINE_STD,
        is_pretrained=False,
        default_batch_size=64,
        download_url=None,
    ),
    "mobilenet": ModelSpec(
        key="mobilenet",
        display_name="MobileNetV2",
        checkpoint_name="mobilenetv2.pt",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        is_pretrained=True,
        default_batch_size=64,
        download_url=None,
    ),
    "efficientnet": ModelSpec(
        key="efficientnet",
        display_name="EfficientNetV2-S",
        checkpoint_name="efficientnetv2_s.pt",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        is_pretrained=True,
        default_batch_size=32,
        download_url=None,
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    """Return the ModelSpec for a valid key, raising ValueError otherwise."""
    if model_key not in MODEL_SPECS:
        valid = ", ".join(MODEL_SPECS.keys())
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {valid}")
    return MODEL_SPECS[model_key]


def format_class_name(raw_name: str) -> str:
    """Convert raw dataset class identifier into readable label."""
    return raw_name.replace("___", " - ").replace("_", " ").strip()


def infer_test_image_label(filename: str | Path) -> str:
    """Map a filename in data/test_images/ to its canonical dataset class name."""
    stem = Path(filename).stem
    prefix = re.sub(r"\d+$", "", stem)
    if prefix not in TEST_PREFIX_TO_CLASS:
        raise ValueError(f"Unrecognized test image filename prefix: '{filename}'")
    return TEST_PREFIX_TO_CLASS[prefix]
