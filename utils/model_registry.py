import json
import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "selected_models")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.json")
BENCHMARK_PATH = os.path.join(MODELS_DIR, "benchmark_metrics.json")

CLASS_DESCRIPTIONS = {
    "AKIEC": "Actinic Keratoses / Intraepithelial Carcinoma - Precancerous lesion",
    "BCC": "Basal Cell Carcinoma - Common skin cancer",
    "BKL": "Benign Keratosis - Non-cancerous growth",
    "DF": "Dermatofibroma - Benign skin nodule",
    "MEL": "Melanoma - Serious skin cancer",
    "NV": "Melanocytic Nevus - Common mole (benign)",
    "SCC": "Squamous Cell Carcinoma - Skin cancer",
    "VASC": "Vascular Lesion - Blood vessel abnormality",
}


def select_compute_device() -> str:
    """Select optimal accelerator: CUDA GPU -> Apple Silicon MPS -> CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_classes() -> list[str]:
    """Load uppercase class codes from selected_models/classes.json."""
    with open(CLASSES_PATH, "r", encoding="utf-8") as fh:
        classes = json.load(fh)
    return [c.upper() for c in classes]


def load_benchmark_metrics() -> dict:
    """Load audited 1,416-image ISIC held-out test set evaluation metrics."""
    if os.path.exists(BENCHMARK_PATH):
        with open(BENCHMARK_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def get_available_models() -> dict:
    """Return registry of trained PyTorch EfficientNet-B2 checkpoints."""
    classes = load_classes()
    return {
        "EfficientNet-B2 (Combo Balanced)": {
            "framework": "torch",
            "path": os.path.join(MODELS_DIR, "best_model_combo_balanced.pth"),
            "classes": classes,
            "supports_gradcam": True,
        },
        "EfficientNet-B2 (Golden Combo)": {
            "framework": "torch",
            "path": os.path.join(MODELS_DIR, "best_model_golden_combo.pth"),
            "classes": classes,
            "supports_gradcam": True,
        },
        "EfficientNet-B2 (Smart Combo v2)": {
            "framework": "torch",
            "path": os.path.join(MODELS_DIR, "best_model_smart_combo_v2.pth"),
            "classes": classes,
            "supports_gradcam": True,
        },
    }


def get_class_description(class_name: str) -> str:
    return CLASS_DESCRIPTIONS.get(class_name.upper(), "Unknown condition")
