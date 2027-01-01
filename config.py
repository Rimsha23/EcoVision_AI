"""All project settings in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_YAML = BASE_DIR / "dataset" / "data.yaml"

PRETRAINED_MODEL = MODELS_DIR / "yolo11n.pt"  # downloaded on first use
CUSTOM_MODEL = MODELS_DIR / "best.pt"         # created by train.py

CATEGORIES = ["Plastic", "Paper", "Cardboard", "Glass", "Metal", "Trash"]

# Box colours in BGR order (OpenCV does not use RGB)
COLORS = {
    "Plastic": (200, 110, 20), "Paper": (60, 140, 40), "Cardboard": (30, 90, 160),
    "Glass": (150, 140, 0), "Metal": (110, 100, 100), "Trash": (50, 50, 200),
}

# DEMO MODE ONLY. The pre-trained model knows 80 everyday objects (COCO), not
# materials. These are rough guesses: a "bottle" may really be glass or metal.
DEMO_MAPPING = {
    "bottle": "Plastic", "cup": "Paper", "book": "Paper", "wine glass": "Glass",
    "vase": "Glass", "fork": "Metal", "knife": "Metal", "spoon": "Metal",
    "banana": "Trash", "apple": "Trash", "orange": "Trash", "sandwich": "Trash",
}
