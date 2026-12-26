"""Resolve the PlantVillage folder for analysis, training and evaluation."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_PATH = Path(
    os.environ.get("PLANTVILLAGE_DIR", ROOT / "PlantVillageDataset")
).expanduser()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def class_folders_at(root):
    if not root.is_dir():
        raise FileNotFoundError(
            f"Set PLANTVILLAGE_DIR to the dataset folder. Missing directory {root}"
        )
    return sorted(
        (
            d
            for d in root.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name != "eda_outputs"
        ),
        key=lambda d: d.name.casefold(),
    )
