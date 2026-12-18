"""Shared helpers for the gastric-disease-detection project.

Dataset: Kvasir v2 (8 classes) extracted under data/Kvasir/<class>/*.jpg
Split: stratified 70/15/15, seed 42. Images resized to 128x128.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "Kvasir"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = RESULTS_DIR / "figures"

IMAGE_SIZE = 128
SEED = 42

# ImageNet normalisation (used by the frozen pretrained backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_classes(data_dir=DATA_DIR):
    """Class names = sub-directories of the dataset folder, sorted."""
    return sorted(d for d in os.listdir(data_dir)
                  if (Path(data_dir) / d).is_dir())


def load_file_list(data_dir=DATA_DIR):
    """Return list of (filepath, label_index) and the class list."""
    classes = get_classes(data_dir)
    idx = {c: i for i, c in enumerate(classes)}
    files = []
    for cls in classes:
        for p in sorted((Path(data_dir) / cls).glob("*.jpg")):
            files.append((str(p), idx[cls]))
    return files, classes


def stratified_split(files, seed=SEED, train_frac=0.70, val_frac=0.15):
    """Stratified split into train/val/test (70/15/15 by default)."""
    rng = random.Random(seed)
    by_label = {}
    for f, y in files:
        by_label.setdefault(y, []).append((f, y))
    train, val, test = [], [], []
    for y in sorted(by_label):
        items = by_label[y][:]
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        train += items[:n_train]
        val += items[n_train:n_train + n_val]
        test += items[n_train + n_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def load_image(path, size=IMAGE_SIZE):
    """Load an image as a float32 RGB array in [0, 1], resized to size."""
    img = Image.open(path).convert("RGB").resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0
