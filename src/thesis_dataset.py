"""BSDS500 images, human edge maps, and low-light simulation."""

from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

# Brightness kept in each low-light version (1.0 = original image).
LIGHT_LEVELS = (0.50, 0.30, 0.15)

# Sensor noise: variance = SHOT_NOISE * pixel + READ_NOISE (8-bit units).
SHOT_NOISE = 0.15
READ_NOISE = 4.0
NOISE_SEED = 2026

EXPECTED_SCENES = 500


def find_scenes(folder):
    """Return (scene_id, image_path, annotation_path) for every scene."""
    root = Path(folder)
    if not root.is_dir():
        raise ValueError("Select the BSDS500 folder.")
    annotations = {}
    for path in root.rglob("*.mat"):
        if path.parent.parent.name == "groundTruth":
            annotations[path.stem] = path
    images = {}
    for path in root.rglob("*.jpg"):
        if path.parent.parent.name == "images":
            images[path.stem] = path
    if not images or not annotations:
        raise ValueError(
            "This folder does not contain BSDS500. Select the folder that holds "
            "'images' and 'groundTruth' (usually BSDS500/data)."
        )
    missing = sorted(set(images) - set(annotations))
    if missing:
        raise ValueError(
            f"{len(missing)} image(s) have no human annotation, for example {missing[0]}."
        )
    return [
        (scene, images[scene], annotations[scene])
        for scene in sorted(images, key=int)
    ]


def load_gray(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read {image_path}.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def load_human_edges(annotation_path):
    """Return one boolean edge map per human annotator."""
    ground_truth = loadmat(str(annotation_path))["groundTruth"][0]
    return [entry["Boundaries"][0, 0].astype(bool) for entry in ground_truth]


def simulate_low_light(gray, level, scene_id):
    """Darken an image and add signal-dependent sensor noise.

    low = level * gray + N(0, SHOT_NOISE * level * gray + READ_NOISE)

    The seed depends on the scene and level, so every run is identical.
    """
    dark = gray.astype(np.float64) * level
    rng = np.random.default_rng([NOISE_SEED, int(scene_id), round(level * 100)])
    noise = rng.standard_normal(gray.shape) * np.sqrt(SHOT_NOISE * dark + READ_NOISE)
    return np.clip(np.rint(dark + noise), 0, 255).astype(np.uint8)
