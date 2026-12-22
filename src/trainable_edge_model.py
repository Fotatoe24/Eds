"""Train one pixel classifier per classical edge detector using pseudo-labels.

Each classifier is fit on image pixels. Its target edge maps come from the
corresponding Canny, Sobel, or Prewitt operator, so validation metrics measure
agreement with that operator rather than human ground truth.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.evaluation_metrics import (
    calculate_image_quality_metrics,
    calculate_metrics,
)


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SKIP_DIRECTORIES = {
    ".git", ".idea", ".matplotlib", ".venv", "venv", "__pycache__",
    "node_modules", "output", "reports", "tmp",
}
MODEL_IMAGE_SIZE = 128
DEFAULT_MODELS_PATH = (
    Path(__file__).resolve().parents[1] / "output" / "trained_algorithm_models.npz"
)


def _prepare_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Unable to read image.")
    if image.dtype != np.uint8:
        raise ValueError("Only 8-bit images are supported.")

    if image.ndim == 2:
        gray = image
        is_gray = True
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        color = image[:, :, :3]
        is_gray = (
            (color[:, :, 0] == color[:, :, 1]).all()
            and (color[:, :, 1] == color[:, :, 2]).all()
        )
        gray = color[:, :, 0] if is_gray else cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Only grayscale and three-channel color images are supported.")

    if not is_gray:
        gray = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        gray = cv2.equalizeHist(gray)
    return gray


def _model_input(gray):
    return cv2.resize(
        gray,
        (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )


def _pseudo_edges(gray, detector):
    response = detector.detect(gray)["image"]
    _, binary = cv2.threshold(
        response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    if binary.shape != (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE):
        binary = cv2.resize(
            binary,
            (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST,
        )
    return binary > 0


def _features(gray):
    gray_float = gray.astype(np.float32) / 255.0
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 1020.0
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 1020.0
    magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    return np.stack(
        (gray_float, np.abs(grad_x), np.abs(grad_y), magnitude), axis=-1
    ).reshape(-1, 4).astype(np.float32, copy=False)


class EdgeModelTrainer:
    """Fit separate Canny-, Sobel-, and Prewitt-targeted classifiers."""

    VALIDATION_FRACTION = 0.2
    MAX_SAMPLES_PER_CLASS_PER_IMAGE = 256
    EPOCHS = 20
    BATCH_SIZE = 8192

    @staticmethod
    def _image_paths(folder):
        root = Path(folder)
        if not root.is_dir():
            raise ValueError("Select an existing image dataset folder.")
        paths = []
        for current, directories, filenames in os.walk(root):
            directories[:] = [
                name for name in directories
                if name.casefold() not in SKIP_DIRECTORIES
            ]
            for filename in filenames:
                path = Path(current) / filename
                if path.suffix.lower() in SUPPORTED_IMAGES:
                    paths.append(path)
        return sorted(paths, key=lambda path: str(path).casefold())

    @classmethod
    def _sample_pixels(cls, features, labels, rng):
        positive = np.flatnonzero(labels)
        negative = np.flatnonzero(~labels)
        positive_count = min(len(positive), cls.MAX_SAMPLES_PER_CLASS_PER_IMAGE)
        negative_count = min(len(negative), cls.MAX_SAMPLES_PER_CLASS_PER_IMAGE)
        selected = []
        if positive_count:
            selected.append(rng.choice(positive, positive_count, replace=False))
        if negative_count:
            selected.append(rng.choice(negative, negative_count, replace=False))
        if not selected:
            return None, None
        indices = np.concatenate(selected)
        rng.shuffle(indices)
        return features[indices], labels[indices].astype(np.float32)

    @classmethod
    def _fit(cls, features, labels, algorithm, progress_callback=None):
        rng = np.random.default_rng(73)
        weights = np.zeros(features.shape[1], dtype=np.float32)
        bias = 0.0
        first_w = np.zeros_like(weights)
        second_w = np.zeros_like(weights)
        first_b = 0.0
        second_b = 0.0
        step = 0
        learning_rate = 0.03
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        order = np.arange(len(labels))

        for epoch in range(cls.EPOCHS):
            rng.shuffle(order)
            for start in range(0, len(order), cls.BATCH_SIZE):
                batch_ids = order[start : start + cls.BATCH_SIZE]
                batch_x = features[batch_ids]
                batch_y = labels[batch_ids]
                logits = np.clip(batch_x @ weights + bias, -20.0, 20.0)
                probabilities = 1.0 / (1.0 + np.exp(-logits))
                errors = probabilities - batch_y
                grad_w = (batch_x.T @ errors) / len(batch_ids) + 1e-4 * weights
                grad_b = float(np.mean(errors))

                step += 1
                first_w = beta1 * first_w + (1.0 - beta1) * grad_w
                second_w = beta2 * second_w + (1.0 - beta2) * (grad_w * grad_w)
                first_b = beta1 * first_b + (1.0 - beta1) * grad_b
                second_b = beta2 * second_b + (1.0 - beta2) * (grad_b * grad_b)
                corrected_first_w = first_w / (1.0 - beta1**step)
                corrected_second_w = second_w / (1.0 - beta2**step)
                weights -= learning_rate * corrected_first_w / (
                    np.sqrt(corrected_second_w) + epsilon
                )
                corrected_first_b = first_b / (1.0 - beta1**step)
                corrected_second_b = second_b / (1.0 - beta2**step)
                bias -= learning_rate * corrected_first_b / (
                    np.sqrt(corrected_second_b) + epsilon
                )
            if progress_callback:
                progress_callback(
                    f"Training {algorithm} classifier",
                    epoch + 1,
                    cls.EPOCHS,
                    f"epoch {epoch + 1}/{cls.EPOCHS}",
                )
        return weights, bias

    @staticmethod
    def _predict(gray, weights, bias):
        features = _features(gray)
        logits = np.clip(features @ weights + bias, -20.0, 20.0)
        return (logits >= 0).reshape(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)

    def train(self, folder, model_path=None, progress_callback=None):
        from src.controller import EdgeDetectionController

        paths = self._image_paths(folder)
        if len(paths) < 2:
            raise ValueError("At least two source images are required for a train/validation split.")

        teacher = EdgeDetectionController()
        detectors = teacher.algorithms
        algorithm_names = list(detectors)
        rng = np.random.default_rng(2026)
        shuffled = list(paths)
        rng.shuffle(shuffled)
        validation_count = max(1, int(round(len(shuffled) * self.VALIDATION_FRACTION)))
        validation_paths = shuffled[:validation_count]
        training_paths = shuffled[validation_count:]

        training_features = {name: [] for name in algorithm_names}
        training_labels = {name: [] for name in algorithm_names}
        skipped_images = []
        prepared_training = 0
        for index, path in enumerate(training_paths, start=1):
            try:
                source_gray = _prepare_gray(path)
                model_gray = _model_input(source_gray)
                features = _features(model_gray)
                for name, detector in detectors.items():
                    pseudo_edges = _pseudo_edges(source_gray, detector)
                    sample_x, sample_y = self._sample_pixels(
                        features, pseudo_edges.reshape(-1), rng
                    )
                    if sample_x is not None:
                        training_features[name].append(sample_x)
                        training_labels[name].append(sample_y)
                prepared_training += 1
            except Exception as error:
                skipped_images.append({"image": str(path), "error": str(error)})
            if progress_callback:
                progress_callback(
                    "Preparing training images",
                    index,
                    len(training_paths),
                    path.name,
                )

        validation_data = []
        prepared_validation = 0
        for index, path in enumerate(validation_paths, start=1):
            try:
                source_gray = _prepare_gray(path)
                model_gray = _model_input(source_gray)
                pseudo_targets = {
                    name: _pseudo_edges(source_gray, detector)
                    for name, detector in detectors.items()
                }
                validation_data.append((model_gray, pseudo_targets))
                prepared_validation += 1
            except Exception as error:
                skipped_images.append({"image": str(path), "error": str(error)})
            if progress_callback:
                progress_callback(
                    "Preparing validation images",
                    index,
                    len(validation_paths),
                    path.name,
                )

        if not validation_data or not prepared_training:
            raise ValueError("Could not prepare enough valid images for training and validation.")

        models = {}
        metrics_by_algorithm = {}
        for name in algorithm_names:
            if not training_features[name]:
                raise ValueError(f"No training pixels were prepared for {name}.")
            x_train = np.concatenate(training_features[name], axis=0)
            y_train = np.concatenate(training_labels[name], axis=0)
            weights, bias = self._fit(
                x_train, y_train, name, progress_callback=progress_callback
            )
            models[name] = {"weights": weights, "bias": bias}

            predicted_maps = []
            target_maps = []
            for gray, pseudo_targets in validation_data:
                predicted_maps.append(self._predict(gray, weights, bias))
                target_maps.append(pseudo_targets[name])
            metrics = calculate_metrics(
                np.concatenate([edge.reshape(-1) for edge in predicted_maps]).reshape(1, -1),
                np.concatenate([edge.reshape(-1) for edge in target_maps]).reshape(1, -1),
            )
            quality_metrics = calculate_image_quality_metrics(
                np.stack(predicted_maps), np.stack(target_maps)
            )
            psnr_is_infinite = not np.isfinite(quality_metrics["psnr_db"])
            metrics.update(
                {
                    # JSON has no standard representation for infinity; null plus
                    # this flag records the exact-match case without invalid JSON.
                    "psnr_db": None if psnr_is_infinite else quality_metrics["psnr_db"],
                    "psnr_is_infinite": psnr_is_infinite,
                    "ssim": quality_metrics["ssim"],
                }
            )
            metrics_by_algorithm[name] = metrics

        processed_image_count = prepared_training + prepared_validation
        target_image_count = len(paths)
        save_path = Path(model_path or DEFAULT_MODELS_PATH).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": 4,
            "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_dataset": str(Path(folder).resolve()),
            "supported_image_count": len(paths),
            "processed_image_count": processed_image_count,
            "training_image_count": prepared_training,
            "validation_image_count": prepared_validation,
            "requested_image_target": target_image_count,
            "target_image_count": target_image_count,
            "target_count_met": processed_image_count >= target_image_count,
            "model_type": "three separate logistic-regression pixel classifiers",
            "pseudo_label_sources": {
                "Canny": "fixed Canny output (thresholds 100 and 200)",
                "Sobel": "fixed Sobel output binarized with Otsu thresholding",
                "Prewitt": "fixed Prewitt output binarized with Otsu thresholding",
            },
            "validation_note": "Scores measure agreement and edge-map similarity with each algorithm's generated pseudo-labels, not human ground truth. PSNR is computed across all held-out edge-map pixels; SSIM is averaged per held-out image.",
            "image_size": MODEL_IMAGE_SIZE,
            "features": ["gray intensity", "absolute horizontal gradient", "absolute vertical gradient", "gradient magnitude"],
            "epochs_per_model": self.EPOCHS,
            "validation_fraction": self.VALIDATION_FRACTION,
            "seed": 2026,
            "metrics_by_algorithm": metrics_by_algorithm,
            "skipped_image_count": len(skipped_images),
        }
        model_arrays = {"metadata": np.asarray(json.dumps(metadata, ensure_ascii=False))}
        for name, model in models.items():
            key = name.casefold()
            model_arrays[f"weights_{key}"] = model["weights"]
            model_arrays[f"bias_{key}"] = np.asarray(model["bias"], dtype=np.float32)

        temporary_model_path = save_path.with_name(f"{save_path.stem}.tmp.npz")
        np.savez_compressed(temporary_model_path, **model_arrays)
        temporary_model_path.replace(save_path)
        report_path = save_path.with_name("training_report.json")
        report = {
            **metadata,
            "model_path": str(save_path),
            "report_path": str(report_path),
            "skipped_images": skipped_images,
        }
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return report

