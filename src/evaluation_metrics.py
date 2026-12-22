"""Binary classification metrics for edge-map evaluation."""

import cv2
import numpy as np


def calculate_metrics(predicted_edges, target_edges):
    """Compute exact-pixel accuracy, precision, recall, F1, and IoU."""
    predicted = np.asarray(predicted_edges) > 0
    target = np.asarray(target_edges) > 0
    if predicted.ndim != 2 or target.ndim != 2:
        raise ValueError("Edge maps must be two-dimensional.")
    if predicted.shape != target.shape:
        raise ValueError("Edge maps must have identical dimensions.")

    true_positive = int(np.count_nonzero(predicted & target))
    false_positive = int(np.count_nonzero(predicted & ~target))
    false_negative = int(np.count_nonzero(~predicted & target))
    true_negative = int(np.count_nonzero(~predicted & ~target))

    predicted_count = true_positive + false_positive
    target_count = true_positive + false_negative
    precision = _ratio(true_positive, predicted_count)
    recall = _ratio(true_positive, target_count)
    if predicted_count == 0 and target_count > 0:
        precision = 0.0
    if target_count == 0 and predicted_count > 0:
        recall = 0.0

    f1_denominator = precision + recall
    f1_score = (
        2 * precision * recall / f1_denominator if f1_denominator else 0.0
    )
    union = true_positive + false_positive + false_negative
    iou = _ratio(true_positive, union)
    total = true_positive + false_positive + false_negative + true_negative

    return {
        "accuracy": _ratio(true_positive + true_negative, total),
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "iou": iou,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def calculate_image_quality_metrics(predicted_edges, target_edges):
    """Compute PSNR and mean per-image SSIM for binary edge-map pairs.

    Inputs may be one 2D edge map or a stack of maps with shape (N, H, W).
    Maps are interpreted as binary and compared at an 8-bit intensity range.
    """
    predicted = np.asarray(predicted_edges) > 0
    target = np.asarray(target_edges) > 0
    if predicted.ndim == 2:
        predicted = predicted[np.newaxis, ...]
    if target.ndim == 2:
        target = target[np.newaxis, ...]
    if predicted.ndim != 3 or target.ndim != 3:
        raise ValueError("Edge maps must be two-dimensional or a stack of maps.")
    if predicted.shape != target.shape:
        raise ValueError("Predicted and target edge maps must have identical dimensions.")
    if predicted.shape[0] == 0 or min(predicted.shape[1:]) < 3:
        raise ValueError("Edge maps must contain at least 3 rows and 3 columns.")

    predicted_8bit = predicted.astype(np.float64) * 255.0
    target_8bit = target.astype(np.float64) * 255.0
    mse = float(np.mean((predicted_8bit - target_8bit) ** 2))
    psnr_db = float("inf") if mse == 0.0 else 10.0 * np.log10((255.0 ** 2) / mse)

    window_size = min(11, *predicted.shape[1:])
    if window_size % 2 == 0:
        window_size -= 1
    ssim_values = [
        _ssim_8bit(predicted_image, target_image, window_size)
        for predicted_image, target_image in zip(predicted_8bit, target_8bit)
    ]
    return {"psnr_db": float(psnr_db), "ssim": float(np.mean(ssim_values))}


def _ssim_8bit(image_a, image_b, window_size):
    """Return the standard Gaussian-window SSIM mean for two 8-bit maps."""
    sigma = 1.5
    mu_a = cv2.GaussianBlur(image_a, (window_size, window_size), sigma)
    mu_b = cv2.GaussianBlur(image_b, (window_size, window_size), sigma)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = (
        cv2.GaussianBlur(image_a * image_a, (window_size, window_size), sigma)
        - mu_a_sq
    )
    sigma_b_sq = (
        cv2.GaussianBlur(image_b * image_b, (window_size, window_size), sigma)
        - mu_b_sq
    )
    sigma_ab = (
        cv2.GaussianBlur(image_a * image_b, (window_size, window_size), sigma)
        - mu_ab
    )

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    return float(np.mean(numerator / denominator))


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 1.0

