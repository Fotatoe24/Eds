"""Edge-map scores against human annotations.

Precision and recall follow the idea of the BSDS benchmark: a detected edge
is correct when a human-drawn edge lies within a small distance of it. The
distance is 0.0075 of the image diagonal (about 4 pixels for BSDS500).
"""

import cv2
import numpy as np

TOLERANCE_FRACTION = 0.0075


def _thinning_tables():
    """Lookup tables for the two passes of Zhang-Suen thinning."""
    tables = np.zeros((2, 256), dtype=np.uint8)
    for code in range(256):
        # p2..p9: the eight neighbours, clockwise from the top.
        p = [(code >> bit) & 1 for bit in range(8)]
        count = sum(p)
        changes = sum(p[i] == 0 and p[(i + 1) % 8] == 1 for i in range(8))
        if 2 <= count <= 6 and changes == 1:
            top, right, bottom, left = p[0], p[2], p[4], p[6]
            if top * right * bottom == 0 and right * bottom * left == 0:
                tables[0, code] = 1
            if top * right * left == 0 and top * bottom * left == 0:
                tables[1, code] = 1
    return tables


_TABLES = _thinning_tables()
# Position weights: top=1, top-right=2, right=4, ... clockwise.
_NEIGHBOURS = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)


def thin_edges(edges):
    """Reduce edges to one-pixel lines (Zhang-Suen)."""
    current = (np.asarray(edges) > 0).astype(np.uint8)
    while True:
        removed = 0
        for table in _TABLES:
            code = cv2.filter2D(
                current, cv2.CV_8U, _NEIGHBOURS, borderType=cv2.BORDER_CONSTANT
            )
            remove = cv2.LUT(code, table) & current
            removed += cv2.countNonZero(remove)
            current = current - remove
        if not removed:
            return current > 0


def _near(edges, tolerance):
    """True where an edge lies within `tolerance` pixels."""
    if not edges.any():
        return np.zeros(edges.shape, dtype=bool)
    distance = cv2.distanceTransform(
        (~edges).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    return distance <= tolerance


class HumanReference:
    """The human edge maps of one scene, prepared once and reused."""

    def __init__(self, human_maps):
        if not human_maps:
            raise ValueError("At least one human edge map is required.")
        self.maps = [np.asarray(edge_map) > 0 for edge_map in human_maps]
        height, width = self.maps[0].shape
        self.tolerance = TOLERANCE_FRACTION * float(np.hypot(height, width))
        self.any_human_near = _near(np.logical_or.reduce(self.maps), self.tolerance)
        self.total_human = sum(int(edge_map.sum()) for edge_map in self.maps)
        self._ssim_parts = [_ssim_parts(edge_map) for edge_map in self.maps]

    def _precision_recall_f1(self, edges):
        if edges.shape != self.maps[0].shape:
            raise ValueError("Edge maps must have identical dimensions.")
        detected_count = int(edges.sum())

        # Precision: detected pixels that lie near any annotator's edge.
        correct = int((edges & self.any_human_near).sum())
        precision = correct / detected_count if detected_count else 0.0

        # Recall: human-drawn pixels, over all annotators, that were found.
        detected_near = _near(edges, self.tolerance)
        found = sum(int((edge_map & detected_near).sum()) for edge_map in self.maps)
        recall = found / self.total_human if self.total_human else 0.0

        total = precision + recall
        f1 = 2 * precision * recall / total if total else 0.0
        return precision, recall, f1

    def f1(self, detected):
        """F1-score only. Used when choosing thresholds."""
        return self._precision_recall_f1(thin_edges(detected))[2]

    def score(self, detected):
        """Score one detected edge map. Edges are thinned first."""
        edges = thin_edges(detected)
        precision, recall, f1 = self._precision_recall_f1(edges)

        # PSNR and SSIM: compared with each annotator, then averaged.
        mismatch = [float(np.mean(edges != edge_map)) for edge_map in self.maps]
        psnr = float(np.mean([-10 * np.log10(max(m, 1e-10)) for m in mismatch]))
        own = _ssim_parts(edges)
        ssim = float(np.mean([_ssim(own, parts) for parts in self._ssim_parts]))

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "psnr_db": psnr,
            "ssim": ssim,
            "edge_pixels_thinned": int(edges.sum()),
        }


def _blur(image):
    return cv2.GaussianBlur(image, (11, 11), 1.5)


def _ssim_parts(edges):
    image = edges.astype(np.float32)
    mean = _blur(image)
    # For a 0/1 image, image * image equals image.
    return image, mean, mean - mean * mean


def _ssim(a, b):
    """Gaussian-window SSIM (11 x 11, sigma 1.5) for 0/1 edge maps."""
    image_a, mean_a, var_a = a
    image_b, mean_b, var_b = b
    product = mean_a * mean_b
    covariance = _blur(image_a * image_b) - product
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    top = (2 * product + c1) * (2 * covariance + c2)
    bottom = (mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(top / bottom))
