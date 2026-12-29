"""Prewitt edge detector (3 x 3)."""

import time

import cv2
import numpy as np

KERNEL_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
KERNEL_Y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)


class PrewittEdgeDetector:

    # Default for the app, on the edge strength |gx| + |gy|.
    DEFAULT_THRESHOLD = 180

    def detect(self, image, threshold=None):
        """Return a binary edge map."""
        if image is None:
            raise ValueError("Input image is empty.")
        threshold = self.DEFAULT_THRESHOLD if threshold is None else threshold

        start_time = time.perf_counter()
        # Signed 16-bit gradients keep edges in both intensity directions.
        grad_x = cv2.filter2D(image, cv2.CV_16S, KERNEL_X)
        grad_y = cv2.filter2D(image, cv2.CV_16S, KERNEL_Y)
        # Do not cap the gradients at 255: that would hide the strongest
        # vertical and horizontal edges.
        strength = cv2.add(np.abs(grad_x), np.abs(grad_y))
        edges = cv2.compare(strength, threshold, cv2.CMP_GT)
        runtime = time.perf_counter() - start_time

        return {
            "image": edges,
            "runtime": runtime,
            "algorithm": "Prewitt",
            "threshold": threshold,
        }
