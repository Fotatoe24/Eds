"""Sobel edge detector (3 x 3)."""

import time

import cv2
import numpy as np


class SobelEdgeDetector:

    # Default for the app, on the edge strength |gx| + |gy|.
    DEFAULT_THRESHOLD = 260

    def detect(self, image, threshold=None):
        """Return a binary edge map."""
        if image is None:
            raise ValueError("Input image is empty.")
        threshold = self.DEFAULT_THRESHOLD if threshold is None else threshold

        start_time = time.perf_counter()
        # Signed 16-bit gradients keep edges in both intensity directions.
        grad_x = cv2.Sobel(image, cv2.CV_16S, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_16S, 0, 1, ksize=3)
        # Do not cap the gradients at 255: that would hide the strongest
        # vertical and horizontal edges.
        strength = cv2.add(np.abs(grad_x), np.abs(grad_y))
        edges = cv2.compare(strength, threshold, cv2.CMP_GT)
        runtime = time.perf_counter() - start_time

        return {
            "image": edges,
            "runtime": runtime,
            "algorithm": "Sobel",
            "threshold": threshold,
        }
