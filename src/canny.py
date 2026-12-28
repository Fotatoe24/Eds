"""Canny edge detector."""

import time

import cv2


class CannyEdgeDetector:

    # Default for the app, on the edge strength |gx| + |gy|.
    DEFAULT_THRESHOLD = 340

    def detect(self, image, threshold=None):
        """Return a binary edge map.

        `threshold` is Canny's high threshold. The low one is half of it.
        """
        if image is None:
            raise ValueError("Input image is empty.")
        threshold = self.DEFAULT_THRESHOLD if threshold is None else threshold

        start_time = time.perf_counter()
        edges = cv2.Canny(image, threshold / 2, threshold)
        runtime = time.perf_counter() - start_time

        return {
            "image": edges,
            "runtime": runtime,
            "algorithm": "Canny",
            "threshold": threshold,
        }
