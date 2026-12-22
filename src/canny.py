"""
=========================================================
Canny Edge Detection Module
---------------------------------------------------------
Thesis Title:
Comparative Evaluation of Canny, Sobel, and Prewitt
Edge Detection Algorithms for Low-Light Grayscale Images
=========================================================
"""

import cv2
import time


class CannyEdgeDetector:

    def __init__(self, threshold1=100, threshold2=200):
        """
        Initialize Canny detector.

        Parameters
        ----------
        threshold1 : int
            Lower threshold.

        threshold2 : int
            Upper threshold.
        """

        self.threshold1 = threshold1
        self.threshold2 = threshold2

    # =====================================================
    # Run Canny Edge Detection
    # =====================================================

    def detect(self, image):

        if image is None:
            raise ValueError("Input image is empty.")

        start_time = time.perf_counter()

        edges = cv2.Canny(
            image,
            self.threshold1,
            self.threshold2
        )

        end_time = time.perf_counter()

        runtime = end_time - start_time

        return {

            "image": edges,

            "runtime": runtime,

            "algorithm": "Canny"

        }