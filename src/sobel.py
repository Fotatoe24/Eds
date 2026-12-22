"""
=========================================================
Sobel Edge Detection Module
---------------------------------------------------------
Thesis Title:
Comparative Evaluation of Canny, Sobel, and Prewitt
Edge Detection Algorithms for Low-Light Grayscale Images
=========================================================
"""

import cv2
import time
import numpy as np


class SobelEdgeDetector:

    def __init__(self, kernel_size=3):
        self.kernel_size = kernel_size

    # =====================================================
    # Run Sobel Edge Detection
    # =====================================================

    def detect(self, image):

        if image is None:
            raise ValueError("Input image is empty.")

        start_time = time.perf_counter()

        # Horizontal Gradient
        grad_x = cv2.Sobel(
            image,
            cv2.CV_64F,
            1,
            0,
            ksize=self.kernel_size
        )

        # Vertical Gradient
        grad_y = cv2.Sobel(
            image,
            cv2.CV_64F,
            0,
            1,
            ksize=self.kernel_size
        )

        abs_x = cv2.convertScaleAbs(grad_x)
        abs_y = cv2.convertScaleAbs(grad_y)

        edges = cv2.addWeighted(
            abs_x,
            0.5,
            abs_y,
            0.5,
            0
        )

        runtime = time.perf_counter() - start_time

        return {
            "image": edges,
            "runtime": runtime,
            "algorithm": "Sobel"
        }