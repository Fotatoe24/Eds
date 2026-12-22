"""
=========================================================
Prewitt Edge Detection Module
---------------------------------------------------------
Thesis Title:
Comparative Evaluation of Canny, Sobel, and Prewitt
Edge Detection Algorithms for Low-Light Grayscale Images
=========================================================
"""

import cv2
import numpy as np
import time


class PrewittEdgeDetector:

    def __init__(self):
        pass

    def detect(self, image):

        if image is None:
            raise ValueError("Input image is empty.")

        start_time = time.perf_counter()

        # Prewitt kernels
        kernel_x = np.array([
            [-1, 0, 1],
            [-1, 0, 1],
            [-1, 0, 1]
        ], dtype=np.float32)

        kernel_y = np.array([
            [1, 1, 1],
            [0, 0, 0],
            [-1, -1, -1]
        ], dtype=np.float32)

        # Apply filters
        # Signed gradients retain edges in both intensity directions.
        grad_x = cv2.filter2D(image, cv2.CV_32F, kernel_x)
        grad_y = cv2.filter2D(image, cv2.CV_32F, kernel_y)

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
            "algorithm": "Prewitt"
        }
