import os

import cv2
import numpy as np

from src.preprocess import ImagePreprocessor
from src.canny import CannyEdgeDetector
from src.sobel import SobelEdgeDetector
from src.prewitt import PrewittEdgeDetector


class EdgeDetectionController:
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.algorithms = {
            "Canny": CannyEdgeDetector(),
            "Sobel": SobelEdgeDetector(),
            "Prewitt": PrewittEdgeDetector(),
        }

    def process_image(
        self,
        image_path,
        algorithm,
        image_type=ImagePreprocessor.COLOR_TYPE,
        preprocessing_options=None,
        output_dir="output",
        save_output=True,
    ):
        if algorithm not in self.algorithms:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        processed = self.preprocessor.preprocess(
            image_path, image_type=image_type, options=preprocessing_options
        )
        detector_result = self.algorithms[algorithm].detect(processed)
        _, edge_image = cv2.threshold(
            detector_result["image"], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        pixel_count = int(edge_image.size)
        edge_pixels = int(np.count_nonzero(edge_image))
        save_path = None

        if save_output:
            os.makedirs(output_dir, exist_ok=True)
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            save_path = os.path.join(output_dir, f"{image_name}_{algorithm}.png")
            if not cv2.imwrite(save_path, edge_image):
                raise OSError(f"Unable to save detected edge map: {save_path}")

        return {
            "algorithm": algorithm,
            "image_type": image_type,
            "preprocessing_options": self.preprocessor.effective_options(
                image_type, preprocessing_options
            ),
            "runtime": detector_result["runtime"],
            "edge_pixels": edge_pixels,
            "pixel_count": pixel_count,
            "edge_density": edge_pixels / pixel_count if pixel_count else 0.0,
            "image": edge_image,
            "save_path": save_path,
        }

    def process_all_algorithms(
        self,
        image_path,
        image_type=ImagePreprocessor.COLOR_TYPE,
        preprocessing_options=None,
        output_dir="output",
        save_output=True,
    ):
        return {
            algorithm: self.process_image(
                image_path,
                algorithm,
                image_type=image_type,
                preprocessing_options=preprocessing_options,
                output_dir=output_dir,
                save_output=save_output,
            )
            for algorithm in self.algorithms
        }
