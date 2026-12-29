import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.controller import EdgeDetectionController
from src.preprocess import ImagePreprocessor
from src.prewitt import PrewittEdgeDetector


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.gray = np.random.default_rng(4).integers(0, 90, (57, 83), dtype=np.uint8)
        self.color = np.dstack([self.gray, self.gray // 2, self.gray // 3])
        self.processor = ImagePreprocessor()

    def save(self, name, image):
        path = str(Path(self.temp.name) / name)
        self.assertTrue(cv2.imwrite(path, image))
        return path

    def test_grayscale_gets_the_same_steps_and_file_is_unchanged(self):
        path = self.save("gray.png", self.gray)
        original_bytes = Path(path).read_bytes()
        stages = self.processor.preprocess_stages(path, self.processor.GRAYSCALE_TYPE)
        np.testing.assert_array_equal(stages["grayscale"], self.gray)
        np.testing.assert_array_equal(
            stages["equalized"], self.processor.prepare_gray(self.gray))
        self.assertEqual(Path(path).read_bytes(), original_bytes)

    def test_equal_rgb_matches_single_channel_grayscale(self):
        path = self.save("rgb_gray.png", np.dstack([self.gray] * 3))
        np.testing.assert_array_equal(
            self.processor.preprocess(path, self.processor.GRAYSCALE_TYPE),
            self.processor.prepare_gray(self.gray))

    def test_mislabeled_color_is_rejected(self):
        path = self.save("color.png", self.color)
        with self.assertRaisesRegex(ValueError, "contains color"):
            self.processor.preprocess(path, self.processor.GRAYSCALE_TYPE)

    def test_color_pipeline_matches_framework_order(self):
        path = self.save("color.png", self.color)
        stages = self.processor.preprocess_stages(path)
        gray = cv2.cvtColor(self.color, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        np.testing.assert_array_equal(stages["grayscale"], gray)
        np.testing.assert_array_equal(stages["blurred"], blurred)
        np.testing.assert_array_equal(stages["equalized"], cv2.equalizeHist(blurred))

    def test_high_bit_depth_is_not_silently_changed(self):
        path = self.save("16bit.png", self.gray.astype(np.uint16) * 256)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            self.processor.preprocess(path, self.processor.GRAYSCALE_TYPE)

    def test_all_detectors_return_binary_outputs(self):
        path = self.save("gray.png", self.gray)
        controller = EdgeDetectionController()
        with patch("src.controller.cv2.imwrite", return_value=True), patch("src.controller.os.makedirs"):
            results = controller.process_all_algorithms(
                path, image_type=self.processor.GRAYSCALE_TYPE
            )
        self.assertEqual(set(results), {"Canny", "Sobel", "Prewitt"})
        for result in results.values():
            self.assertEqual(result["image"].shape, self.gray.shape)
            self.assertFalse(result["preprocessing_options"]["resize"])
            self.assertGreaterEqual(result["runtime"], 0)
            self.assertGreaterEqual(result["edge_pixels"], 0)
            self.assertLessEqual(result["edge_pixels"], result["pixel_count"])

    def test_prewitt_retains_both_edge_directions(self):
        image = np.zeros((40, 60), dtype=np.uint8)
        image[:, 20:40] = 100
        edges = PrewittEdgeDetector().detect(image)["image"]
        np.testing.assert_array_equal(edges[:, 19:21], edges[:, 39:41])
        self.assertGreater(np.count_nonzero(edges[:, 19:21]), 0)


if __name__ == "__main__":
    unittest.main()
