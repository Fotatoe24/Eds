import unittest

import cv2
import numpy as np

from src.canny import CannyEdgeDetector
from src.evaluation_metrics import HumanReference, thin_edges
from src.prewitt import PrewittEdgeDetector
from src.sobel import SobelEdgeDetector
from src.thesis_dataset import LIGHT_LEVELS, simulate_low_light
from src.thesis_evaluation import THRESHOLD_GRID, choose_thresholds


def line_map(column):
    edges = np.zeros((321, 481), dtype=bool)
    edges[20:300, column] = True
    return edges


class ScoringTests(unittest.TestCase):

    def test_identical_edges_score_one(self):
        scores = HumanReference([line_map(200)]).score(line_map(200))
        for key in ("precision", "recall", "f1_score"):
            self.assertAlmostEqual(scores[key], 1.0, places=2)
        self.assertGreater(scores["ssim"], 0.98)

    def test_small_shift_is_accepted_and_large_shift_is_not(self):
        reference = HumanReference([line_map(200)])
        self.assertGreater(reference.score(line_map(204))["f1_score"], 0.99)
        self.assertEqual(reference.score(line_map(206))["f1_score"], 0.0)

    def test_empty_output_scores_zero(self):
        scores = HumanReference([line_map(200)]).score(np.zeros((321, 481)))
        self.assertEqual(scores["precision"], 0.0)
        self.assertEqual(scores["recall"], 0.0)
        self.assertEqual(scores["f1_score"], 0.0)

    def test_recall_counts_every_annotator(self):
        reference = HumanReference([line_map(100), line_map(300)])
        scores = reference.score(line_map(100))
        self.assertGreater(scores["precision"], 0.99)
        self.assertAlmostEqual(scores["recall"], 0.5, places=2)

    def test_thick_line_is_thinned(self):
        thick = np.zeros((60, 60), np.uint8)
        thick[10:50, 28:33] = 255
        thin = thin_edges(thick)
        self.assertLessEqual(thin[20:40].sum(axis=1).max(), 1)
        self.assertTrue(thin.any())


class SimulationTests(unittest.TestCase):

    def test_low_light_is_repeatable_and_darker(self):
        gray = np.full((100, 100), 160, np.uint8)
        means = []
        for level in LIGHT_LEVELS:
            first = simulate_low_light(gray, level, "1001")
            np.testing.assert_array_equal(first, simulate_low_light(gray, level, "1001"))
            self.assertAlmostEqual(first.mean(), 160 * level, delta=1)
            means.append(first.mean())
        self.assertEqual(means, sorted(means, reverse=True))


class DetectorTests(unittest.TestCase):

    def test_detectors_find_a_step_and_return_binary_maps(self):
        image = np.zeros((80, 80), np.uint8)
        image[:, 40:] = 255
        for detector in (CannyEdgeDetector(), SobelEdgeDetector(), PrewittEdgeDetector()):
            edges = detector.detect(image)["image"]
            self.assertEqual(set(np.unique(edges)), {0, 255})
            self.assertGreater(cv2.countNonZero(edges[:, 36:44]), 60)


class ThresholdTests(unittest.TestCase):

    def test_each_half_uses_the_other_halfs_best_threshold(self):
        sweep = np.zeros((10, 3, len(THRESHOLD_GRID)))
        sweep[0::2, :, 2] = 1.0  # best for even-indexed scenes
        sweep[1::2, :, 7] = 1.0  # best for odd-indexed scenes
        even, odd = choose_thresholds(sweep)
        self.assertEqual(set(even.values()), {THRESHOLD_GRID[7]})
        self.assertEqual(set(odd.values()), {THRESHOLD_GRID[2]})


if __name__ == "__main__":
    unittest.main()
