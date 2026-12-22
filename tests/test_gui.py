import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.gui import EdgeDetectionApp
from src.preprocess import ImagePreprocessor


class InterfaceTests(unittest.TestCase):
    def test_upload_preview_compare_and_change_settings(self):
        app = EdgeDetectionApp()
        app.withdraw()
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder) / "gray.png")
                pixels = np.random.default_rng(3).integers(0, 80, (80, 100), dtype=np.uint8)
                cv2.imwrite(path, pixels)
                app.image_type.set(ImagePreprocessor.GRAYSCALE_TYPE)
                app.settings_changed()
                with patch.object(app, "choose_image", return_value=path):
                    app.upload_image()
                app.update_idletasks()
                self.assertIn("skipped", app.stage_titles["blurred"].cget("text"))
                self.assertEqual(set(app.images), set(app.stage_labels))
                with patch("src.controller.cv2.imwrite", return_value=True), patch("src.controller.os.makedirs"):
                    app.run_algorithm(compare_all=True)
                self.assertEqual(len(app.results), 3)
                self.assertEqual(list(app.tabs._tab_dict), ["1 · Image Preprocessing", "2 · Edge Detection", "3 · Evaluation"])
                self.assertIn("Fastest detector", app.result_box.get("0.0", "end"))
                self.assertIn("output-size measurements", app.result_box.get("0.0", "end"))
                app.preprocess_grayscale.set(True)
                app.settings_changed()
                self.assertFalse(app.results)
                self.assertEqual(app.stage_titles["blurred"].cget("text"), "Gaussian Blur")
                self.assertEqual(set(app.images), set(app.stage_labels))
                app.image_type.set(ImagePreprocessor.COLOR_TYPE)
                app.settings_changed()
                self.assertEqual(app.grayscale_check.cget("state"), "disabled")
        finally:
            app.update_idletasks()
            for callback in app.tk.call("after", "info"):
                app.tk.call("after", "cancel", callback)
            app.destroy()

if __name__ == "__main__":
    unittest.main()

