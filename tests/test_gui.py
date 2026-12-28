import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.gui import EdgeDetectionApp
from src.preprocess import ImagePreprocessor


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.app = EdgeDetectionApp()
        self.app.withdraw()

    def tearDown(self):
        app = self.app
        app.update_idletasks()
        for callback in app.tk.call("after", "info"):
            app.tk.call("after", "cancel", callback)
        app.destroy()

    def test_upload_preview_compare_and_change_settings(self):
        app = self.app
        self.assertFalse(hasattr(app, "grayscale_check"))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "gray.png")
            pixels = np.random.default_rng(3).integers(0, 80, (80, 100), dtype=np.uint8)
            cv2.imwrite(path, pixels)
            with patch.object(app, "choose_image", return_value=path):
                app.upload_image()
            app.update_idletasks()
            self.assertEqual(app.image_type.get(), ImagePreprocessor.GRAYSCALE_TYPE)
            for title in app.stage_titles.values():
                self.assertNotIn("skipped", title.cget("text"))
                self.assertNotIn("unchanged", title.cget("text"))
            self.assertEqual(app.stage_titles["blurred"].cget("text"), "Gaussian Blur")
            self.assertNotIn("512", app.prep_note.cget("text"))
            self.assertEqual(set(app.images), set(app.stage_labels))
            with patch("src.controller.cv2.imwrite", return_value=True), patch("src.controller.os.makedirs"):
                app.run_algorithm(compare_all=True)
            self.assertEqual(len(app.results), 3)
            self.assertEqual(list(app.tabs._tab_dict), ["1 · Image Preprocessing", "2 · Edge Detection", "3 · Evaluation"])
            text = app.result_box.get("0.0", "end")
            self.assertIn("Fastest detector", text)
            self.assertIn("not accuracy scores", text)
            self.assertIn("thesis evaluation", text)
            app.image_type.set(ImagePreprocessor.COLOR_TYPE)
            app.settings_changed()
            self.assertFalse(app.results)
            self.assertNotIn("512", app.input_note.cget("text"))

    def test_evaluation_section_rejects_a_wrong_folder(self):
        app = self.app
        self.assertEqual(app.quick_button.cget("state"), "disabled")
        self.assertEqual(app.full_button.cget("state"), "disabled")
        self.assertEqual(app.stop_button.cget("state"), "disabled")
        with tempfile.TemporaryDirectory() as folder:
            app.select_bsds_folder(folder)
        self.assertIsNone(app.bsds_folder)
        self.assertIn("does not contain BSDS500", app.bsds_label.cget("text"))
        self.assertEqual(app.quick_button.cget("state"), "disabled")

    def test_buttons_follow_the_running_state(self):
        app = self.app
        app.bsds_folder = "dataset/BSDS500/data"
        app.evaluation_running = True
        app._set_evaluation_buttons()
        self.assertEqual(app.stop_button.cget("state"), "normal")
        self.assertEqual(app.quick_button.cget("state"), "disabled")
        self.assertEqual(app.compare_all_button.cget("state"), "disabled")
        app.evaluation_running = False
        app._set_evaluation_buttons()
        self.assertEqual(app.stop_button.cget("state"), "disabled")
        self.assertEqual(app.full_button.cget("state"), "normal")
        self.assertEqual(app.compare_all_button.cget("state"), "normal")


if __name__ == "__main__":
    unittest.main()
