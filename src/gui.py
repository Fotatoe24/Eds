import os
import json
import queue
import threading
from pathlib import Path

import customtkinter as ctk
from tkinter import filedialog
import cv2
from PIL import Image

from src.controller import EdgeDetectionController
from src.dataset_benchmark import DatasetBenchmark
from src.preprocess import ImagePreprocessor
from src.trainable_edge_model import DEFAULT_MODELS_PATH, EdgeModelTrainer


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

APP_BACKGROUND = "#0B1220"
SURFACE = "#121E30"
SURFACE_ALT = "#19283D"
BORDER = "#33465F"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#B6C4D8"
ACCENT_TEXT = "#93C5FD"
ACCENT = "#2563EB"
ACCENT_HOVER = "#1D4ED8"
STATUS_BACKGROUND = "#172A43"
STATUS_TEXT = "#BFDBFE"


class EdgeDetectionApp(ctk.CTk):
    """Compare edge detectors, train a model, and benchmark image folders."""

    def __init__(self):
        super().__init__()
        self.title("Low-Light Edge Detection")
        self.geometry("1320x900")
        self.minsize(1080, 760)
        self.configure(fg_color=APP_BACKGROUND)
        self.controller = EdgeDetectionController()
        self.image_path = None
        self.images = {}
        self.results = {}
        self.dataset_folder = None
        self.dataset_running = False
        self.dataset_queue = queue.Queue()
        self.training_running = False
        self.training_queue = queue.Queue()
        self.algorithm = ctk.StringVar(value="Canny")
        self.image_type = ctk.StringVar(value=ImagePreprocessor.COLOR_TYPE)
        self.preprocess_grayscale = ctk.BooleanVar(value=False)
        self.empty_image = ctk.CTkImage(
            Image.new("RGBA", (1, 1), (0, 0, 0, 0)), size=(1, 1)
        )
        self._build_interface()
        self.settings_changed()
        self._load_saved_training_report()
        self.after(0, self._maximize_window)

    def _maximize_window(self):
        self.update_idletasks()
        self.state("zoomed")

    def _build_interface(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(16, 6))
        ctk.CTkLabel(
            header,
            text="LOW-LIGHT EDGE DETECTION",
            font=("Segoe UI", 25, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text="Preprocess images · Compare Canny, Sobel, and Prewitt",
            font=("Segoe UI", 13),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=(2, 0))

        controls = ctk.CTkFrame(
            self,
            fg_color=SURFACE,
            border_color=BORDER,
            border_width=1,
            corner_radius=12,
        )
        controls.pack(fill="x", padx=24, pady=(8, 10))
        ctk.CTkLabel(
            controls,
            text="1  IMAGE INPUT",
            font=("Segoe UI", 12, "bold"),
            text_color=ACCENT_TEXT,
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 2))
        ctk.CTkLabel(controls, text="Image type (auto-detected)").grid(
            row=1, column=0, padx=14, pady=(3, 10), sticky="w"
        )
        ctk.CTkOptionMenu(
            controls,
            variable=self.image_type,
            width=300,
            values=[
                ImagePreprocessor.COLOR_TYPE,
                ImagePreprocessor.GRAYSCALE_TYPE,
            ],
            command=self.settings_changed,
        ).grid(row=1, column=1, padx=8, pady=(3, 10), sticky="w")
        ctk.CTkButton(
            controls, text="Choose image", command=self.upload_image, width=145, height=36
        ).grid(row=1, column=2, padx=8, pady=(3, 10), sticky="w")
        self.file_label = ctk.CTkLabel(
            controls, text="No image selected", anchor="w", text_color=TEXT_MUTED
        )
        self.file_label.grid(
            row=1, column=3, sticky="ew", padx=(8, 14), pady=(3, 10)
        )
        self.grayscale_check = ctk.CTkCheckBox(
            controls,
            text="Apply standard preprocessing to grayscale input",
            variable=self.preprocess_grayscale,
            command=self.settings_changed,
            state="disabled",
        )
        self.grayscale_check.grid(
            row=2, column=0, columnspan=2, sticky="w", padx=14, pady=(0, 6)
        )
        self.input_note = ctk.CTkLabel(
            controls,
            text="",
            anchor="w",
            wraplength=1100,
            justify="left",
            text_color=TEXT_MUTED,
        )
        self.input_note.grid(
            row=3, column=0, columnspan=4, sticky="w", padx=14, pady=(0, 10)
        )
        controls.grid_columnconfigure(3, weight=1)

        self.tabs = ctk.CTkTabview(
            self,
            fg_color=SURFACE,
            segmented_button_fg_color=SURFACE_ALT,
            segmented_button_selected_color=ACCENT,
            segmented_button_selected_hover_color=ACCENT_HOVER,
            segmented_button_unselected_color=SURFACE_ALT,
            segmented_button_unselected_hover_color=BORDER,
            text_color=TEXT_PRIMARY,
        )
        self.tabs.pack(fill="both", expand=True, padx=24, pady=(0, 8))
        prep_tab = self.tabs.add("1 · Image Preprocessing")
        edge_tab = self.tabs.add("2 · Edge Detection")
        evaluation_tab = self.tabs.add("3 · Evaluation")
        self._build_preprocessing_panel(prep_tab)
        self._build_edge_panel(edge_tab)
        self._build_evaluation_panel(evaluation_tab)

        self.status = ctk.CTkLabel(
            self,
            text="READY  ·  Choose an image to begin",
            anchor="w",
            fg_color=STATUS_BACKGROUND,
            text_color=STATUS_TEXT,
            corner_radius=8,
            font=("Segoe UI", 12, "bold"),
        )
        self.status.pack(fill="x", padx=24, pady=(0, 10), ipady=6)

    def _build_preprocessing_panel(self, parent):
        self.stage_labels = {}
        self.stage_titles = {}
        for column, (key, title) in enumerate(
            [
                ("original", "Original Low-Light Image"),
                ("grayscale", "Grayscale Image"),
                ("blurred", "Gaussian Blur"),
                ("equalized", "Histogram Equalization"),
            ]
        ):
            parent.grid_columnconfigure(column, weight=1, uniform="stages")
            frame = ctk.CTkFrame(parent)
            frame.grid(row=0, column=column, sticky="nsew", padx=4, pady=10)
            heading = ctk.CTkLabel(
                frame, text=title, font=("Arial", 15, "bold"), wraplength=220
            )
            heading.pack(pady=12)
            label = ctk.CTkLabel(frame, text="Upload an image", height=240)
            label.pack(padx=4, pady=8)
            self.stage_titles[key] = heading
            self.stage_labels[key] = label
        self.prep_note = ctk.CTkLabel(
            parent, text="", wraplength=980, justify="left"
        )
        self.prep_note.grid(
            row=1, column=0, columnspan=4, sticky="w", padx=10, pady=15
        )

    def _build_edge_panel(self, parent):
        edge_controls = ctk.CTkFrame(parent, fg_color="transparent")
        edge_controls.grid(
            row=0, column=0, columnspan=3, sticky="ew", padx=10, pady=(10, 0)
        )
        ctk.CTkLabel(
            edge_controls,
            text="2  DETECTOR COMPARISON",
            font=("Segoe UI", 12, "bold"),
            text_color=ACCENT_TEXT,
        ).pack(side="left", padx=(4, 14))
        ctk.CTkLabel(edge_controls, text="Algorithm").pack(side="left", padx=(0, 6))
        ctk.CTkOptionMenu(
            edge_controls,
            variable=self.algorithm,
            values=list(self.controller.algorithms),
            width=130,
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            edge_controls, text="Run selected", command=self.run_algorithm, width=130
        ).pack(side="left", padx=6)
        ctk.CTkButton(
            edge_controls,
            text="Compare all algorithms",
            command=lambda: self.run_algorithm(compare_all=True),
            width=160,
        ).pack(side="left", padx=6)
        parent.grid_rowconfigure(1, weight=1)
        self.edge_labels = {}
        for column, name in enumerate(self.controller.algorithms):
            parent.grid_columnconfigure(column, weight=1, uniform="edges")
            frame = ctk.CTkFrame(parent)
            frame.grid(row=1, column=column, sticky="nsew", padx=5, pady=10)
            ctk.CTkLabel(
                frame, text=name, font=("Segoe UI", 18, "bold")
            ).pack(pady=(12, 4))
            ctk.CTkLabel(
                frame,
                text="Binary edge map",
                font=("Segoe UI", 11),
                text_color=TEXT_MUTED,
            ).pack(pady=(0, 6))
            label = ctk.CTkLabel(
                frame, text="Run an algorithm to see its output", height=250
            )
            label.pack(padx=5, pady=8)
            self.edge_labels[name] = label
        self.edge_note = ctk.CTkLabel(
            parent,
            text="Canny, Sobel, and Prewitt return binary edge maps for visual comparison.",
            text_color=TEXT_MUTED,
        )
        self.edge_note.grid(row=2, column=0, columnspan=3, pady=(0, 10))

    def _build_evaluation_panel(self, parent):
        training_frame = ctk.CTkFrame(
            parent, fg_color=SURFACE_ALT, border_color=BORDER, border_width=1
        )
        training_frame.pack(fill="x", padx=10, pady=(10, 6))
        ctk.CTkLabel(
            training_frame,
            text="MODEL TRAINING & EVALUATION",
            font=("Segoe UI", 14, "bold"),
            text_color=ACCENT_TEXT,
        ).pack(anchor="w", padx=12, pady=(9, 2))
        ctk.CTkLabel(
            training_frame,
            text="Train one pixel classifier for each of Canny, Sobel, and Prewitt. Validation metrics compare each classifier with its matching operator-generated pseudo-labels, not human ground truth.",
            text_color=TEXT_MUTED,
            anchor="w",
            justify="left",
            wraplength=1000,
        ).pack(anchor="w", padx=12, pady=(0, 6))

        row = ctk.CTkFrame(training_frame, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=(0, 8))
        ctk.CTkButton(
            row, text="Choose dataset folder", command=self.choose_dataset_folder, width=170
        ).pack(side="left", padx=4)
        self.dataset_label = ctk.CTkLabel(
            row, text="No folder selected", anchor="w", text_color=TEXT_MUTED
        )
        self.dataset_label.pack(side="left", fill="x", expand=True, padx=8)
        self.train_model_button = ctk.CTkButton(
            row, text="Train all 3 + evaluate", command=self.train_model, width=190
        )
        self.train_model_button.pack(side="right", padx=4)

        dataset_frame = ctk.CTkFrame(
            parent, fg_color=SURFACE, border_color=BORDER, border_width=1
        )
        dataset_frame.pack(fill="x", padx=10, pady=6)
        ctk.CTkLabel(
            dataset_frame,
            text="DATASET BENCHMARK",
            font=("Segoe UI", 14, "bold"),
            text_color=ACCENT_TEXT,
        ).pack(anchor="w", padx=12, pady=(9, 2))
        ctk.CTkLabel(
            dataset_frame,
            text="The benchmark processes every supported image in the selected folder. Its image target is the folder's supported-image count; both project datasets total 1,500 images (974 colored + 526 grayscale).",
            text_color=TEXT_MUTED,
            anchor="w",
            justify="left",
            wraplength=1000,
        ).pack(anchor="w", padx=12, pady=(0, 5))
        benchmark_row = ctk.CTkFrame(dataset_frame, fg_color="transparent")
        benchmark_row.pack(fill="x", padx=8, pady=(0, 8))
        self.dataset_run_button = ctk.CTkButton(
            benchmark_row, text="Run dataset benchmark", command=self.run_dataset_benchmark, width=190
        )
        self.dataset_run_button.pack(side="left", padx=4)

        self.result_box = ctk.CTkTextbox(
            parent,
            font=("Consolas", 13),
            wrap="word",
            fg_color=SURFACE,
            text_color=TEXT_PRIMARY,
            border_color=BORDER,
            border_width=1,
        )
        self.result_box.pack(fill="both", expand=True, padx=10, pady=(6, 10))
        self.set_text(
            "Select a dataset folder and train the Canny, Sobel, and Prewitt classifiers to see held-out validation metrics.\n\n"
            "Each classifier is evaluated against pseudo-labels generated by its matching operator."
        )

    def _load_saved_training_report(self):
        report_path = DEFAULT_MODELS_PATH.with_name("training_report.json")
        if not DEFAULT_MODELS_PATH.is_file() or not report_path.is_file():
            return
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not all(
            name in report.get("metrics_by_algorithm", {})
            for name in ("Canny", "Sobel", "Prewitt")
        ):
            return
        self._show_training_report(report)
        self.status.configure(text="READY  ·  Prior classifier training report loaded")

    def _show_training_report(self, result):
        target_image_count = result.get(
            "target_image_count", result["supported_image_count"]
        )
        target_count_met = result["processed_image_count"] >= target_image_count
        target_status = (
            "met"
            if target_count_met
            else f"NOT MET — {result['processed_image_count']} / {target_image_count} valid images used"
        )
        lines = [
            "TRAINED CLASSIFIERS EVALUATION",
            "",
            f"Source images found: {result['supported_image_count']}; used: {result['processed_image_count']}",
            f"Model type: {result['model_type']}",
            f"Training images: {result['training_image_count']}",
            f"Held-out validation images: {result['validation_image_count']}",
            f"Selected-folder image target ({target_image_count}): {target_status}",
            "Each classifier is trained on pseudo-labels from its matching Canny, Sobel, or Prewitt operator.",
        ]
        if result["skipped_image_count"]:
            lines.append(f"Images skipped due to read/format errors: {result['skipped_image_count']}")
        lines.extend([
            "",
            "HELD-OUT VALIDATION — COMPARISON WITH EACH OPERATOR'S PSEUDO-LABELS",
            "Accuracy can look high because most pixels are background; compare F1-Score and IoU as well.",
            "PSNR and SSIM compare each predicted edge map with its matching pseudo-label.",
            f"{'Classifier':<18} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'IoU':<12} {'PSNR dB':<12} {'SSIM':<10}",
            "-" * 105,
        ])
        has_quality_metrics = all(
            "psnr_db" in result["metrics_by_algorithm"][name]
            and "ssim" in result["metrics_by_algorithm"][name]
            for name in ("Canny", "Sobel", "Prewitt")
        )
        if not has_quality_metrics:
            lines.append(
                "PSNR and SSIM are unavailable in this older report. Run training and evaluation again to calculate them."
            )
        for name in ("Canny", "Sobel", "Prewitt"):
            metrics = result["metrics_by_algorithm"][name]
            psnr = metrics.get("psnr_db")
            if metrics.get("psnr_is_infinite"):
                psnr_text = "∞ (exact)"
            elif psnr is None:
                psnr_text = "N/A"
            else:
                psnr_text = f"{psnr:.2f}"
            ssim = metrics.get("ssim")
            ssim_text = f"{ssim:.4f}" if ssim is not None else "N/A"
            lines.append(
                f"{name + ' learner':<18} {metrics['accuracy']:<12.4%} "
                f"{metrics['precision']:<12.4%} {metrics['recall']:<12.4%} "
                f"{metrics['f1_score']:<12.4%} {metrics['iou']:<12.4%} "
                f"{psnr_text:<12} {ssim_text:<10}"
            )
        lines.extend([
            "",
            "These are proxy scores against algorithm-generated labels, not human-annotated edge accuracy.",
            "The validation images were excluded from fitting, but each teacher operator generated their labels.",
            "",
            f"Classifier bundle: {result['model_path']}",
            f"Training report: {result['report_path']}",
        ])
        self.set_text("\n".join(lines))

    def options(self):
        return {"preprocess_grayscale": self.preprocess_grayscale.get()}

    def set_text(self, text):
        self.result_box.configure(state="normal")
        self.result_box.delete("0.0", "end")
        self.result_box.insert("0.0", text)
        self.result_box.configure(state="disabled")

    def clear_results(self):
        self.results = {}
        for name, label in self.edge_labels.items():
            label.configure(image=self.empty_image, text="Waiting for processing")
            self.images.pop(name, None)
        self.set_text(
            "Run an image detector to see its output size and runtime, "
            "or select a folder for a dataset-wide benchmark."
        )

    def settings_changed(self, _value=None):
        gray = self.image_type.get() == ImagePreprocessor.GRAYSCALE_TYPE
        self.grayscale_check.configure(state="normal" if gray else "disabled")
        preserving = gray and not self.preprocess_grayscale.get()
        self.input_note.configure(
            text=(
                "Grayscale input is kept unchanged before edge detection."
                if preserving
                else "Grayscale input skips conversion; resize, Gaussian blur, and histogram equalization are applied to a copy."
                if gray
                else "Colored input: convert to grayscale → resize to 512 × 512 → Gaussian blur → histogram equalization."
            )
        )
        self.clear_results()
        if self.image_path:
            self.preview_preprocessing()

    @staticmethod
    def choose_image(title):
        return filedialog.askopenfilename(
            title=title,
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )

    def upload_image(self):
        path = self.choose_image("Select a Low-Light Image")
        if not path:
            return
        self.image_path = path
        self.file_label.configure(text=os.path.basename(path))
        detected_type = self.controller.preprocessor.detect_image_type(path)
        if detected_type:
            self.image_type.set(detected_type)
        self.settings_changed()
        self.tabs.set("1 · Image Preprocessing")

    def show_array(self, label, array, key, size):
        if array.ndim == 3:
            conversion = cv2.COLOR_BGRA2RGBA if array.shape[2] == 4 else cv2.COLOR_BGR2RGB
            array = cv2.cvtColor(array, conversion)
        image = Image.fromarray(array)
        image.thumbnail(size)
        self.images[key] = ctk.CTkImage(
            light_image=image, dark_image=image, size=image.size
        )
        label.configure(image=self.images[key], text="")

    def preview_preprocessing(self):
        try:
            stages = self.controller.preprocessor.preprocess_stages(
                self.image_path, self.image_type.get(), self.options()
            )
            for key, label in self.stage_labels.items():
                self.show_array(label, stages[key], key, (225, 240))
            options = stages["options"]
            gray = self.image_type.get() == ImagePreprocessor.GRAYSCALE_TYPE
            self.stage_titles["grayscale"].configure(
                text="Grayscale (unchanged)" if gray else "Grayscale Image"
            )
            self.stage_titles["blurred"].configure(
                text="Gaussian Blur"
                if options["noise_reduction"]
                else "Gaussian Blur (skipped)"
            )
            self.stage_titles["equalized"].configure(
                text="Histogram Equalization"
                if options["histogram_equalization"]
                else "Equalization (skipped)"
            )
            self.prep_note.configure(
                text=(
                    "Processing order: grayscale → resize to 512 × 512 → Gaussian blur (5 × 5) → histogram equalization. The uploaded file is never overwritten."
                    if options["resize"]
                    else "Preprocessing is skipped. Original grayscale pixels and dimensions are passed directly to each detector. The uploaded file is never overwritten."
                )
            )
            self.status.configure(text="Status: Image ready")
        except Exception as error:
            for key, label in self.stage_labels.items():
                label.configure(image=self.empty_image, text="Preview unavailable")
                self.images.pop(key, None)
            self.prep_note.configure(text=str(error))
            self.status.configure(text="Status: Check the image type or select another image")

    def run_algorithm(self, compare_all=False):
        if self.dataset_running or self.training_running:
            self.status.configure(text="Status: Wait for the dataset operation to finish")
            return
        if not self.image_path:
            self.status.configure(text="Status: Please upload an image first")
            return
        self.clear_results()
        self.status.configure(text="Status: Processing…")
        self.update_idletasks()
        try:
            kwargs = {
                "image_type": self.image_type.get(),
                "preprocessing_options": self.options(),
            }
            if compare_all:
                results = self.controller.process_all_algorithms(self.image_path, **kwargs)
            else:
                name = self.algorithm.get()
                results = {
                    name: self.controller.process_image(self.image_path, name, **kwargs)
                }
            self.results = results
            for name, result in results.items():
                self.show_array(self.edge_labels[name], result["image"], name, (300, 250))
            self.display_evaluation()
            self.tabs.set("2 · Edge Detection")
            self.status.configure(
                text="Status: Complete — open Evaluation for runtime and dataset benchmarking"
            )
        except Exception as error:
            self.set_text(f"Unable to process the image.\n\n{error}")
            self.tabs.set("3 · Evaluation")
            self.status.configure(text="Status: Error")

    def display_evaluation(self):
        lines = [
            "SINGLE-IMAGE DETECTOR OUTPUT",
            "",
            f"{'Algorithm':<12} {'Runtime (s)':<16} {'Edge pixels':<16} {'Edge density':<14}",
            "-" * 62,
        ]
        for name, result in self.results.items():
            lines.append(
                f"{name:<12} {result['runtime']:<16.6f} "
                f"{result['edge_pixels']:<16} {result['edge_density']:.4%}"
            )
        lines.extend(
            [
                "",
                "Runtime and edge density are performance and output-size measurements, not accuracy scores.",
                "Open Evaluation to see validation metrics for the Canny, Sobel, and Prewitt classifiers.",
            ]
        )
        if len(self.results) >= 3:
            fastest = min(self.results, key=lambda name: self.results[name]["runtime"])
            lines.extend(["", f"Fastest detector in this run: {fastest}."])
        lines.extend(
            [
                "",
                "Saved edge images:",
                *[
                    result["save_path"]
                    for result in self.results.values()
                    if result["save_path"]
                ],
            ]
        )
        self.set_text("\n".join(lines))

    def choose_dataset_folder(self):
        initial = Path("dataset").resolve()
        folder = filedialog.askdirectory(
            title="Select an image dataset folder",
            initialdir=str(initial if initial.is_dir() else Path.cwd()),
        )
        if folder:
            self.dataset_folder = folder
            image_target = len(EdgeModelTrainer._image_paths(folder))
            self.dataset_label.configure(
                text=f"{folder}  ·  Image target: {image_target:,}"
            )

    def train_model(self):
        if self.training_running or self.dataset_running:
            self.status.configure(text="Wait for the current dataset operation to finish")
            return
        if not self.dataset_folder:
            self.status.configure(text="Choose a dataset folder first")
            return
        self.training_running = True
        self.train_model_button.configure(state="disabled")
        self.dataset_run_button.configure(state="disabled")
        self.status.configure(text="TRAINING  ·  Preparing all algorithm pseudo-labels…")
        folder = self.dataset_folder
        try:
            image_target = len(EdgeModelTrainer._image_paths(folder))
        except ValueError as error:
            self.training_running = False
            self.train_model_button.configure(state="normal")
            self.dataset_run_button.configure(state="normal")
            self.status.configure(text="Choose an existing dataset folder")
            self.set_text(f"Model training stopped.\n\n{error}")
            return
        self.set_text(
            "Training separate Canny, Sobel, and Prewitt classifiers on the selected dataset.\n\n"
            f"Selected-folder image target: {image_target:,}. A separate image-level validation split is being used. "
            "Each score will be labelled as agreement with that operator's pseudo-labels."
        )

        def run():
            try:
                result = EdgeModelTrainer().train(
                    folder,
                    progress_callback=lambda stage, index, total, name: self.training_queue.put(
                        ("progress", stage, index, total, name)
                    ),
                )
                self.training_queue.put(("done", result))
            except Exception as error:
                self.training_queue.put(("error", str(error)))

        threading.Thread(target=run, daemon=True).start()
        self.after(100, self._poll_training)

    def _poll_training(self):
        try:
            while True:
                message = self.training_queue.get_nowait()
                kind = message[0]
                if kind == "progress":
                    _, stage, index, total, name = message
                    self.status.configure(text=f"TRAINING  ·  {stage}: {index}/{total}  {name}")
                    continue

                self.training_running = False
                self.train_model_button.configure(state="normal")
                self.dataset_run_button.configure(state="normal")
                if kind == "done":
                    result = message[1]
                    self._show_training_report(result)
                    self.status.configure(text="COMPLETE  ·  Three classifiers trained and metrics saved")
                else:
                    self.set_text(f"Model training stopped.\n\n{message[1]}")
                    self.status.configure(text="Model training stopped")
        except queue.Empty:
            pass
        if self.training_running:
            self.after(100, self._poll_training)

    def run_dataset_benchmark(self):
        if self.dataset_running or self.training_running:
            return
        if not self.dataset_folder:
            self.status.configure(text="Choose an image folder first")
            return
        self.dataset_running = True
        self.dataset_run_button.configure(state="disabled")
        self.train_model_button.configure(state="disabled")
        self.status.configure(text="RUNNING  ·  Benchmarking dataset images…")
        self.set_text("Starting the dataset benchmark…")
        folder = self.dataset_folder
        options = self.options()

        def run():
            try:
                result = DatasetBenchmark().process_dataset(
                    folder,
                    preprocessing_options=options,
                    progress_callback=lambda index, total, name: self.dataset_queue.put(
                        ("progress", index, total, name)
                    ),
                )
                self.dataset_queue.put(("done", result))
            except Exception as error:
                self.dataset_queue.put(("error", str(error)))

        threading.Thread(target=run, daemon=True).start()
        self.after(100, self._poll_dataset_benchmark)

    def _poll_dataset_benchmark(self):
        try:
            while True:
                message = self.dataset_queue.get_nowait()
                kind = message[0]
                if kind == "progress":
                    _, index, total, name = message
                    self.status.configure(
                        text=f"DATASET BENCHMARK  ·  {index}/{total}: {name}"
                    )
                    continue
                self.dataset_running = False
                self.dataset_run_button.configure(state="normal")
                self.train_model_button.configure(state="normal")
                if kind == "done":
                    result = message[1]
                    target_status = (
                        f"selected-folder target met ({result['target_image_count']} images)"
                        if result["target_count_met"]
                        else (
                            f"below target: {result['processed_image_count']} processed; "
                            f"{result['target_image_count']} in selected folder"
                        )
                    )
                    lines = [
                        "DATASET BENCHMARK",
                        "",
                        f"Supported images found: {result['supported_image_count']}",
                        f"Images processed: {result['processed_image_count']}",
                        f"Images skipped after errors: {result['failed_image_count']}",
                        f"Dataset size: {target_status}",
                        "",
                        f"{'Algorithm':<12} {'Images':<10} {'Mean time (s)':<18} "
                        f"{'Median time (s)':<18} {'Mean edge density':<18}",
                        "-" * 78,
                    ]
                    for row in result["summary_rows"]:
                        lines.append(
                            f"{row['algorithm']:<12} {row['image_count']:<10} "
                            f"{float(row['mean_runtime_seconds'] or 0):<18.6f} "
                            f"{float(row['median_runtime_seconds'] or 0):<18.6f} "
                            f"{float(row['mean_edge_density'] or 0):.4%}"
                        )
                    lines.extend(
                        [
                            "",
                            "Runtime and edge density measure processing speed and output size, not edge accuracy.",
                            "",
                            "Saved files:",
                            result["per_image_csv"],
                            result["summary_csv"],
                            result["protocol_json"],
                        ]
                    )
                    self.set_text("\n".join(lines))
                    self.status.configure(
                        text=f"COMPLETE  ·  {result['processed_image_count']} images benchmarked"
                    )
                else:
                    self.set_text(f"Dataset benchmark stopped.\n\n{message[1]}")
                    self.status.configure(text="Dataset benchmark stopped")
        except queue.Empty:
            pass
        if self.dataset_running:
            self.after(100, self._poll_dataset_benchmark)
