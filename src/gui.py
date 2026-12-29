import os
import queue
import threading
from pathlib import Path

import customtkinter as ctk
from tkinter import filedialog
import cv2
from PIL import Image

from src.controller import EdgeDetectionController
from src.preprocess import ImagePreprocessor
from src.thesis_dataset import find_scenes
from src.thesis_evaluation import (
    ALGORITHMS,
    METRICS,
    EvaluationStopped,
    ThesisEvaluation,
)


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

PROCESSING_ORDER = "grayscale → Gaussian blur (5 × 5) → histogram equalization"


class EdgeDetectionApp(ctk.CTk):
    """Compare edge detectors on one image and run the BSDS500 thesis evaluation."""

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
        self.bsds_folder = None
        self.evaluation_running = False
        self.evaluation_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.algorithm = ctk.StringVar(value="Canny")
        self.image_type = ctk.StringVar(value=ImagePreprocessor.COLOR_TYPE)
        self.empty_image = ctk.CTkImage(
            Image.new("RGBA", (1, 1), (0, 0, 0, 0)), size=(1, 1)
        )
        self._build_interface()
        self.settings_changed()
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
        self.choose_image_button = ctk.CTkButton(
            controls, text="Choose image", command=self.upload_image, width=145, height=36
        )
        self.choose_image_button.grid(row=1, column=2, padx=8, pady=(3, 10), sticky="w")
        self.file_label = ctk.CTkLabel(
            controls, text="No image selected", anchor="w", text_color=TEXT_MUTED
        )
        self.file_label.grid(
            row=1, column=3, sticky="ew", padx=(8, 14), pady=(3, 10)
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
            row=2, column=0, columnspan=4, sticky="w", padx=14, pady=(0, 10)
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
        self.run_selected_button = ctk.CTkButton(
            edge_controls, text="Run selected", command=self.run_algorithm, width=130
        )
        self.run_selected_button.pack(side="left", padx=6)
        self.compare_all_button = ctk.CTkButton(
            edge_controls,
            text="Compare all algorithms",
            command=lambda: self.run_algorithm(compare_all=True),
            width=160,
        )
        self.compare_all_button.pack(side="left", padx=6)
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
        thesis_frame = ctk.CTkFrame(
            parent, fg_color=SURFACE_ALT, border_color=BORDER, border_width=1
        )
        thesis_frame.pack(fill="x", padx=10, pady=(10, 6))
        ctk.CTkLabel(
            thesis_frame,
            text="THESIS EVALUATION (BSDS500)",
            font=("Segoe UI", 14, "bold"),
            text_color=ACCENT_TEXT,
        ).pack(anchor="w", padx=12, pady=(9, 2))
        ctk.CTkLabel(
            thesis_frame,
            text="Scores Canny, Sobel and Prewitt against human-drawn edges on 1,500 low-light images: 500 scenes at 50%, 30% and 15% brightness.",
            text_color=TEXT_MUTED,
            anchor="w",
            justify="left",
            wraplength=1000,
        ).pack(anchor="w", padx=12, pady=(0, 6))

        folder_row = ctk.CTkFrame(thesis_frame, fg_color="transparent")
        folder_row.pack(fill="x", padx=8, pady=(0, 6))
        self.bsds_button = ctk.CTkButton(
            folder_row, text="Choose BSDS500 folder", command=self.choose_bsds_folder, width=190
        )
        self.bsds_button.pack(side="left", padx=4)
        self.bsds_label = ctk.CTkLabel(
            folder_row, text="No folder selected", anchor="w", text_color=TEXT_MUTED
        )
        self.bsds_label.pack(side="left", fill="x", expand=True, padx=8)

        run_row = ctk.CTkFrame(thesis_frame, fg_color="transparent")
        run_row.pack(fill="x", padx=8, pady=(0, 8))
        self.quick_button = ctk.CTkButton(
            run_row,
            text="Quick test (10 scenes)",
            command=lambda: self.run_thesis_evaluation(quick=True),
            width=190,
            state="disabled",
        )
        self.quick_button.pack(side="left", padx=4)
        self.full_button = ctk.CTkButton(
            run_row,
            text="Run thesis evaluation",
            command=self.run_thesis_evaluation,
            width=190,
            state="disabled",
        )
        self.full_button.pack(side="left", padx=4)
        self.stop_button = ctk.CTkButton(
            run_row,
            text="Stop",
            command=self.stop_evaluation,
            width=100,
            state="disabled",
            fg_color="#B91C1C",
            hover_color="#991B1B",
        )
        self.stop_button.pack(side="left", padx=4)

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
            "Choose the BSDS500 folder (BSDS500/data) and run the thesis evaluation to score "
            "Canny, Sobel and Prewitt against human-drawn edges.\n\n"
            "Run the quick test first to check the setup. Quick-test results are marked "
            "TEST RUN ONLY and must not be used in the thesis."
        )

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
        if not self.evaluation_running:
            self.set_text(
                "Run an image detector to see its runtime and edge density, "
                "or run the thesis evaluation for accuracy scores."
            )

    def settings_changed(self, _value=None):
        gray = self.image_type.get() == ImagePreprocessor.GRAYSCALE_TYPE
        self.input_note.configure(
            text=(
                "Grayscale input skips only the conversion; Gaussian blur (5 × 5) and histogram equalization are applied to a copy."
                if gray
                else f"Colored input: {PROCESSING_ORDER}."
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
        if self.evaluation_running:
            self.status.configure(text="Status: Wait for the thesis evaluation to finish")
            return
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
                self.image_path, self.image_type.get()
            )
            for key, label in self.stage_labels.items():
                self.show_array(label, stages[key], key, (225, 240))
            gray = self.image_type.get() == ImagePreprocessor.GRAYSCALE_TYPE
            self.stage_titles["grayscale"].configure(
                text="Grayscale (input)" if gray else "Grayscale Image"
            )
            self.prep_note.configure(
                text=(
                    f"Processing order: {PROCESSING_ORDER}. "
                    + ("A grayscale input skips only the conversion. " if gray else "")
                    + "The image keeps its original size. The uploaded file is never overwritten."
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
        if self.evaluation_running:
            self.status.configure(text="Status: Wait for the thesis evaluation to finish")
            return
        if not self.image_path:
            self.status.configure(text="Status: Please upload an image first")
            return
        self.clear_results()
        self.status.configure(text="Status: Processing…")
        self.update_idletasks()
        try:
            kwargs = {"image_type": self.image_type.get()}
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
                text="Status: Complete — open Evaluation for runtime and edge density"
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
                "Accuracy scores come from the thesis evaluation, which compares each detector with human-drawn edges (BSDS500).",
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

    # ------------------------------------------------------------ thesis evaluation

    def choose_bsds_folder(self):
        initial = Path("dataset/BSDS500").resolve()
        if not initial.is_dir():
            initial = Path("dataset").resolve()
        folder = filedialog.askdirectory(
            title="Select the BSDS500 folder (BSDS500/data)",
            initialdir=str(initial if initial.is_dir() else Path.cwd()),
        )
        if folder:
            self.select_bsds_folder(folder)

    def select_bsds_folder(self, folder):
        try:
            scenes = find_scenes(folder)
        except ValueError as error:
            self.bsds_folder = None
            self.bsds_label.configure(text=str(error))
            self.status.configure(text="Status: Choose the BSDS500 folder")
            self._set_evaluation_buttons()
            return
        self.bsds_folder = folder
        self.bsds_label.configure(text=f"{folder}  ·  {len(scenes):,} scenes found")
        self.status.configure(text="READY  ·  BSDS500 folder selected")
        self._set_evaluation_buttons()

    def _set_evaluation_buttons(self):
        running = self.evaluation_running
        ready = bool(self.bsds_folder) and not running
        self.quick_button.configure(state="normal" if ready else "disabled")
        self.full_button.configure(state="normal" if ready else "disabled")
        self.stop_button.configure(state="normal" if running else "disabled")
        idle = "disabled" if running else "normal"
        self.bsds_button.configure(state=idle)
        self.choose_image_button.configure(state=idle)
        self.run_selected_button.configure(state=idle)
        self.compare_all_button.configure(state=idle)

    def run_thesis_evaluation(self, quick=False):
        if self.evaluation_running or not self.bsds_folder:
            return
        self.evaluation_running = True
        self.stop_event.clear()
        self._set_evaluation_buttons()
        folder = self.bsds_folder
        kind = "quick test" if quick else "thesis evaluation"
        self.set_text(f"Starting the {kind}…")
        self.status.configure(text=f"RUNNING  ·  Starting the {kind}…")

        def run():
            try:
                result = ThesisEvaluation().run(
                    folder,
                    quick=quick,
                    progress_callback=lambda done, total, message: self.evaluation_queue.put(
                        ("progress", done, total, message)
                    ),
                    should_stop=self.stop_event.is_set,
                )
                self.evaluation_queue.put(("done", result))
            except EvaluationStopped as stopped:
                self.evaluation_queue.put(("stopped", str(stopped)))
            except Exception as error:
                self.evaluation_queue.put(("error", str(error)))

        threading.Thread(target=run, daemon=True).start()
        self.after(100, self._poll_evaluation)

    def stop_evaluation(self):
        if self.evaluation_running:
            self.stop_event.set()
            self.stop_button.configure(state="disabled")
            self.status.configure(text="STOPPING  ·  Finishing the current scene…")

    def _poll_evaluation(self):
        try:
            while True:
                message = self.evaluation_queue.get_nowait()
                kind = message[0]
                if kind == "progress":
                    _, done, total, text = message
                    percent = done / total if total else 0
                    if not self.stop_event.is_set():
                        self.status.configure(
                            text=f"RUNNING  ·  {percent:.0%}  ({done}/{total})  {text}"
                        )
                    continue
                self.evaluation_running = False
                self._set_evaluation_buttons()
                if kind == "done":
                    self.show_thesis_result(message[1])
                    label = "Thesis evaluation" if message[1]["complete"] else "Test run"
                    self.status.configure(text=f"COMPLETE  ·  {label} saved")
                elif kind == "stopped":
                    self.set_text(message[1])
                    self.status.configure(text="STOPPED  ·  Nothing was saved")
                else:
                    self.set_text(f"The thesis evaluation failed.\n\n{message[1]}")
                    self.status.configure(text="Status: Error")
        except queue.Empty:
            pass
        if self.evaluation_running:
            self.after(100, self._poll_evaluation)

    def show_thesis_result(self, result):
        lines = []
        if not result["complete"]:
            lines.extend(["TEST RUN ONLY. DO NOT USE IN THE THESIS.", ""])
        lines.extend([
            "THESIS EVALUATION (BSDS500)",
            "",
            f"Scenes: {result['scene_count']:,}  ·  Low-light test images: {result['image_count']:,}",
            "Scores compare each detector's output with human-drawn edges. Values are mean ± SD per image.",
            "",
            "OVERALL",
        ])
        column = 22
        lines.append(f"{'Metric':<24}" + "".join(f"{name:<{column}}" for name in ALGORITHMS))
        lines.append("-" * (24 + column * len(ALGORITHMS)))
        for key, label, scale, places, _ in METRICS:
            cells = []
            for name in ALGORITHMS:
                value = result["overall"][name][key]
                cells.append(
                    f"{value['mean'] * scale:.{places}f} ± {value['sd'] * scale:.{places}f}"
                )
            lines.append(f"{label:<24}" + "".join(f"{cell:<{column}}" for cell in cells))

        f1 = next(metric for metric in METRICS if metric[0] == "f1_score")
        lines.extend(["", "F1-SCORE BY BRIGHTNESS LEVEL"])
        lines.append(f"{'Brightness':<24}" + "".join(f"{name:<{column}}" for name in ALGORITHMS))
        lines.append("-" * (24 + column * len(ALGORITHMS)))
        for item in result["by_level"]:
            cells = []
            for name in ALGORITHMS:
                value = item["summary"][name][f1[0]]
                cells.append(f"{value['mean']:.{f1[3]}f} ± {value['sd']:.{f1[3]}f}")
            lines.append(
                f"{item['light_level']:<24.0%}" + "".join(f"{cell:<{column}}" for cell in cells)
            )

        lines.extend([
            "",
            "Processing time depends on the computer used.",
            "",
            f"Saved files: {result['files']}",
        ])
        self.set_text("\n".join(lines))
