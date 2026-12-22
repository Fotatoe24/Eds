"""Dataset-wide runtime and edge-output benchmark for available detectors."""

import csv
import json
import os
import statistics
from datetime import datetime
from pathlib import Path

import cv2

from src.controller import EdgeDetectionController
from src.preprocess import ImagePreprocessor


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SKIP_DIRECTORIES = {
    ".git", ".idea", ".matplotlib", ".venv", "__pycache__", "node_modules",
    "output", "reports", "tmp", "venv",
}


class DatasetBenchmark:
    def __init__(self, report_root="reports/dataset_benchmarks"):
        self.controller = EdgeDetectionController()
        self.report_root = Path(report_root)

    @staticmethod
    def _image_paths(folder):
        root = Path(folder)
        if not root.is_dir():
            raise ValueError("Select an existing image folder.")
        paths = []
        for current, directories, filenames in os.walk(root):
            directories[:] = [
                name for name in directories
                if name.casefold() not in SKIP_DIRECTORIES
            ]
            for filename in filenames:
                path = Path(current) / filename
                if path.suffix.lower() in SUPPORTED_IMAGES:
                    paths.append(path)
        paths.sort(key=lambda path: str(path).casefold())
        if not paths:
            raise ValueError("The selected folder contains no supported images.")
        return root, paths

    @staticmethod
    def _image_type(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("Unable to load this image.")
        if image.dtype.name != "uint8":
            raise ValueError("Only 8-bit images are supported.")
        if image.ndim == 2:
            return ImagePreprocessor.GRAYSCALE_TYPE
        if image.ndim == 3 and image.shape[2] in (3, 4):
            color_channels = image[:, :, :3]
            if (
                (color_channels[:, :, 0] == color_channels[:, :, 1]).all()
                and (color_channels[:, :, 1] == color_channels[:, :, 2]).all()
            ):
                return ImagePreprocessor.GRAYSCALE_TYPE
            return ImagePreprocessor.COLOR_TYPE
        raise ValueError("Only grayscale and three-channel color images are supported.")

    def process_dataset(
        self, folder, preprocessing_options=None, progress_callback=None
    ):
        root, paths = self._image_paths(folder)
        run_folder = self.report_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_folder.mkdir(parents=True, exist_ok=False)
        per_image_path = run_folder / "per_image.csv"
        summary_path = run_folder / "summary.csv"
        rows = []
        failed_images = []

        for index, path in enumerate(paths, start=1):
            relative_path = str(path.relative_to(root))
            try:
                image_type = self._image_type(path)
                results = self.controller.process_all_algorithms(
                    str(path),
                    image_type=image_type,
                    preprocessing_options=preprocessing_options,
                    save_output=False,
                )
                for algorithm, result in results.items():
                    rows.append(
                        {
                            "image": relative_path,
                            "image_type": image_type,
                            "algorithm": algorithm,
                            "width": int(result["image"].shape[1]),
                            "height": int(result["image"].shape[0]),
                            "runtime_seconds": result["runtime"],
                            "edge_pixels": result["edge_pixels"],
                            "edge_density": result["edge_density"],
                            "status": "processed",
                            "error": "",
                        }
                    )
            except Exception as error:
                failed_images.append(relative_path)
                rows.append(
                    {
                        "image": relative_path,
                        "image_type": "",
                        "algorithm": "",
                        "width": "",
                        "height": "",
                        "runtime_seconds": "",
                        "edge_pixels": "",
                        "edge_density": "",
                        "status": "failed",
                        "error": str(error),
                    }
                )
            if progress_callback:
                progress_callback(index, len(paths), path.name)

        processed_images = len(paths) - len(failed_images)
        target_image_count = len(paths)
        algorithms = list(self.controller.algorithms)
        summary_rows = []
        for algorithm in algorithms:
            algorithm_rows = [
                row for row in rows
                if row["algorithm"] == algorithm and row["status"] == "processed"
            ]
            runtimes = [float(row["runtime_seconds"]) for row in algorithm_rows]
            densities = [float(row["edge_density"]) for row in algorithm_rows]
            edge_pixels = [int(row["edge_pixels"]) for row in algorithm_rows]
            summary_rows.append(
                {
                    "algorithm": algorithm,
                    "image_count": len(algorithm_rows),
                    "mean_runtime_seconds": statistics.mean(runtimes) if runtimes else "",
                    "median_runtime_seconds": statistics.median(runtimes) if runtimes else "",
                    "mean_edge_pixels": statistics.mean(edge_pixels) if edge_pixels else "",
                    "mean_edge_density": statistics.mean(densities) if densities else "",
                }
            )

        with per_image_path.open("w", newline="", encoding="utf-8-sig") as report:
            writer = csv.DictWriter(report, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with summary_path.open("w", newline="", encoding="utf-8-sig") as report:
            writer = csv.DictWriter(report, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

        protocol = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "dataset_folder": str(root.resolve()),
            "supported_image_count": len(paths),
            "processed_image_count": processed_images,
            "failed_image_count": len(failed_images),
            "target_image_count": target_image_count,
            "target_count_met": processed_images >= target_image_count,
            "algorithms": algorithms,
            "measurements": [
                "detector runtime",
                "edge pixel count",
                "edge pixel density",
            ],
            "limitations": (
                "This is a benchmark of fixed Canny, Sobel, and Prewitt operators. "
                "It does not train a machine-learning model or measure edge accuracy."
            ),
            "failed_images": failed_images,
        }
        protocol_path = run_folder / "benchmark.json"
        protocol_path.write_text(
            json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {
            "folder": str(run_folder),
            "supported_image_count": len(paths),
            "processed_image_count": processed_images,
            "failed_image_count": len(failed_images),
            "target_image_count": target_image_count,
            "target_count_met": processed_images >= target_image_count,
            "summary_rows": summary_rows,
            "per_image_csv": str(per_image_path),
            "summary_csv": str(summary_path),
            "protocol_json": str(protocol_path),
        }
