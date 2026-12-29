"""Score Canny, Sobel and Prewitt on low-light BSDS500 images.

Every image follows the same path:
grayscale -> darken + noise -> Gaussian blur -> histogram equalization ->
detector -> comparison with the human-drawn edges.

Each detector has one threshold, and all three are tuned the same way. The
scenes are split into two halves. The threshold with the best mean F1-score on
one half is used to score the other half, and then the halves swap. Every image
is scored, but never with a threshold chosen from its own half.
"""

import csv
import json
import platform
import statistics
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import stats

from src.canny import CannyEdgeDetector
from src.evaluation_metrics import TOLERANCE_FRACTION, HumanReference
from src.preprocess import ImagePreprocessor
from src.prewitt import PrewittEdgeDetector
from src.sobel import SobelEdgeDetector
from src.thesis_dataset import (
    EXPECTED_SCENES,
    LIGHT_LEVELS,
    NOISE_SEED,
    READ_NOISE,
    SHOT_NOISE,
    find_scenes,
    load_gray,
    load_human_edges,
    simulate_low_light,
)

ALGORITHMS = ("Canny", "Sobel", "Prewitt")
METRICS = (
    # key, table label, unit multiplier, decimals, higher is better
    ("precision", "Precision", 1, 4, True),
    ("recall", "Recall", 1, 4, True),
    ("f1_score", "F1-score", 1, 4, True),
    ("psnr_db", "PSNR (dB)", 1, 2, True),
    ("ssim", "SSIM", 1, 4, True),
    ("runtime_seconds", "Processing time (ms)", 1000, 3, False),
)
THRESHOLD_GRID = tuple(range(60, 601, 20))
TIMING_REPEATS = 5
QUICK_SCENES = 10
SAMPLE_SCENES = 3


class EvaluationStopped(Exception):
    pass


class ThesisEvaluation:

    def __init__(self, report_root="reports/thesis_evaluation"):
        self.report_root = Path(report_root)
        self.preprocessor = ImagePreprocessor()
        self.detectors = {
            "Canny": CannyEdgeDetector(),
            "Sobel": SobelEdgeDetector(),
            "Prewitt": PrewittEdgeDetector(),
        }

    def run(self, folder, quick=False, progress_callback=None, should_stop=None):
        scenes = find_scenes(folder)
        complete = not quick and len(scenes) == EXPECTED_SCENES
        if quick:
            step = max(1, len(scenes) // QUICK_SCENES)
            scenes = scenes[::step][:QUICK_SCENES]
        started = datetime.now().astimezone()

        rows = []
        samples = []
        # One thread gives steadier, comparable processing times.
        previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            self._warm_up()
            total = 2 * len(scenes)

            def step(done, stage, scene_id):
                if should_stop and should_stop():
                    raise EvaluationStopped("The evaluation was stopped. Nothing was saved.")
                if progress_callback:
                    progress_callback(done, total, f"{stage}: scene {scene_id}")

            sweep = []
            for index, scene in enumerate(scenes):
                step(index, "Choosing thresholds", scene[0])
                sweep.append(self._sweep_scene(*scene))
            thresholds = choose_thresholds(np.array(sweep))

            for index, scene in enumerate(scenes):
                step(len(scenes) + index, "Scoring", scene[0])
                scene_rows, sample = self._evaluate_scene(
                    index, thresholds[index % 2], *scene
                )
                rows.extend(scene_rows)
                if index < SAMPLE_SCENES:
                    samples.append(sample)
            if progress_callback:
                progress_callback(total, total, "Saving results")
        finally:
            cv2.setNumThreads(previous_threads)

        overall = summarize(rows)
        by_level = [
            {"light_level": level, "summary": summarize(
                [row for row in rows if row["light_level"] == level]
            )}
            for level in LIGHT_LEVELS
        ]
        tests = compare_algorithms(rows)
        result = {
            "complete": complete,
            "scene_count": len(scenes),
            "image_count": len(scenes) * len(LIGHT_LEVELS),
            "overall": overall,
            "by_level": by_level,
            "tests": tests,
            "thresholds": thresholds,
        }
        result["files"] = self._save(result, rows, samples, folder, started)
        return result

    def _warm_up(self):
        image = np.random.default_rng(0).integers(0, 255, (321, 481), dtype=np.uint8)
        for detector in self.detectors.values():
            for _ in range(20):
                detector.detect(image)

    def _sweep_scene(self, scene_id, image_path, annotation_path):
        """Mean F1 over the light levels, per detector and threshold."""
        gray = load_gray(image_path)
        reference = HumanReference(load_human_edges(annotation_path))
        scores = np.zeros((len(ALGORITHMS), len(THRESHOLD_GRID)))
        for level in LIGHT_LEVELS:
            prepared = self.preprocessor.prepare_gray(
                simulate_low_light(gray, level, scene_id)
            )
            for row, name in enumerate(ALGORITHMS):
                for column, threshold in enumerate(THRESHOLD_GRID):
                    edges = self.detectors[name].detect(prepared, threshold)["image"]
                    scores[row, column] += reference.f1(edges)
        return scores / len(LIGHT_LEVELS)

    def _evaluate_scene(self, index, thresholds, scene_id, image_path, annotation_path):
        gray = load_gray(image_path)
        reference = HumanReference(load_human_edges(annotation_path))
        rows = []
        sample = {"scene": scene_id, "gray": gray, "human": reference.maps[0], "levels": []}
        for level_index, level in enumerate(LIGHT_LEVELS):
            low_light = simulate_low_light(gray, level, scene_id)
            prepared = self.preprocessor.prepare_gray(low_light)
            # Rotate the order so no detector always runs first.
            shift = (index + level_index) % len(ALGORITHMS)
            order = ALGORITHMS[shift:] + ALGORITHMS[:shift]
            maps, times = {}, {name: [] for name in ALGORITHMS}
            for _ in range(TIMING_REPEATS):
                for name in order:
                    output = self.detectors[name].detect(prepared, thresholds[name])
                    maps[name] = output["image"]
                    times[name].append(output["runtime"])
            for name in ALGORITHMS:
                rows.append({
                    "scene": scene_id,
                    "light_level": level,
                    "algorithm": name,
                    "threshold": thresholds[name],
                    **reference.score(maps[name]),
                    "runtime_seconds": statistics.median(times[name]),
                })
            sample["levels"].append((level, low_light, maps))
        return rows, sample

    # ------------------------------------------------------------ saving

    def _save(self, result, rows, samples, folder, started):
        label = "" if result["complete"] else "_TEST_ONLY"
        out = self.report_root / (started.strftime("%Y%m%d_%H%M%S") + label)
        out.mkdir(parents=True, exist_ok=False)

        _write_csv(out / "per_image.csv", rows)
        _write_csv(out / "summary.csv", _summary_rows(result))
        _write_csv(out / "statistical_tests.csv", _test_rows(result["tests"]))
        for number, sample in enumerate(samples, start=1):
            _save_sample(out / f"sample_{number}_scene_{sample['scene']}.png", sample)

        from src.thesis_tables import save_tables
        save_tables(out / "chapter4_tables.docx", result)

        protocol = {
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "use_in_thesis": result["complete"],
            "dataset": "BSDS500",
            "dataset_folder": str(Path(folder).resolve()),
            "unique_scenes": result["scene_count"],
            "light_levels": list(LIGHT_LEVELS),
            "test_images": result["image_count"],
            "low_light_formula": "level*gray + N(0, shot*level*gray + read), clipped to 0-255",
            "shot_noise": SHOT_NOISE,
            "read_noise": READ_NOISE,
            "noise_seed": NOISE_SEED,
            "preprocessing": "Gaussian blur 5x5 (sigma automatic), histogram equalization; original image size",
            "threshold_rule": "two-fold: best mean F1 on one half of the scenes, applied to the other half",
            "threshold_scale": "edge strength |gx| + |gy|; Canny high = threshold, low = half of it",
            "threshold_grid": list(THRESHOLD_GRID),
            "thresholds_used": {
                "scenes 1, 3, 5, ...": result["thresholds"][0],
                "scenes 2, 4, 6, ...": result["thresholds"][1],
            },
            "edge_thinning_before_scoring": "Zhang-Suen",
            "match_tolerance": f"{TOLERANCE_FRACTION} of the image diagonal",
            "processing_time": f"grayscale input to binary edge map, one thread, median of {TIMING_REPEATS} repeats per image",
            "software": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
            },
            "computer": {
                "system": platform.platform(),
                "processor": platform.processor(),
            },
        }
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        return str(out.resolve())


def choose_thresholds(sweep):
    """Return the thresholds for even-indexed and odd-indexed scenes.

    `sweep` has the shape (scenes, detectors, thresholds). Each half gets the
    thresholds that worked best on the OTHER half.
    """
    chosen = []
    for half in (0, 1):
        other_half = sweep[1 - half::2]
        best = other_half.mean(axis=0).argmax(axis=1)
        chosen.append({
            name: THRESHOLD_GRID[best[row]] for row, name in enumerate(ALGORITHMS)
        })
    return chosen


def summarize(rows):
    """Mean and standard deviation of the per-image values."""
    summary = {}
    for name in ALGORITHMS:
        chosen = [row for row in rows if row["algorithm"] == name]
        summary[name] = {"count": len(chosen)}
        for key, *_ in METRICS:
            values = [row[key] for row in chosen]
            summary[name][key] = {
                "mean": statistics.fmean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
    return summary


def compare_algorithms(rows):
    """Friedman test, then Holm-corrected Wilcoxon tests.

    The three light levels of a scene are related, so each scene is averaged
    first and counts once.
    """
    tests = {}
    pairs = [("Canny", "Sobel"), ("Canny", "Prewitt"), ("Sobel", "Prewitt")]
    for key, *_ in METRICS:
        scenes = {}
        for row in rows:
            scenes.setdefault(row["scene"], {}).setdefault(row["algorithm"], []).append(row[key])
        table = np.array([
            [statistics.fmean(values[name]) for name in ALGORITHMS]
            for values in scenes.values()
        ])
        chi_square, p_value = stats.friedmanchisquare(*table.T)
        pair_results = []
        for first, second in pairs:
            a = table[:, ALGORITHMS.index(first)]
            b = table[:, ALGORITHMS.index(second)]
            p = 1.0 if np.allclose(a, b) else float(stats.wilcoxon(a, b).pvalue)
            pair_results.append({
                "pair": f"{first} vs {second}",
                "mean_difference": float(np.mean(a - b)),
                "p_value": p,
            })
        # Holm correction for three comparisons.
        running = 0.0
        for rank, item in enumerate(sorted(pair_results, key=lambda x: x["p_value"])):
            running = max(running, min(1.0, (len(pairs) - rank) * item["p_value"]))
            item["p_holm"] = running
        tests[key] = {
            "scenes": len(table),
            "friedman_chi_square": float(chi_square),
            "friedman_p": float(p_value),
            "kendalls_w": float(chi_square / (len(table) * (len(ALGORITHMS) - 1))),
            "pairs": pair_results,
        }
    return tests


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary_rows(result):
    groups = [("All images", result["overall"])] + [
        (f"{item['light_level']:.0%} brightness", item["summary"])
        for item in result["by_level"]
    ]
    rows = []
    for label, summary in groups:
        for name in ALGORITHMS:
            row = {"group": label, "algorithm": name, "images": summary[name]["count"]}
            for key, *_ in METRICS:
                row[f"{key}_mean"] = summary[name][key]["mean"]
                row[f"{key}_sd"] = summary[name][key]["sd"]
            rows.append(row)
    return rows


def _test_rows(tests):
    return [
        {
            "metric": key,
            "scenes": test["scenes"],
            "friedman_chi_square": test["friedman_chi_square"],
            "friedman_p": test["friedman_p"],
            "kendalls_w": test["kendalls_w"],
            "comparison": pair["pair"],
            "mean_difference": pair["mean_difference"],
            "wilcoxon_p": pair["p_value"],
            "wilcoxon_p_holm": pair["p_holm"],
        }
        for key, test in tests.items()
        for pair in test["pairs"]
    ]


def _save_sample(path, sample):
    """One figure: a row per light level, a column per detector."""
    gap, bar = 8, 30
    height, width = sample["gray"].shape

    def tile(image, text):
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255
        canvas = np.full((height + bar, width), 255, np.uint8)
        canvas[bar:] = image
        cv2.putText(canvas, text, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
        return cv2.copyMakeBorder(canvas, 0, gap, 0, gap, cv2.BORDER_CONSTANT, value=255)

    blank = np.full((height, width), 255, np.uint8)
    figure = [np.hstack([
        tile(sample["gray"], "Original (grayscale)"),
        tile(sample["human"], "Human edges (1 annotator)"),
        tile(blank, ""), tile(blank, ""),
    ])]
    for level, low_light, maps in sample["levels"]:
        figure.append(np.hstack(
            [tile(low_light, f"Low light: {level:.0%}")]
            + [tile(maps[name], name) for name in ALGORITHMS]
        ))
    cv2.imencode(".png", np.vstack(figure))[1].tofile(str(path))
