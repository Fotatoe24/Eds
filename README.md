# Edge Detection Evaluation System

## Setup and run

Start the application by double-clicking `run_system.bat`, or use the project's Python environment to start `main.py`.

## Image processing

1. Choose Colored Low-Light Image or Already Low-Light Grayscale Image, then select an image.
2. Review the preprocessing stages.
3. Run Canny, Sobel, or Prewitt, or compare all three detectors.
4. Open Evaluation to train the model, review validation metrics, or run the original dataset runtime benchmark.

Colored inputs follow grayscale conversion → resize to 512 × 512 → Gaussian blur (5 × 5) → histogram equalization. Already-grayscale images keep their original pixels and dimensions by default. The optional preprocessing setting applies the remaining stages to a copy. The uploaded file is never overwritten.

## Model training and evaluation

In the Evaluation page, choose the image folder and select **Train all 3 + evaluate**. The app trains three separate compact pixel classifiers: one learns Canny's outputs, one learns Sobel's, and one learns Prewitt's. Each classifier is fit on 80% of the images; the remaining 20% are held out by image for validation. The classifier weights are saved to `output/trained_algorithm_models.npz` and the metrics and protocol are saved to `output/training_report.json`. These classifiers are not added to the Edge Detection algorithm choices.

There are no human-annotated edge masks in the current dataset. Each teacher operator supplies its own pseudo-labels: fixed-threshold Canny edges, Otsu-binarized Sobel output, and Otsu-binarized Prewitt output. Accuracy, Precision, Recall, F1-Score, and IoU describe each classifier's agreement with its corresponding generated labels on held-out images. PSNR and SSIM also compare each predicted edge map with that pseudo-label: PSNR uses the pooled 8-bit pixel error, while SSIM is averaged across held-out images. These are proxy scores, not ground-truth edge accuracy. An exact edge-map match has infinite PSNR, shown as `∞ (exact)` in the app and represented by `null` plus `psnr_is_infinite: true` in the JSON report.

The project dataset contains 1,500 supported source images: 974 colored and 526 grayscale. The image target follows the selected folder, so training and Dataset Benchmark show 974 for `colored_low_light_images` and 526 for `already_low_light_grayscale_images`. Selecting the parent collection gives a combined target of 1,500.

## Dataset benchmark

The original Evaluation-page benchmark processes supported JPG, PNG, BMP, and TIFF images in the selected folder and its subfolders. It records detector runtime, edge-pixel count, and edge-pixel density per image, plus mean and median runtime by detector. Benchmark reports are saved in `reports/dataset_benchmarks/`. This benchmark measures speed and output size, not accuracy.

See [DEFENSE_ACCURACY_GUIDE.md](DEFENSE_ACCURACY_GUIDE.md) for concise panel wording and metric definitions.
