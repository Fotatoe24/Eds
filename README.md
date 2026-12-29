# Low-Light Edge Detection System

A desktop app that compares the Canny, Sobel and Prewitt edge detectors on low-light images. It scores each detector against the human-drawn edges of the BSDS500 dataset.

For step-by-step instructions on using the app, see the [user guide](USER_GUIDE.md).

## Setup

1. Install Python 3.11 from <https://www.python.org/downloads/>, and tick **Add python.exe to PATH**.
2. Double-click `setup.bat`. It creates `.venv` (or rebuilds one copied from another laptop), installs the pinned packages from `requirements.txt`, and runs the tests. It needs internet access to pypi.org; if the network blocks it, turn on a VPN such as Cloudflare WARP for the install only.

   To do the same by hand:

   ```bat
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```

3. Start the app by double-clicking `run_system.bat`, or run `.venv\Scripts\python main.py`.

## Single-image use

1. Click **Choose image**. The app detects whether the image is colored or grayscale.
2. **1 · Image Preprocessing** shows each step: grayscale → Gaussian blur (5 × 5) → histogram equalization. A grayscale image skips only the conversion. The image keeps its original size, and the file is never overwritten.
3. On **2 · Edge Detection**, click **Run selected** or **Compare all algorithms**. The edge maps are saved to `output/`.
4. **3 · Evaluation** shows runtime and edge density for the image. These are not accuracy scores.

## Get BSDS500

1. Open <https://github.com/BIDS/BSDS500> and choose **Code → Download ZIP**. It mirrors the [official Berkeley dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html).
2. Extract it into `dataset/BSDS500/`. Git ignores this folder.
3. In the app, select the inner `BSDS500/data` folder, the one that holds `images` and `groundTruth`.

## Run the thesis evaluation

On **3 · Evaluation**:

1. Click **Choose BSDS500 folder**. The app shows how many scenes it found, or why the folder is wrong.
2. Click **Quick test (10 scenes)** to check the setup. Its results are marked `TEST RUN ONLY` and must not be used in the thesis.
3. Click **Run thesis evaluation** for the full run: 500 scenes at 50%, 30% and 15% brightness, 1,500 low-light images. It takes about 15 minutes or more, depending on the computer.
4. Click **Stop** to cancel a run. Nothing is saved for a stopped run.

### Method

- **Low light:** each image is darkened to 50%, 30% or 15% brightness, and signal-dependent sensor noise is added with a fixed seed, so every run gives the same images.
- **Same path for every image:** grayscale → low light → Gaussian blur → histogram equalization → detector.
- **Thresholds:** each detector has one threshold, and all three are tuned the same way (two-fold). The threshold with the best mean F1-score on one half of the scenes is used to score the other half.
- **Scoring:** edges are thinned to one pixel, then compared with every human annotator. A detected edge counts as correct within 0.0075 of the image diagonal (about 4 pixels).
- **Statistics:** mean ± SD per image, and a Friedman test with Holm-corrected Wilcoxon tests across scenes.

### Output files

Each run saves a folder in `reports/thesis_evaluation/`. Quick-test folders end in `_TEST_ONLY`, and git ignores them.

| File | Contents |
| --- | --- |
| `per_image.csv` | One row per image and detector (4,500 rows for a full run) |
| `summary.csv` | Mean and SD, overall and by brightness level |
| `statistical_tests.csv` | Friedman and Holm-corrected Wilcoxon tests |
| `chapter4_tables.docx` | Editable tables for Chapter 4 |
| `sample_*.png` | Example figures: low-light inputs, human edges and detector outputs |
| `protocol.json` | Every setting, the software versions and the computer, for Chapter 3 |

## Tests

```bat
.venv\Scripts\python -m unittest discover -s tests
```

## Old evaluation

The earlier classifier-based evaluation, its results and documents are kept in `archive/`. They are not used in the thesis results.
