# Low-Light Edge Detection System: user guide

## Contents

1. [What the system does](#what-the-system-does)
2. [Install and set up](#install-and-set-up)
3. [Start and close the app](#start-and-close-the-app)
4. [Analyze a single image](#analyze-a-single-image)
5. [Run the thesis evaluation](#run-the-thesis-evaluation)
6. [Read the results](#read-the-results)
7. [Troubleshooting](#troubleshooting)

## What the system does

The Low-Light Edge Detection System is a Windows desktop app that compares three edge detectors, Canny, Sobel and Prewitt, on low-light grayscale images. It supports the thesis *Comparative Evaluation of Canny, Sobel, and Prewitt Edge Detection Algorithms on Low-Light Grayscale Images*.

There are two ways to use it:

| Use | What you get | Accuracy scores? |
| --- | --- | --- |
| **Single image** | Your own image preprocessed, then each detector's edge map side by side, plus runtime and edge density | No. A single image has no human-drawn edges to compare against. |
| **Thesis evaluation** | All three detectors scored on 1,500 low-light images against human-drawn edges from the BSDS500 dataset, with statistics and ready-made Chapter 4 tables | Yes: precision, recall, F1-score, PSNR, SSIM and processing time |

Only the thesis evaluation produces results for the thesis. Use the single-image mode for demonstrations and figures.

## Install and set up

Setup is done once per laptop and takes about 5 minutes. It needs Windows 10 or 11, Python 3.11 and internet access to pypi.org.

1. Get the project folder, by cloning <https://github.com/Fotatoe24/Eds> or copying it from a USB drive.
2. Install **Python 3.11** from <https://www.python.org/downloads/>. On the first installer screen, tick **Add python.exe to PATH**.
3. In the project folder, double-click **setup.bat**. It:
    1. finds Python 3.11,
    2. creates the `.venv` environment, or rebuilds one copied from another laptop,
    3. installs the exact package versions in `requirements.txt`,
    4. checks the installation and runs the 18 tests.
4. Wait for **Setup complete. Start the app with run_system.bat**, then press any key.

If the setup stops with "connection forcibly closed" or "timed out", the network is blocking pypi.org. Some home and mobile networks do this. Turn on a VPN such as Cloudflare WARP, run setup.bat again, then turn the VPN off.

## Start and close the app

- **Start:** double-click **run_system.bat** in the project folder. The **Low-Light Edge Detection** window opens with the status bar showing **READY**.
- **Close:** click the **X** in the window's top-right corner. Wait for a running evaluation to finish, or click **Stop** first.

If double-clicking does nothing, run setup.bat again (see [Troubleshooting](#troubleshooting)).

## Analyze a single image

The single-image mode shows how each detector handles one image of your choice. It accepts PNG, JPG, BMP and TIFF files.

1. Click **Choose image** and pick a file. **Image type (auto-detected)** shows whether it is a colored or grayscale image. The file itself is never changed.
2. On **1 · Image Preprocessing**, check the four panels: **Original**, **Grayscale**, **Gaussian Blur** (5 × 5) and **Histogram Equalization**. A grayscale image skips only the color conversion. Images keep their original size.
3. On **2 · Edge Detection**:
    - pick an **Algorithm** and click **Run selected** to see one binary edge map, or
    - click **Compare all algorithms** to see Canny, Sobel and Prewitt side by side.
4. Wait for **Status: Complete**. Each edge map is saved in the `output` folder as `<image name>_<algorithm>.png`.
5. Open **3 · Evaluation** to see each detector's runtime and edge density for this image. These describe the output; they are not accuracy scores.

## Run the thesis evaluation

The full evaluation scores all three detectors on 1,500 low-light images and takes about 15 minutes. It needs the BSDS500 dataset, which is not included in the repository.

### Get the BSDS500 dataset (once)

1. Open <https://github.com/BIDS/BSDS500> and choose **Code → Download ZIP**. It mirrors the [official Berkeley dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html).
2. Extract it into the project's `dataset\BSDS500` folder.
3. The folder the app needs is `dataset\BSDS500\BSDS500-master\BSDS500\data`, the one that holds `images` and `groundTruth`.

### Prepare the laptop

The evaluation measures processing time, so other activity on the laptop changes the results.

- Close other programs, including games, launchers and browsers.
- Turn off any VPN.
- Plug in the charger. Windows slows the processor on battery.

### Run it

On **3 · Evaluation**:

1. Click **Choose BSDS500 folder** and select the `data` folder above. The app should show **500 scenes found**. If the folder is wrong, it says why.
2. Click **Quick test (10 scenes)** to check that everything works. It takes under a minute. Its results say **TEST RUN ONLY**, are saved to a folder ending in `_TEST_ONLY`, and must not be used in the thesis.
3. Click **Run thesis evaluation** for the full run: 500 scenes at 50%, 30% and 15% brightness. Don't use the laptop until the status bar shows **COMPLETE**.
4. To cancel, click **Stop**. The app finishes the current scene, then shows **STOPPED · Nothing was saved**.

### How the images are scored

- **Low light:** each scene is darkened to 50%, 30% and 15% brightness, with sensor noise added from a fixed seed, so every run uses the same images.
- **Processing:** every image goes through grayscale → low light → Gaussian blur → histogram equalization → detector.
- **Thresholds:** each detector has one threshold, tuned the same way for all three. The best threshold on one half of the scenes is used to score the other half.
- **Scoring:** edges are thinned to one pixel, then compared with every human annotator's edges. A detected edge counts as correct if it is within about 4 pixels of a human edge (0.0075 of the image diagonal).

## Read the results

When a run finishes, the Evaluation tab shows two tables: the **Overall** mean ± SD of every metric, and the **F1-score by brightness level**. Values are per image.

| Metric | Meaning | Better |
| --- | --- | --- |
| Precision | Share of detected edges that match a human edge | Higher |
| Recall | Share of human edges that the detector found | Higher |
| F1-score | Balance of precision and recall; the main accuracy measure | Higher |
| PSNR (dB) | Pixel-level similarity of the edge map to the human edges | Higher |
| SSIM | Structural similarity of the edge map to the human edges | Higher |
| Processing time (ms) | Time the detector takes per image | Lower |

Each run also saves a folder named after its date and time in `reports\thesis_evaluation`, for example `20261229_013328`.

| File | Contents | Use it for |
| --- | --- | --- |
| `chapter4_tables.docx` | Editable Word tables of the results | Chapter 4 |
| `summary.csv` | Mean and SD, overall and by brightness level | Charts, checking numbers |
| `statistical_tests.csv` | Friedman test, Kendall's W, and Holm-corrected Wilcoxon tests for each pair of detectors | Significance claims |
| `per_image.csv` | One row per image and detector, 4,500 rows for a full run | Your own analysis |
| `sample_1` to `sample_3` `.png` | Example low-light inputs, human edges and each detector's output | Figures |
| `protocol.json` | Every setting, the software versions and the computer used | Chapter 3 |

The official thesis run is `reports\thesis_evaluation\20261229_013328`. Use only folders without `_TEST_ONLY` in their name.

## Troubleshooting

Most problems are fixed by running **setup.bat** again. It repairs the environment and reports what is wrong.

| Problem | Cause | Fix |
| --- | --- | --- |
| "No Python at C:\Users\…\pythonw.exe" when starting | The `.venv` folder was copied from another laptop | Run setup.bat. It rebuilds `.venv`. |
| Double-clicking run_system.bat does nothing | A package is missing, or setup was never run | Run setup.bat and read its messages. |
| setup.bat says "Python 3.11 was not found" | Python 3.11 is not installed, or not on PATH | Install it from python.org with **Add python.exe to PATH** ticked. |
| setup.bat stops with "connection forcibly closed" or "timed out" | The network blocks pypi.org | Check <https://pypi.org> in a browser. If it fails, turn on a VPN such as Cloudflare WARP, run setup.bat again, then turn the VPN off. |
| "No module named 'docx'" or "'scipy'" in the Evaluation tab | The two evaluation packages are not installed | Run setup.bat. |
| The app rejects the BSDS500 folder | The wrong folder level was chosen | Select `BSDS500-master\BSDS500\data`, the folder holding `images` and `groundTruth`. |
| Buttons are greyed out | An evaluation is running | Wait for **COMPLETE**, or click **Stop**. |
| Processing times are much higher than in earlier runs | Other programs, a VPN or battery power slowed the laptop | Close other programs, turn off the VPN, plug in the charger, and run again. |

To check the installation by hand, open a terminal in the project folder and run:

```bat
.venv\Scripts\python.exe -m unittest discover -s tests
```

All 18 tests should pass.
