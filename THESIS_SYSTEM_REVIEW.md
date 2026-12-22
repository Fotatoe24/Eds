# Thesis vs. System Review

**Thesis:** "Comparative Evaluation of Canny, Sobel, and Prewitt Edge Detection Algorithms on Low-Light Grayscale Images" (manuscript draft, November 2026)
**System reviewed:** Low-Light Edge Detection System (this project folder)
**Review date:** December 22, 2026

---

## Summary

The system works and matches the manuscript on its tools, detectors, preprocessing steps and timing method. But four gaps would be hard to defend in front of a panel:

1. **No ground truth.** The manuscript promises manually annotated, verified edge maps for all 1,500 images. None exist, so the system cannot measure the accuracy of Canny, Sobel or Prewitt.
2. **Duplicate images.** Only **956 of the 1,500 images are unique**. The manuscript says duplicates will be removed.
3. **Uneven preprocessing.** The low-light transformation is turned off, and grayscale images skip preprocessing by default. So all images are not processed "under identical conditions".
4. **Chapter 4 doesn't match the current app.** Its screenshots and tables come from an older version with features the current app does not have.

---

## 1. What matches

| Manuscript | System | Status |
|---|---|---|
| Python, OpenCV, NumPy | Used throughout `src/` | ✅ Matches |
| Canny, Sobel, Prewitt on the same input | `src/canny.py`, `src/sobel.py`, `src/prewitt.py` | ✅ Matches |
| Grayscale → resize 512×512 → Gaussian blur → histogram equalization | `src/preprocess.py`, 5×5 Gaussian kernel | ✅ Matches for colored images |
| Processing time measured on the detector step only | `time.perf_counter()` around the detector call only | ✅ Matches. State this explicitly in Chapter 4 |
| Precision, Recall, F1, PSNR, SSIM | `src/evaluation_metrics.py` | ⚠️ Implemented, but not against the reference the manuscript describes (see 2.1) |
| 1,500 images | 1,500 files in `dataset/` | ⚠️ Only 956 are unique (see 2.2) |
| Results traceable to system records | `output/training_report.json` and `reports/dataset_benchmarks/*` hold the results | ✅ Matches |

---

## 2. Major issues

### 2.1 No ground-truth edge maps, so the system measures something else

**Manuscript says:**
- Objective 1: "establish corresponding manually annotated and verified ground-truth edge maps for evaluation."
- Scope and Limitations: Precision, Recall and F1 will be computed "with the manually annotated and verified ground-truth edge map corresponding to the same input image."
- Chapter 3, Data Analysis Plan: these three measures "will only be calculated using manually annotated, verified, and spatially aligned ground-truth maps."

**System does:**
- There are no annotated edge maps anywhere in the project.
- The Evaluation tab trains **three logistic-regression pixel classifiers**. Each one learns to imitate one detector's output (a "pseudo-label").
- The reported Accuracy, Precision, Recall, F1, IoU, PSNR and SSIM measure **how well each classifier copies its detector**. They do not measure how accurate the detector is.

**Why it matters:**
- The manuscript never mentions training classifiers, so the panel will see an unexplained method.
- Detector accuracy cannot be measured without a reference that is independent of the detectors. Scoring a detector against its own output always gives 1.0.
- **Internal contradiction:** Objective 3 says "algorithm-generated reference edge maps", while Objective 1 and the Scope say "manually annotated" maps.

**Latest classifier results**, from `output/training_report.json`: 1,200 training images, 300 validation images, seed 2026.

| Classifier copying | Accuracy | Precision | Recall | F1 | IoU | PSNR (dB) | SSIM |
|---|---|---|---|---|---|---|---|
| Canny | 76.37% | 23.21% | 55.02% | 32.65% | 19.51% | 6.26 | 0.2988 |
| Sobel | 78.60% | 48.49% | 63.43% | 54.96% | 37.90% | 6.70 | 0.3409 |
| Prewitt | 79.33% | 45.06% | 64.76% | 53.14% | 36.19% | 6.85 | 0.3603 |

These numbers are valid only as agreement scores between each classifier and its detector. They should not appear in the thesis as accuracy of Canny, Sobel or Prewitt.

### 2.2 Duplicate images, and the dataset source can't be traced

I checked every image file by content hash (MD5):

| Folder | Files | Unique images | Duplicate copies |
|---|---|---|---|
| `colored_low_light_images` | 974 | **488** | 486 |
| `already_low_light_grayscale_images` | 526 | **468** | 58 |
| **Total** | **1,500** | **956** | **544** |

- `dataset/image_rename_manifest.csv` lists 545 original filenames containing "Copy", for example `2 - Copy.png`, renamed to `color_low_light_0001.png`.
- Chapter 3 says "Duplicate, corrupted, or unreadable files will be excluded and replaced where possible so that the final number of valid input images is 1,500." The current dataset does not meet that condition.
- **The validation scores are inflated.** The 80/20 split is made by file, so copies of the same image can end up in both training and validation. The model is then partly tested on images it has already seen.
- **The source doesn't match.** The manuscript says the images come from the **LOL dataset**, and Figure 6 shows LOL-style paths such as `our485/...`. The original filenames in the manifest (`2.png`, `2 - Copy.png`) give no sign of LOL. Chapter 3 itself says "The exact source and selection procedure must be reported in the final manuscript."

### 2.3 Preprocessing is not the same for every image

**Manuscript says:** colored images are converted into low-light grayscale images with a **low-light transformation**, and "the same image conversion and preprocessing procedures will be applied to all selected images."

**System does:**
- A low-light transformation exists in the code. `ImagePreprocessor.low_light_transform` in `src/preprocess.py` halves brightness with a factor of 0.5, but it is **turned off by default** (`"low_light_transformation": False`).
- Images in the grayscale folder are **left unchanged by default**: no resize, blur or equalization. The app has a checkbox to apply preprocessing to them.
- Colored images get the full pipeline. The two folders are therefore processed differently.
- The title says "Low-Light **Grayscale** Images", but 974 of the 1,500 files are colored.

### 2.4 Chapter 4 doesn't match the current app

| Manuscript | Current system |
|---|---|
| Fig. 10–11: "Choose annotated reference" button, "Quick Use / Research Validation" tabs | Not present |
| Tables 1 and 3: Pixel Accuracy, Exact F1, Boundary F1 | Not computed |
| Fig. 11 / Table 3: automatic Laplacian reference | Not present |
| Fig. 6: standalone `main.py` showing results in `cv2.imshow` windows | The app is a customtkinter GUI (`src/gui.py`) |
| Fig. 6 code: Canny thresholds **50 / 150** | System uses **100 / 200** (`src/canny.py`) |
| Fig. 6 code: Sobel/Prewitt output not binarized | System binarizes with Otsu thresholding (`src/controller.py`) |

**The Table 1 reference was biased toward Canny.** Fig. 10 shows the selected "annotated reference" was `color_low_light_0001_canny_draft.png`, which looks like a Canny output used as the reference. That explains Canny's near-perfect Boundary F1 of 0.9994. A panel that notices this will question every result in that table.

### 2.5 The statistics don't follow the analysis plan

| Data Analysis Plan (Ch. 3) | System |
|---|---|
| Per-image Precision, Recall, F1, PSNR, SSIM and time for every image | The per-image CSV (`reports/dataset_benchmarks/*/per_image.csv`) records only runtime, edge-pixel count and edge density |
| Dataset summary = average of per-image values, **plus standard deviation** | Classifier metrics pool all pixels together; PSNR is pooled; no standard deviation |
| Report the number of valid records per metric, and any exclusions | Image counts are reported; no exclusion log |

**Latest speed benchmark** (526 grayscale images, `reports/dataset_benchmarks/20261117_005131_396936/summary.csv`):

| Detector | Mean runtime (s) | Median runtime (s) | Mean edge density |
|---|---|---|---|
| Canny | 0.000754 | 0.000367 | 16.85% |
| Sobel | 0.001759 | 0.000274 | 25.03% |
| Prewitt | 0.001740 | 0.000235 | 21.54% |

The colored folder and the full 1,500-image set have no matching benchmark run on this machine, and no run reports a standard deviation.

---

## 3. Manuscript-only issues

### 3.1 Draft notes left in the text
These read as review instructions, not thesis content. Rewrite or remove them before submission:
- Ch. 2, Sun and Shakhor (2024): "…therefore, no unsupported numerical values were added to this paragraph."
- Ch. 3: "The exact source and selection procedure must be reported in the final manuscript."
- Ch. 4, throughout: "These preliminary values must be replaced…", "Missing results must not be estimated, extrapolated, or fabricated", "otherwise, remove this subsection from the final results chapter", "Before final submission, verify…".

### 3.2 Wording and definition errors
- **PSNR definition (Definition of Terms):** "Higher PSNR values generally indicate image distortion…" should be "indicate **less** image distortion".
- **The word "low" is missing** in many places, for example:
  - Ch. 1: "Light pictures usually have less brightness" → "Low-light pictures…"
  - Ch. 1: "methods that work well in lighting" → "…in low lighting"
  - Ch. 1: "how the different edge detection methods work in light" → "…in low light"
  - Ch. 1: "when there is not light" → "when there is little light"
  - Definition of Terms: "A grayscale image with illumination and limited visibility" → "…with **low** illumination…"
- Chapter 1 has run-on sentences with missing commas, for example "simple work fast and are easy to use" and "dividing the image into parts getting important features recognizing objects following objects". The English in Chapter 1 and the start of Chapter 3 reads much rougher than in Chapter 2.

### 3.3 References
- **Cited in the text but missing from the reference list:** Li et al. (2021), Muntarina et al. (2023), Guo et al. (2023), Jian et al. (2021), Prasetyo et al. (2023), Maksimovic et al. (2024), Kumar et al. (2023), O'Sullivan et al. (2024, two studies), Zheng et al. (2022), Wang et al. (2022), Li et al. (2025), Pinastawa et al. (2024), Fadzli et al. (2024), and "a 2025 practical study" that has no author.
- **Listed twice:** Deshmukh & Vibhute (2020), Guo et al. (2020), Nandi (2021), Rasheed et al. (2023), Wang et al. (2020), Yang et al. (2022), Zhang et al. (2021).
- **Needs checking:** I did not verify the references online, but several look suspicious. The same small set of author names (Rasheed, Yang, Bedi, Wang, Liu, Kim, Jing, Xu, Sun) appears across many unrelated journals. Zero-DCE (Guo et al.) was published at CVPR 2020, while the follow-up Zero-DCE++ appeared in IEEE TPAMI in 2021. The listed citation (TPAMI 42(12), 2020) does not match either. **Confirm that every reference exists, and record a DOI or URL for each, before submission.**

### 3.4 Incomplete sections
- Appendices A–G (source code, evaluation tool, user's guide, screen layouts, test results, request letter, CV) are empty.
- Chapter 5 has recommendations but no summary of findings or conclusions.
- Some table-of-contents page numbers don't match the pages (for example, References is listed as page 61 but starts on page 62).
- The table of contents lists "Evaluation of the Software Quality in terms of Reliability" (p. 46), but that section holds only placeholder instructions.
- The requirements section lists Matplotlib, but the system doesn't use it.

---

## 4. What the system does that the manuscript doesn't describe

These features exist in the system but are missing from the manuscript. Either document them or remove them:
- **Trained pixel classifiers**: three logistic-regression models with four inputs per pixel (intensity, horizontal gradient, vertical gradient, gradient magnitude), images at 128×128 pixels, 20 training passes per model, seed 2026.
- **IoU**: reported by the system but not defined in the manuscript.
- **Dataset benchmark**: runtime, edge-pixel count and edge density per image, saved as CSV and JSON.
- **Otsu binarization** of Sobel and Prewitt output before comparison.

---

## 5. Recommended actions, in priority order

| # | Action | Effort | Who |
|---|---|---|---|
| 1 | **Decide how accuracy will be measured** (see options below) | Decision | Team + adviser |
| 2 | **Remove duplicate images.** Either report 956 unique images or replace the 544 copies with new unique images, then retrain with no duplicate in both training and validation | Small | Code + data |
| 3 | **Apply one preprocessing procedure to every image,** including the low-light transformation if the manuscript keeps it | Small | Code |
| 4 | **Report per-image metrics with mean ± standard deviation,** as promised in Ch. 3 | Small | Code |
| 5 | **Run the benchmark on all three folder choices** (colored, grayscale, combined) and archive the reports | Small | Run app |
| 6 | **Regenerate every Chapter 4 figure and table** from the current system, and remove the Canny-draft reference result | Medium | Manuscript |
| 7 | **Fix the definitions, missing words, draft notes and references** | Medium | Manuscript |
| 8 | **Fill in the appendices and write the conclusions** | Medium | Manuscript |

### Options for item 1

**Option A: Use real ground truth (keeps the current objectives).**
- *Fastest route:* use a public dataset that comes with human-drawn edge maps, such as **BSDS500**. Darken its images with the system's existing low-light transformation, then score Canny, Sobel and Prewitt directly against the human maps. This also fits the manuscript's own method of converting normal images into low-light images.
- *Alternative:* hand-annotate a smaller, documented subset (for example 100 images) and reduce the accuracy claims to that subset.

**Option B: Change the objectives (no ground truth needed).**
- Remove the claims about manually annotated ground truth.
- Present the study as a comparison of processing time, edge density, how much the three detectors agree with each other, and visual quality.
- If the classifiers stay, describe them in Chapter 3 as a learnability or proxy experiment, not as accuracy.

Whichever option is chosen, the Objectives, Scope, Chapter 3 and Chapter 4 must all describe the same evaluation.
