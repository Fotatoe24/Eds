# Paliwanag sa Low-Light Edge Detection System

> **Layunin:** Ibigay sa groupmate na nagsusulat ng manuscript ang aktuwal na disenyo, daloy, laman, resulta, at limitasyon ng system ayon sa source code at naka-save na reports.

## 1. Ano ang system?

Ang **Low-Light Edge Detection System** ay desktop application na tumatanggap ng 8-bit low-light image, nagpapakita ng preprocessing stages, at naglalapat ng tatlong classical edge detectors: **Canny, Sobel, at Prewitt**. May Evaluation section din ito para (1) magsanay at mag-evaluate ng tig-isang pixel classifier na gumagaya sa output ng bawat detector, at (2) sukatin ang runtime at dami ng edge pixels ng tatlong detector sa isang folder ng images.

May dalawang magkahiwalay na paraan ng paggamit:

1. **Image detection:** klasikong Canny, Sobel, o Prewitt ang aktuwal na gumagawa ng edge map na ipinapakita at sine-save ng app.
2. **Model training/evaluation:** hiwalay na classifiers ang tinuturuan na gayahin ang output ng mga classical detector. Ang mga classifier na ito ay para sa training at evaluation; hindi sila pagpipilian sa Edge Detection tab at hindi sila ang gumagawa ng normal na single-image output.

> **Mahalagang paglilinaw para sa manuscript:** Huwag ilarawan ang app na gumagamit na ng trained classifier bilang pangunahing edge detector. Sa kasalukuyang GUI, ang mga detector na pinapatakbo para sa output at benchmark ay Canny, Sobel, at Prewitt.

## 2. Data flow

```mermaid
flowchart LR
    A[Image: JPG/JPEG/PNG/BMP/TIF/TIFF] --> B{Input type}
    B -->|Colored| C[Grayscale conversion]
    C --> D[Resize 512 × 512]
    D --> E[Gaussian blur 5 × 5]
    E --> F[Histogram equalization]
    B -->|Already grayscale| G[Keep pixels and size by default]
    F --> H[Choose Canny, Sobel, Prewitt, or compare all]
    G --> H
    H --> I[Otsu threshold → binary edge map]
    I --> J[Display, statistics, optional PNG save]
    K[Dataset folder] --> L[80/20 image split]
    L --> M[Operator-generated pseudo-labels]
    M --> N[Three separate pixel classifiers]
    N --> O[Held-out proxy metrics; save NPZ and JSON]
    K --> P[Run all three fixed detectors per image]
    P --> Q[Runtime and edge-output reports]
```

## 3. Input at preprocessing

- Ang application ay built gamit ang **Python**, **CustomTkinter/Tkinter** para sa desktop interface, **OpenCV** para sa image processing, **NumPy** para sa arrays/model calculations, at **Pillow** para sa pag-display ng images.
- Tumatanggap ang file picker ng `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, at `.tiff`. Nakatuon ang processing sa 8-bit grayscale o color images; tinatanggihan ang ibang bit depth sa halip na tahimik na i-convert.
- Awtomatikong sinusubukang tukuyin ng GUI kung color o grayscale ang larawan. Sa image preprocessor, itinuturing na grayscale ang 3/4-channel image kapag ang pinakamalaking diperensya ng color channels sa bawat pixel ay hindi hihigit sa 8. Maaari ring piliin ng user ang input type sa menu.

### Colored image path

Sa default settings, ganito ang pagkakasunod-sunod:

1. I-convert ang color image sa grayscale gamit ang OpenCV.
2. I-resize sa **512 × 512 pixels** gamit ang area interpolation.
3. Bawasan ang high-frequency noise gamit ang **5 × 5 Gaussian blur** (sigma 0; awtomatiko ang sigma).
4. Gamitin ang **histogram equalization** (`equalizeHist`) upang baguhin ang distribution ng grayscale intensity values.

### Already-grayscale image path

By default, pinananatili ang orihinal na grayscale pixel values at dimensions. May checkbox na **Apply standard preprocessing to grayscale input** para ilapat sa kopya ang resize, Gaussian blur, at histogram equalization. Hindi binabago o ino-overwrite ng preprocessing ang uploaded source file. Ipinapakita ng preprocessing screen ang original, grayscale, blur, at equalization previews; ginagawa rin ang resize stage sa pipeline kahit walang hiwalay na resize preview panel.

May internal na low-light brightness transformation ang preprocessor, ngunit naka-off ito sa default at walang control para rito sa kasalukuyang GUI. Kaya huwag isulat na awtomatikong pinadidilim o pinapaliwanag ng app ang input sa normal na processing.

## 4. Mga edge detector

Lahat ng detector ay tumatanggap ng preprocessed grayscale array. Sinusukat ng bawat detector ang oras sa paligid lamang ng sariling algorithm call.

### Canny

- Ginagamit ang OpenCV `Canny` implementation.
- Nakapirming thresholds: **100** (lower) at **200** (upper).
- Nagbabalik ito ng binary edge map.

### Sobel

- Gumagamit ng **3 × 3 Sobel kernels** upang tantiyahin ang horizontal at vertical intensity gradients.
- Kinukuwenta ang `grad_x` at `grad_y`, kinukuha ang absolute values, at pinagsasama bilang pantay na weighted average: `0.5 × |grad_x| + 0.5 × |grad_y|`.
- Nagbubunga muna ito ng gradient-response image na saka ginagawang binary ng common output step.

### Prewitt

- Gumagamit ng 3 × 3 horizontal at vertical Prewitt kernels.
- Kinukuha ang absolute horizontal at vertical responses at pinagsasama rin sa pantay na 0.5/0.5 weighted average.
- Tulad ng Sobel, gradient-response image muna ito bago gawing binary.

### Common output step pagkatapos ng detector

Pagkatapos ng alinmang detector, gumagamit ang controller ng **Otsu thresholding** upang gawing 0/255 binary image ang response. Para sa Canny, binary na ang output bago pa ang hakbang na ito; para sa Sobel at Prewitt, dito pinaghihiwalay ang edge at non-edge pixels. Ipinapakita ng GUI ang binary map at maaaring i-save ito bilang `output/<image-name>_<algorithm>.png`.

Kinukuwenta rin ng controller ang bilang ng white/edge pixels at **edge density** (`edge_pixels / total_pixels`). Ang runtime field ay oras lamang ng detector call; hindi kasama roon ang file loading, preprocessing, Otsu threshold, GUI rendering, o pag-save ng PNG. Kaya ang runtime ay algorithm execution measurement, hindi end-to-end application time.

## 5. Interface at pangunahing operasyon

May tatlong tab ang application:

1. **Image Preprocessing** — pagpili ng larawan, uri ng input, grayscale preprocessing checkbox, at preview ng processing stages.
2. **Edge Detection** — pagpili ng isang detector o pag-compare ng lahat ng tatlo; ipinapakita ang kanilang binary maps.
3. **Evaluation** — classifier training/validation at dataset-wide benchmark.

Kapag pinili ang isang algorithm, isang output ang nililikha. Kapag pinili ang compare-all, sunod-sunod na pinapatakbo ang tatlong detector para sa parehong input. Ipinapakita ng results text ang runtime, edge-pixel count, at edge density. Hindi accuracy scores ang runtime at edge density.

## 6. Training ng pixel classifiers

Sa Evaluation tab, pipili ang user ng dataset folder at pipindutin ang **Train all 3 + evaluate**. Hinahanap nang recursive ng trainer ang supported image files sa napiling folder at mga subfolder nito, habang nilalaktawan ang mga folder gaya ng `output`, `reports`, `tmp`, virtual environments, at cache folders.

### Dataset at paghahati

- Kasalukuyang laman ng project dataset: **974 colored images + 526 already-grayscale images = 1,500 supported images**.
- Nakadepende sa folder na pinili ang target: 974 kung colored folder, 526 kung grayscale folder, 1,500 kung parent `dataset` folder.
- Para sa buong 1,500-image dataset, hinahalo ang image paths gamit ang fixed random seed **2026**, at hinahati sa antas ng image: **80% training (1,200 images)** at **20% held-out validation (300 images)**.
- Ipinapakita ng kasalukuyang `training_report.json` na nagamit ang lahat ng 1,500 images at walang na-skip.

### Paghahanda ng images at features

Para sa training, kino-convert ang colored images sa grayscale at inilalapat ang 512 × 512 resize, 5 × 5 Gaussian blur, at histogram equalization. Iniiwan naman ang already-grayscale source pixels/dimensions gaya ng normal na grayscale path. Pagkatapos nito, nire-resize sa **128 × 128** ang image para sa compact model input.

Bawat pixel ay inilalarawan ng apat na numerical features:

1. normalized grayscale intensity;
2. absolute horizontal Sobel gradient;
3. absolute vertical Sobel gradient;
4. gradient magnitude.

### Pseudo-labels at tatlong magkakahiwalay na model

Walang human-annotated reference edge masks sa kasalukuyang dataset. Kaya gumagawa ang app ng automated **pseudo-labels** mula sa katumbas na fixed detector:

- Canny classifier → Canny output gamit ang thresholds 100 at 200;
- Sobel classifier → Sobel response na bininarize gamit ang Otsu thresholding;
- Prewitt classifier → Prewitt response na bininarize gamit ang Otsu thresholding.

Ang training code ay nag-aapply din ng Otsu thresholding sa teacher output ng bawat algorithm at dinadala ang target map sa 128 × 128 gamit ang nearest-neighbor interpolation. Bawat classifier ay sinasanay nang hiwalay upang hulaan ang binary edge/non-edge label mula sa apat na feature ng pixel. Para mabawasan ang imbalance ng maraming background pixels, kumukuha ang trainer ng hanggang **256 edge pixels at 256 non-edge pixels kada image kada classifier**.

Ang model type na iniulat ng app ay tatlong magkakahiwalay na **logistic-regression pixel classifiers**. Gumagamit ang implementation ng sigmoid/logistic output at Adam-style gradient updates; nakatakda ang training sa 20 epochs bawat classifier, batch size 8,192, learning rate 0.03, at L2 regularization coefficient na `1e-4`. Hindi ito deep convolutional neural network; apat na pixel features ang input nito.

## 7. Metrics at interpretasyon

Ang predicted edge maps ng bawat classifier ay ikinukumpara lamang sa pseudo-labels mula sa kaparehong operator, para sa held-out validation images:

- **Accuracy** — bahagi ng lahat ng pixels na magkapareho ang predicted at target class. Maaaring magmukhang mataas dahil mas marami ang non-edge/background pixels.
- **Precision** — sa mga pixel na tinawag na edge ng classifier, gaano karami ang edge din sa pseudo-label.
- **Recall** — sa pseudo-label edge pixels, gaano karami ang natukoy ng classifier.
- **F1-score** — harmonic mean ng precision at recall.
- **IoU** — intersection-over-union ng predicted at target edge pixels.
- **PSNR** — decibel score batay sa pooled 8-bit pixel error sa held-out binary edge maps; eksaktong tugma ay infinite PSNR.
- **SSIM** — structural similarity ng predicted at pseudo-label map, ina-average sa held-out images.

> **Limitasyon ng metrics:** Agreement ito sa algorithm-generated labels, hindi accuracy laban sa independently annotated o human-verified ground truth. Kahit hindi kasama sa training ang validation images, ang validation targets ay nililikha pa rin ng parehong teacher operators. Huwag tawaging “ground-truth accuracy” o ipakahulugang pinatutunayan nito kung aling detector ang tunay na pinakatama.

### Pinakahuling naka-save na training results

Ang `output/training_report.json` ay para sa 1,500-image dataset, may 1,200 training at 300 validation images, at 0 skipped images. Naka-save ang sumusunod na proxy results:

| Classifier | Accuracy | Precision | Recall | F1-score | IoU | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canny learner | 76.37% | 23.21% | 55.02% | 32.65% | 19.51% | 6.26 | 0.2988 |
| Sobel learner | 78.60% | 48.49% | 63.43% | **54.96%** | **37.90%** | 6.70 | 0.3409 |
| Prewitt learner | **79.33%** | 45.06% | **64.76%** | 53.14% | 36.19% | **6.85** | **0.3603** |

Sa naka-save na run, pinakamataas ang Prewitt learner sa accuracy, recall, PSNR, at SSIM; pinakamataas naman ang Sobel learner sa precision, F1, at IoU. Classifier-to-pseudo-label comparisons ang mga ito, kaya hindi sapat ang talahanayang ito lamang para magpahayag kung aling classical detector ang pinakamahusay sa human-verified edge quality.

## 8. Dataset benchmark

Ang **Run dataset benchmark** ay hiwalay sa model training. Para sa bawat supported image sa napiling folder at subfolders nito, tinutukoy ang image type at pinapatakbo ang Canny, Sobel, at Prewitt. Hindi ito nagsasanay ng classifier at hindi ito sumusukat ng accuracy.

Bawat benchmark run ay gumagawa ng timestamped folder sa `reports/dataset_benchmarks/` na may:

- `per_image.csv` — image path, image type, algorithm, output dimensions, runtime, edge-pixel count, edge density, at processing status/error;
- `summary.csv` — bilang ng images at mean/median runtime at mean edge-pixel count/density kada algorithm;
- `benchmark.json` — dataset path, supported/processed/failed image counts, target count, detector list, measurements, at mga error.

Ang pinakahuling naka-save na benchmark ay para sa `already_low_light_grayscale_images`: **526/526 processed, 0 failed**. Sa run na iyon, ang mean detector runtimes ay Canny 0.000754 s, Sobel 0.001759 s, at Prewitt 0.001740 s bawat image. Nakasalalay ang mga oras sa hardware, image size, at runtime conditions; huwag ituring ang iisang run bilang universal speed guarantee. Hindi rin kasama sa runtime ang preprocessing at ibang application overhead.

## 9. Mga file at folder sa project

| File/folder | Gamit |
|---|---|
| `main.py` | Entry point na gumagawa at nagpapatakbo ng desktop application. |
| `run_system.bat` | Windows launcher na gumagamit ng `.venv\Scripts\pythonw.exe`. |
| `src/gui.py` | CustomTkinter interface, input selection, preview, tabs, at pag-update ng results. |
| `src/preprocess.py` | Image type detection at preprocessing pipeline. |
| `src/controller.py` | Nag-uugnay sa preprocessor, detectors, binarization, at output statistics. |
| `src/canny.py`, `src/sobel.py`, `src/prewitt.py` | Implementations/wrappers ng tatlong detector. |
| `src/trainable_edge_model.py` | Pseudo-label creation, training split, classifier training, metrics orchestration, at model/report saving. |
| `src/evaluation_metrics.py` | Accuracy, precision, recall, F1, IoU, PSNR, at SSIM calculations. |
| `src/dataset_benchmark.py` | Folder-wide detector benchmark at CSV/JSON report generation. |
| `dataset/colored_low_light_images/` | 974 colored low-light source images. |
| `dataset/already_low_light_grayscale_images/` | 526 already-grayscale low-light source images. |
| `output/` | Sample edge-map PNGs, trained model bundle, at training report. |
| `output/trained_algorithm_models.npz` | Kasalukuyang bundle ng weights/biases at metadata para sa tatlong learner models. |
| `output/training_report.json` | Training protocol, counts, pseudo-label descriptions, metrics, at skipped-image details. |
| `reports/dataset_benchmarks/` | Timestamped results ng dataset runtime benchmark. |
| `README.md` | Setup, processing, training, at benchmark overview. |
| `DEFENSE_ACCURACY_GUIDE.md` | Maikling paliwanag ng metrics at tamang paglalahad sa defense. |
| `requirements.txt` | Pinned Python dependencies: CustomTkinter, NumPy, OpenCV, at Pillow. |

Mayroon ding mas lumang `output/trained_edge_model.npz` at sample na `*_Trained Model.png`. Hindi sila tinutukoy ng kasalukuyang active training path: ang kasalukuyang trainer ay nagsusulat sa `trained_algorithm_models.npz`, at wala sa kasalukuyang GUI ang gumagamit ng learner model bilang detector option. Huwag ipagkamali ang lumang artifact bilang kasalukuyang model output.

## 10. Mabilis na run procedure

1. Patakbuhin ang `run_system.bat` (o patakbuhin ang `main.py` gamit ang project Python environment).
2. Pumili ng low-light image; susubukan ng app na tukuyin kung colored o grayscale.
3. Suriin ang preprocessing preview. Para sa grayscale input, piliin lamang ang checkbox kung kailangang ilapat ang resize/blur/equalization.
4. Sa Edge Detection tab, pumili ng Canny/Sobel/Prewitt at pindutin ang **Run selected**, o piliin ang **Compare all algorithms**.
5. Sa Evaluation tab, pumili ng dataset folder. Gamitin ang **Train all 3 + evaluate** para sa classifiers at proxy metrics, o **Run dataset benchmark** para sa runtime at edge-output measurements.

## 11. Maaaring i-adapt na manuscript paragraph (English)

> The developed Low-Light Edge Detection System is a Python desktop application with a CustomTkinter graphical interface. It accepts supported 8-bit image files and provides separate processing paths for colored low-light images and images that are already grayscale. By default, colored images are converted to grayscale, resized to 512 × 512 pixels, smoothed using a 5 × 5 Gaussian filter, and enhanced through histogram equalization. Already-grayscale images retain their original pixels and dimensions unless the user enables optional preprocessing. The system applies Canny edge detection with thresholds of 100 and 200, a 3 × 3 Sobel operator, or a 3 × 3 Prewitt operator. The detector responses are converted to binary edge maps using Otsu thresholding. The application displays and can save the resulting maps, while recording detector runtime, edge-pixel count, and edge density.

> The system also includes a separate training and evaluation workflow consisting of three logistic-regression pixel classifiers, one for each classical detector. The current dataset contains 1,500 images (974 colored and 526 grayscale). Images are divided into training and held-out validation sets using an 80:20 image-level split. Each classifier is trained using four pixel features—grayscale intensity, absolute horizontal gradient, absolute vertical gradient, and gradient magnitude—and pseudo-labels generated by its corresponding fixed edge detector. Accuracy, precision, recall, F1-score, IoU, PSNR, and SSIM therefore quantify agreement with these operator-generated labels rather than performance against human-annotated ground truth. A separate dataset benchmark reports per-image detector runtime and edge-output statistics; it does not train the classifiers or measure edge-detection accuracy.

I-verify at iakma ang pangalan ng institution, research design, device specifications, at anumang methodology details na wala sa code bago ito ilagay sa final manuscript.
