# Gabay para sa model training at panel defense

## I-train at i-evaluate ang model

1. Sa Evaluation tab, piliin ang dataset folder.
2. Piliin ang **Train all 3 + evaluate**. Gumagamit ang app ng 80% ng images para sa training at 20% para sa held-out validation; magkakahiwalay ang images sa dalawang split.
3. Gumagawa ang app ng magkakahiwalay na pseudo-labels gamit ang Canny, Sobel, at Prewitt, at nagsasanay ng tig-isang pixel classifier para matutunang gayahin ang bawat operator.
4. Ipakita ang training at validation image counts, target ng napiling folder, at Accuracy, Precision, Recall, F1-Score, IoU, PSNR, at SSIM ng bawat classifier sa Evaluation page.

## Ano ang ibig sabihin ng metrics

- **Accuracy:** bahagi ng pixels na magkapareho ang edge/non-edge classification.
- **Precision:** bahagi ng predicted edge pixels na edge din sa pseudo-label.
- **Recall:** bahagi ng pseudo-label edges na natukoy ng model.
- **F1-Score:** harmonic mean ng Precision at Recall.
- **IoU:** intersection ng predicted at pseudo-label edges na hinati sa union nila.
- **PSNR:** image-level error na ipinapahayag sa decibels; dito, pinagsasama ang pixel error ng lahat ng held-out binary edge maps. Mas mataas ang score kapag mas malapit ang prediction sa pseudo-label. Ang eksaktong tugma ay ∞ dB.
- **SSIM:** structural similarity ng predicted edge map at pseudo-label; ini-average ang score sa held-out images. Mas mataas ang score kapag mas magkahawig ang lokal na pattern.

## Limitasyon na dapat sabihin nang malinaw

Ang target labels ay awtomatikong ginagawa ng katumbas na fixed operator, kaya proxy agreement at similarity scores ang metrics. Ipinapakita ng mga ito kung gaano natutunan ng bawat classifier gayahin ang Canny, Sobel, o Prewitt sa held-out images. Hindi ito human-verified edge accuracy at hindi nito pinatutunayan na tama ang teacher operator.

May **1,500** supported source images sa kasalukuyang `dataset` folder: 974 colored at 526 grayscale. Ang target sa Evaluation page at Dataset Benchmark ay ayon sa napiling folder: 974 para sa colored at 526 para sa grayscale. Kung parent folder ang piliin, 1,500 ang combined target.

## Maikling pahayag sa panel

> “Nag-train po kami ng magkakahiwalay na pixel classifier para sa Canny, Sobel, at Prewitt gamit ang low-light image dataset namin. Dahil wala pa kaming human-annotated edge labels, pseudo-labels mula sa bawat fixed operator ang ginamit naming targets. Ang Accuracy, Precision, Recall, F1-Score, at IoU ay sumusukat sa pixel agreement; ang PSNR at SSIM naman ay sumusukat sa error at structural similarity ng predicted maps sa pseudo-labels sa held-out images. Proxy scores po ang mga ito at hindi human-ground-truth accuracy. May 1,500 po kaming images sa kabuuan: 974 colored at 526 grayscale; ipinapakita rin ng app ang target batay sa folder na pinili.”

Kung human-ground-truth accuracy ang kailangan sa thesis, maghanda at magpa-review muna ng reference edge masks, saka gamitin ang mga iyon sa hiwalay na final evaluation.
