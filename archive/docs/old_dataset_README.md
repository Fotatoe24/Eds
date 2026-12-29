# Dataset folders

- `colored_low_light_images` contains the colored low-light source images.
- `already_low_light_grayscale_images` contains the grayscale low-light source images.

Current supported-image inventory: 974 colored and 526 grayscale, 1,500 total. Grayscale filenames are numbered sequentially from `grayscale_low_light_0001` through `grayscale_low_light_0526`.

The training workflow creates pseudo-labels separately with Canny, Sobel, and Prewitt, then fits one small pixel classifier for each algorithm. It uses an image-level 80/20 train/validation split. The displayed Accuracy, Precision, Recall, F1-Score, and IoU compare each classifier with its matching labels. PSNR and SSIM also measure the predicted edge maps' similarity to those labels. These scores do not represent human-ground-truth accuracy. To report human-ground-truth edge accuracy, prepare and review separate reference edge masks.
