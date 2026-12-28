# Dataset

**BSDS500 is the thesis dataset.** Download it as described in the main [README](../README.md) and extract it into `dataset/BSDS500/`. In the app, select `dataset/BSDS500/data`, the folder that holds `images` and `groundTruth`. Git ignores this folder.

The evaluation uses all 500 BSDS500 scenes. Each scene is made into three low-light versions (50%, 30% and 15% brightness, with sensor noise), giving 1,500 test images. Each one is scored against the human-drawn edges of its scene.

## Older image folders

`colored_low_light_images/` and `already_low_light_grayscale_images/` hold the images collected earlier. They have no human-drawn edges, and many of them are duplicates, so **they are no longer used for results**. They can still be opened in the app for single-image demonstrations. Git ignores the image files.
