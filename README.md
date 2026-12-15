# MSP Field Robot Lab
Learn how a field robot measures plants and how a segmentation model handles a change of date.

1. [Open Lab 0 in Colab · Sensor maths](https://colab.research.google.com/github/Facuriy/msp-field-robot-course/blob/main/00_sensor_maths.ipynb)
   Predict ground sampling distance, overlap and depth. Check each answer with Python.
2. [Open Lab 1 in Colab · Weed segmentation](https://colab.research.google.com/github/Facuriy/msp-field-robot-course/blob/main/01_weed_segmentation_lab.ipynb)
   Choose a GPU runtime and run the cells in order. Compare a colour threshold with a small U-Net, then test what changes when you hold out a whole date.

## What you train on

Each of four acquisition dates (A to D) contributes three watermarked crops of 160 × 128 pixels. Each PNG mask uses 0 for soil, 1 for maize and 2 for weeds. Crops were selected to include all three classes. The watermark appears only in the RGB image.

With nine training examples and three test examples per split, a single image can change the score substantially. Report the per-date scores, inspect one mistake and consider how selection and watermarking might affect the results. These exercises cannot establish performance in a new field.

## Credit and permissions

© 2026 Facundo R. Ispizua Yamati. Annotations by J. Jensen, Institute of Sugar Beet Research.
The [educational data terms](DATA_AND_IMAGE_RIGHTS.md) cover the images, masks and manifest. The [MIT licence](LICENSE) covers the code and original teaching text.
