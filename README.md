# XIS AI Assessment - Image Segmentation & Metric Measurement

## Project Overview
An end-to-end computer vision pipeline that:
- Calibrates a camera to remove lens distortion
- Trains a custom image segmentation model
- Measures real-world object dimensions (width and height in mm) from images

## Repository Structure
```text
xis-cv-assessment/
calibration/        # Checkerboard images + calibration scripts
dataset/            # Object images, undistorted images, and COCO splits
training/           # Dataset preparation and Mask R-CNN training code
models/             # Training configs, metrics, and saved weights
inference/          # Inference scripts and demo outputs
measurement/        # Pixel-to-mm pipeline and accuracy report
docs/               # All documentation files
requirements.txt    # Python dependencies
README.md           # This file
```

## Quick Start
```bash
pip install -r requirements.txt
python training/prepare_coco_splits.py --zip "../Task Project.v1i.coco-segmentation.zip"
python training/train_maskrcnn.py --epochs 15 --batch-size 2
```

## Step 2 Inference
After training, run:
```bash
python inference/predict_maskrcnn.py --image dataset/raw/book_001.jpg --weights models/maskrcnn_book/best.pt
```

## Step 3 Measurement
```bash
python measurement/measure_book_dimensions.py --square-size-mm 25 --true-width-mm 129 --true-height-mm 198
```

## Steps
- Step 1: Camera Calibration & Data Collection
- Step 2: Model Training & Segmentation (Mask R-CNN ResNet-50 FPN)
- Step 3: Pixel-to-MM Measurement
