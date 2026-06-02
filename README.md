# XIS AI Assessment — Image Segmentation & Metric Measurement

## Project Overview
An end-to-end computer vision pipeline that:
- Calibrates a camera to remove lens distortion
- Trains a custom image segmentation model
- Measures real-world object dimensions (width & height in mm) from images

## Repository Structure
```
xis-cv-assessment/
├── calibration/        # Checkerboard images + calibration scripts
├── dataset/            # Object images (raw + undistorted) + labels
├── models/             # Training configs and saved weights
├── inference/          # Inference scripts and demo outputs
├── measurement/        # Pixel-to-mm pipeline and accuracy report
├── docs/               # All documentation files
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Quick Start
```bash
pip install -r requirements.txt
```

## Steps
- Step 1: Camera Calibration & Data Collection
- Step 2: Model Training & Segmentation
- Step 3: Pixel-to-MM Measurement
