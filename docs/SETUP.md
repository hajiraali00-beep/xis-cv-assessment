# Setup & Installation Guide

## Requirements
- Python 3.9+
- pip
- Optional CUDA-capable GPU for faster Mask R-CNN training

## Installation
```bash
git clone <your-repo-url>
cd xis-cv-assessment
pip install -r requirements.txt
```

## Step 2 Dataset Preparation
The Roboflow COCO-segmentation export is expected one directory above the project root:

```bash
python training/prepare_coco_splits.py --zip "../Task Project.v1i.coco-segmentation.zip"
```

This creates:
- `dataset/coco/images/`
- `dataset/coco/annotations/train.json`
- `dataset/coco/annotations/val.json`
- `dataset/coco/annotations/test.json`
- `dataset/coco/split_summary.json`

## Step 2 Training
```bash
python training/train_maskrcnn.py --epochs 15 --batch-size 2 --lr 0.005
```

Outputs:
- `models/maskrcnn_book/best.pt`
- `models/maskrcnn_book/last.pt`
- `models/maskrcnn_book/metrics.csv`
- `models/maskrcnn_book/training_config.json`

## Step 2 Inference
```bash
python inference/predict_maskrcnn.py --image dataset/raw/book_001.jpg --weights models/maskrcnn_book/best.pt
```

## Step 3 Measurement
Place measurement photos in `measurement/images/`. Each image should show the
book and the 25 mm checkerboard on the same flat plane.

Run:
```bash
python measurement/measure_book_dimensions.py --square-size-mm 25 --true-width-mm 129 --true-height-mm 198
```

Replace `25`, `129`, and `198` with the actual checkerboard square size,
short-side book measurement, and long-side book measurement if they differ.

Outputs:
- `measurement/results/measurement_results.csv`
- `measurement/results/measurement_summary.json`
- `measurement/results/annotated/`
