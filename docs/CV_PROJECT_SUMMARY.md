# XIS Computer Vision Measurement Pipeline

## Project Type
AI / Computer Vision technical assessment project focused on instance
segmentation, camera calibration, and real-world metric measurement.

## Summary
Built an end-to-end computer vision pipeline that segments a physical book from
images and estimates its real-world width and height in millimetres using a
checkerboard reference target and calibrated camera imagery.

## What I Did
- Created a structured computer vision project repository with calibration,
  dataset, training, inference, measurement, and documentation modules.
- Performed intrinsic camera calibration using OpenCV checkerboard calibration.
- Prepared a custom Roboflow COCO-segmentation dataset for a book object.
- Trained a Mask R-CNN ResNet-50 FPN instance segmentation model on Google
  Colab with GPU acceleration.
- Built calibrated inference that undistorts images before segmentation.
- Implemented a pixel-to-mm measurement pipeline using checkerboard corner
  detection, homography estimation, segmentation masks, and minimum-area
  rectangle geometry.
- Produced training metrics, measurement accuracy tables, annotated visual
  outputs, and professional documentation.

## Technical Stack
- Python
- OpenCV
- PyTorch
- Torchvision
- Mask R-CNN
- COCO segmentation annotations
- Roboflow
- Google Colab GPU
- NumPy / Pillow / pycocotools

## Model Results
- Model: Mask R-CNN ResNet-50 FPN
- Dataset: 70 labelled images, 1 class (`book`)
- Split: 49 train / 14 validation / 7 test
- Final train loss: 0.1158
- Final validation loss: 0.1257
- Mean mask IoU: 0.8083
- mAP@0.5: 0.5929
- mAP@0.5:0.95: 0.5483
- Precision: 0.7368
- Recall: 1.0000
- F1 score: 0.8485

## Measurement Results
The measurement pipeline was tested on 10 images containing the book and a
checkerboard reference target.

- Ground truth dimensions: 129 mm x 198 mm
- Mean confidence: 0.9194
- Width MAE: 4.40 mm
- Height MAE: 2.36 mm
- Width MPE: 3.41%
- Height MPE: 1.19%

## Key Engineering Points
- Used camera undistortion before measurement to reduce distortion-related
  pixel errors.
- Used checkerboard homography instead of a single global pixel/mm ratio to
  handle mild perspective changes.
- Selected Mask R-CNN instead of YOLO/Roboflow models to satisfy the assessment
  model-selection constraint.
- Saved reproducible scripts and metrics for dataset preparation, training,
  inference, and measurement.

## Repository Artifacts
- `calibration/calibration_params.json`
- `training/train_maskrcnn.py`
- `inference/predict_maskrcnn.py`
- `measurement/measure_book_dimensions.py`
- `models/maskrcnn_book/best.pt`
- `models/maskrcnn_book/metrics.csv`
- `measurement/results/measurement_results.csv`
- `docs/TRAINING_REPORT.md`
- `docs/MEASUREMENT_REPORT.md`
