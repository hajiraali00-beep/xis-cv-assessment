# Model Training Report

## Status
Step 2 training has been completed on Google Colab using a Tesla T4 GPU. The
repository contains the trained checkpoint, metrics log, inference script, and
annotated prediction output.

## Model Selection
- **Architecture:** Mask R-CNN with ResNet-50 FPN backbone
- **Library:** PyTorch / Torchvision
- **Reasoning:** Mask R-CNN is a standard two-stage instance segmentation model
  that predicts object boxes, class scores, and pixel masks. It satisfies the
  assessment requirement to use an architecture other than Roboflow models and
  Ultralytics YOLO models.
- **Classes:** `background`, `book`

## Dataset
- **Source:** Roboflow COCO-segmentation export
- **Object:** Book
- **Images:** 70
- **Annotations:** 70 instance masks
- **Split:** 70% train / 20% validation / 10% test
- **Prepared output:** `dataset/coco/`

Prepare the split:
```bash
python training/prepare_coco_splits.py --zip "../Task Project.v1i.coco-segmentation.zip"
```

## Training Configuration
Default command:
```bash
python training/train_maskrcnn.py --epochs 15 --batch-size 2 --lr 0.005
```

Default hyperparameters:
- Epochs: 15
- Batch size: 2
- Optimizer: SGD
- Learning rate: 0.005
- Momentum: 0.9
- Weight decay: 0.0005
- LR scheduler: StepLR every 5 epochs, gamma 0.1
- Augmentation: random horizontal flip with probability 0.5
- Input size: Roboflow export images at 432 x 432

## Evaluation Metrics
The training script writes validation metrics after each epoch to
`models/maskrcnn_book/metrics.csv`:
- train loss
- validation loss
- mean mask IoU
- mAP@0.5
- mAP@0.5:0.95
- precision
- recall
- F1

Final validation metrics from epoch 15:

| Metric | Value |
|---|---:|
| Train loss | 0.1158 |
| Validation loss | 0.1257 |
| Mean mask IoU | 0.8083 |
| mAP@0.5 | 0.5929 |
| mAP@0.5:0.95 | 0.5483 |
| Precision | 0.7368 |
| Recall | 1.0000 |
| F1 | 0.8485 |

The loss curves show rapid convergence in the first five epochs, followed by a
stable plateau. Recall is high on the validation split, while precision is lower
because the model sometimes predicts multiple overlapping masks for the same
book. The inference script keeps the highest-confidence detection by default for
the final single-object demo.

## Model Artifacts
- Best checkpoint: `models/maskrcnn_book/best.pt`
- Metrics log: `models/maskrcnn_book/metrics.csv`
- Annotated inference output: `inference/output_maskrcnn.jpg`

## Inference
The inference script undistorts the input image using the Step 1 calibration
parameters before running segmentation:

```bash
python inference/predict_maskrcnn.py --image dataset/raw/book_001.jpg --weights models/maskrcnn_book/best.pt --top-k 1
```

The annotated output is saved to `inference/output_maskrcnn.jpg`.

## Limitations
- The dataset is small at 70 images, so reported metrics should be interpreted
  as validation evidence rather than production-level generalization.
- The current model is trained for a single class (`book`) and should be
  retrained if a different target object is selected.
- Step 3 measurement still needs a pixel-to-mm conversion pipeline and physical
  accuracy validation.
