# Dataset Card

## Object
- **Name:** Book ("A Thousand Splendid Suns" by Khaled Hosseini)
- **Approximate Real Dimensions:** 198mm × 129mm × 18mm
- **Justification:** Rigid flat object, clear rectangular edges, high contrast cover,
  easy to segment, always available, distinct appearance across angles

## Collection
- **Camera:** Mobile phone camera (same device used for calibration)
- **Total Raw Images:** 70
- **All images undistorted** using `calibration_params.json` before use

## Augmentation Strategy
Images generated from 1 base photograph using:
- Rotations: -45° to +45°
- Zoom levels: 0.6× to 1.6×
- Brightness variation: 0.4× to 1.6×
- Horizontal flips
- Perspective warps (left, right, top, bottom)
- Gaussian noise injection (σ = 5–40)
- Gaussian blur (kernel 3–13)
- Positional shifts
- Combined transformations

## Dataset Splits
| Split | Count | Percentage |
|---|---|---|
| Train | 49 | 70% |
| Validation | 14 | 20% |
| Test | 7 | 10% |
| **Total** | **70** | **100%** |

## Labelling
- **Tool:** Roboflow (Instance Segmentation)
- **Type:** Polygon segmentation masks
- **Classes:** 1 (`book`)
- **Export Format:** COCO JSON
