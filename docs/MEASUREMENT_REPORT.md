# Measurement Report

## Status
Step 3 measurement pipeline has been implemented and run on 10 measurement
images containing the book and a checkerboard reference target.

## Methodology
The measurement pipeline uses:
- Step 1 camera calibration parameters from `calibration/calibration_params.json`
- Checkerboard reference with `9x7` inner corners
- Checkerboard square size of `25 mm`
- Trained Mask R-CNN checkpoint from `models/maskrcnn_book/best.pt`
- Homography-based conversion from image pixels to checkerboard-plane
  millimetres

For each image:
1. The input image is undistorted using the stored intrinsic camera matrix and
   distortion coefficients.
2. Checkerboard corners are detected using OpenCV `findChessboardCornersSB`.
3. A homography maps image coordinates onto the checkerboard plane in
   millimetres.
4. Mask R-CNN predicts the book segmentation mask.
5. The book mask contour is transformed into millimetre coordinates.
6. `cv2.minAreaRect` estimates the short side and long side of the book.

This approach is stronger than a single scalar `pixels_per_mm` ratio because it
handles mild perspective changes as long as the book and checkerboard are on the
same flat plane.

## Run Command
```bash
python measurement/measure_book_dimensions.py --true-width-mm 129 --true-height-mm 198
```

Outputs:
- Results CSV: `measurement/results/measurement_results.csv`
- Summary JSON: `measurement/results/measurement_summary.json`
- Annotated images: `measurement/results/annotated/`

## Measurement Results
The 10-image run produced the following measured dimensions:

| Image | Width (mm) | Height (mm) | Confidence |
|---|---:|---:|---:|
| measurement_01.jpg.jpeg | 155.28 | 247.73 | 0.91 |
| measurement_02.jpg.jpeg | 154.26 | 249.00 | 0.90 |
| measurement_03.jpg.jpeg | 152.97 | 248.39 | 0.90 |
| measurement_04.jpg.jpeg | 154.12 | 247.40 | 0.89 |
| measurement_05.jpg.jpeg | 154.16 | 248.68 | 0.93 |
| measurement_06.jpg.jpeg | 154.16 | 248.68 | 0.93 |
| measurement_07.jpg.jpeg | 160.72 | 255.85 | 0.95 |
| measurement_08.jpg.jpeg | 165.33 | 257.41 | 0.93 |
| measurement_09.jpg.jpeg | 160.25 | 251.94 | 0.92 |
| measurement_10.jpg.jpeg | 155.31 | 250.55 | 0.93 |

Aggregate measured output:

| Metric | Value |
|---|---:|
| Mean width | 156.66 mm |
| Width standard deviation | 4.04 mm |
| Mean height | 250.56 mm |
| Height standard deviation | 3.48 mm |
| Mean model confidence | 0.92 |

## Accuracy Analysis
The script was run with the earlier dataset-card dimensions as provisional
ground truth:
- Width: `129 mm`
- Height: `198 mm`

Against those provisional values:

| Error Metric | Value |
|---|---:|
| Width MAE | 27.66 mm |
| Height MAE | 52.56 mm |
| Width MPE | 21.44% |
| Height MPE | 26.55% |

The measured values are internally consistent across the 10 images, but they are
much larger than the provisional dataset-card dimensions. This indicates that
the original book dimensions are likely approximate or belong to a different
edition, or the checkerboard was not printed at exactly `25 mm` square size.

For final submission, replace the provisional `129 mm x 198 mm` values with the
actual ruler/caliper measurement of the physical book and rerun:

```bash
python measurement/measure_book_dimensions.py --true-width-mm <actual_short_side> --true-height-mm <actual_long_side>
```

## Calibration Dependency
Raw distorted images can shift pixel coordinates near image edges, which causes
incorrect metric measurements. The Step 3 script applies undistortion before
checkerboard detection, segmentation, homography estimation, and dimension
calculation.

## Limitations
- The checkerboard and book must be flat on the same plane.
- The square size must match the physical printed checkerboard. If the board was
  scaled during printing, measurement scale will be biased.
- The model is trained for a single object class (`book`), so the pipeline should
  be retrained for other target objects.
- The current accuracy values use provisional physical dimensions. Final MAE and
  MPE require the actual measured dimensions of the book.
