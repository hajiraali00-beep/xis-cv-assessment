# Camera Calibration Report

## Method
- **Library:** OpenCV `cv2.calibrateCamera()`
- **Calibration Target:** 10×8 squares checkerboard (9×7 inner corners)
- **Square Size:** 25mm × 25mm
- **Total Images Captured:** 20
- **Valid Images Used:** 20
- **Failed (corners not detected):** 0

## Calibration Parameters

### Camera Matrix (Intrinsic)
```
[[3713.7,    0.0,  448.9],
 [   0.0, 3714.3,  363.4],
 [   0.0,    0.0,    1.0]]
```
- **fx = 3713.7 px** — focal length in x
- **fy = 3714.3 px** — focal length in y
- **cx = 448.9 px** — principal point x
- **cy = 363.4 px** — principal point y

### Distortion Coefficients
```
[k1=1.8314, k2=-0.2122, p1=-0.0111, p2=-0.0009, k3=-0.0169]
```
- k1, k2, k3: radial distortion coefficients
- p1, p2: tangential distortion coefficients

### Image Size
- 900 × 800 pixels

## Reprojection Error
| Metric | Value | Threshold | Status |
|---|---|---|---|
| Mean Reprojection Error | **0.0562 px** | < 0.5 px | ✅ Excellent |

> A reprojection error below 0.3 px is classified as excellent. Our result of 0.056 px
> is well within the excellent range.

## Undistortion Verification
All 70 dataset images were undistorted using `cv2.undistort()` with the above parameters
before being used for labelling or training. The undistorted images show correct
rectification of any lens-induced radial/tangential distortion.

## Why Undistortion is Mandatory
Raw (distorted) images contain pixel positions that do not correspond to true straight-line
projections of 3D points. If measurements are computed from distorted images:
- Straight edges of the book appear curved
- Pixel distances do not correspond to real-world distances uniformly
- Width/height measurements in Step 3 would have systematic errors up to several mm
