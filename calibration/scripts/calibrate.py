import cv2
import numpy as np
import os
import glob
import json
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# SETTINGS — adjust if your board is different
# ─────────────────────────────────────────────
CHECKERBOARD = (9, 7)        # inner corners (cols, rows)
SQUARE_SIZE_MM = 25.0        # real size of one square in mm
IMAGES_PATH = "../images/*.jpg"
OUTPUT_DIR = "../"
# ─────────────────────────────────────────────

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

objpoints, imgpoints, valid_images, failed_images = [], [], [], []

images = glob.glob(IMAGES_PATH)
print(f"Found {len(images)} images\n")

for fname in sorted(images):
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(corners_refined)
        valid_images.append(fname)

        drawn = img.copy()
        cv2.drawChessboardCorners(drawn, CHECKERBOARD, corners_refined, ret)
        out = fname.replace("images", "undistorted").replace(".jpg", "_corners.jpg")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, drawn)
        print(f"  ✓ {os.path.basename(fname)}")
    else:
        failed_images.append(fname)
        print(f"  ✗ FAILED: {os.path.basename(fname)}")

print(f"\nValid: {len(valid_images)} | Failed: {len(failed_images)}")

if len(valid_images) < 10:
    print("ERROR: Too few valid images. Please retake photos.")
    exit()

h, w = cv2.imread(valid_images[0]).shape[:2]
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, (w, h), None, None
)

print(f"\nReprojection Error: {ret:.4f} px")
if ret < 0.3:
    print("Excellent calibration!")
elif ret < 0.5:
    print("Good calibration.")
else:
    print("WARNING: High error. Retake photos.")

calibration_data = {
    "camera_matrix": camera_matrix.tolist(),
    "dist_coeffs": dist_coeffs.tolist(),
    "image_size": [w, h],
    "reprojection_error": round(ret, 6),
    "valid_images_count": len(valid_images),
    "square_size_mm": SQUARE_SIZE_MM
}

out_path = os.path.join(OUTPUT_DIR, "calibration_params.json")
with open(out_path, "w") as f:
    json.dump(calibration_data, f, indent=4)

print(f"\nSaved: {out_path}")
print("\nCamera Matrix:\n", camera_matrix)
print("\nDistortion Coefficients:\n", dist_coeffs)
