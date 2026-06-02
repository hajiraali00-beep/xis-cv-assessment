import cv2
import numpy as np
import json
import glob
import os
from tqdm import tqdm

with open("../calibration_params.json", "r") as f:
    data = json.load(f)

camera_matrix = np.array(data["camera_matrix"])
dist_coeffs = np.array(data["dist_coeffs"])

input_dir = "../../dataset/raw/"
output_dir = "../../dataset/undistorted/"
os.makedirs(output_dir, exist_ok=True)

images = glob.glob(os.path.join(input_dir, "*.jpg"))
print(f"Found {len(images)} images to undistort")

for fname in tqdm(images, desc="Undistorting"):
    img = cv2.imread(fname)
    h, w = img.shape[:2]
    new_cm, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_cm)
    out_path = os.path.join(output_dir, os.path.basename(fname))
    cv2.imwrite(out_path, undistorted)

print(f"\nDone. {len(images)} images saved to {output_dir}")
