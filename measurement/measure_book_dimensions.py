import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "training"))
from train_maskrcnn import build_model


CHECKERBOARD = (9, 7)


def load_calibration(path, image_shape):
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
    calib_w, calib_h = data["image_size"]
    h, w = image_shape[:2]

    scaled_matrix = camera_matrix.copy()
    scaled_matrix[0, :] *= w / calib_w
    scaled_matrix[1, :] *= h / calib_h
    return scaled_matrix, dist_coeffs


def undistort(image, calibration_path):
    camera_matrix, dist_coeffs = load_calibration(calibration_path, image.shape)
    h, w = image.shape[:2]
    new_cm, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_cm)


def detect_checkerboard(image, square_size_mm):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        raise RuntimeError("checkerboard corners not detected")
    corners = corners.reshape(-1, 2).astype(np.float32)

    object_points = []
    for row in range(CHECKERBOARD[1]):
        for col in range(CHECKERBOARD[0]):
            object_points.append([col * square_size_mm, row * square_size_mm])
    object_points = np.array(object_points, dtype=np.float32)

    homography, _ = cv2.findHomography(corners, object_points, cv2.RANSAC)
    if homography is None:
        raise RuntimeError("homography estimation failed")
    return corners, homography


def load_model(weights_path, device):
    model = build_model(num_classes=2).to(device)
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_book_mask(model, image_bgr, device, score_threshold):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.as_tensor(image_rgb.transpose((2, 0, 1)), dtype=torch.float32).to(device) / 255.0
    output = model([tensor])[0]
    scores = output["scores"].detach().cpu().numpy()
    masks = output["masks"].detach().cpu().numpy()

    keep = np.where(scores >= score_threshold)[0]
    if len(keep) == 0:
        raise RuntimeError("no book detection above threshold")
    best_idx = int(keep[np.argmax(scores[keep])])
    mask = masks[best_idx, 0] >= 0.5
    return mask.astype(np.uint8), float(scores[best_idx])


def contour_dimensions_mm(mask, homography):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("no mask contour found")
    contour = max(contours, key=cv2.contourArea)
    contour_points = contour.reshape(-1, 1, 2).astype(np.float32)
    world_points = cv2.perspectiveTransform(contour_points, homography).reshape(-1, 2)
    rect = cv2.minAreaRect(world_points.astype(np.float32))
    side_a, side_b = rect[1]
    width_mm = min(side_a, side_b)
    height_mm = max(side_a, side_b)
    return width_mm, height_mm, contour


def draw_result(image, checker_corners, contour, width_mm, height_mm, score):
    output = image.copy()
    cv2.drawChessboardCorners(output, CHECKERBOARD, checker_corners.reshape(-1, 1, 2), True)
    cv2.drawContours(output, [contour], -1, (0, 255, 0), 4)
    x, y, w, h = cv2.boundingRect(contour)
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 180, 0), 3)
    text = f"book {score:.2f} | W {width_mm:.1f} mm | H {height_mm:.1f} mm"
    cv2.putText(output, text, (max(x, 20), max(y - 15, 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 0), 3)
    return output


def percent_error(measured, truth):
    return abs(measured - truth) / truth * 100 if truth else 0.0


def main():
    parser = argparse.ArgumentParser(description="Measure book dimensions in mm from calibrated segmentation masks.")
    parser.add_argument("--images", default="measurement/images", help="Directory containing Step 3 measurement images.")
    parser.add_argument("--weights", default="models/maskrcnn_book/best.pt", help="Mask R-CNN checkpoint.")
    parser.add_argument("--calibration", default="calibration/calibration_params.json")
    parser.add_argument("--output-dir", default="measurement/results")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--square-size-mm", type=float, default=25.0, help="Measured physical checkerboard square size.")
    parser.add_argument("--true-width-mm", type=float, default=129.0, help="Physical short side of the book.")
    parser.add_argument("--true-height-mm", type=float, default=198.0, help="Physical long side of the book.")
    args = parser.parse_args()

    image_paths = sorted(
        p for p in Path(args.images).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.images}")

    output_dir = Path(args.output_dir)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)

    rows = []
    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)

        undistorted = undistort(image, args.calibration)
        checker_corners, homography = detect_checkerboard(undistorted, args.square_size_mm)
        mask, score = predict_book_mask(model, undistorted, device, args.score_threshold)
        width_mm, height_mm, contour = contour_dimensions_mm(mask, homography)
        annotated = draw_result(undistorted, checker_corners, contour, width_mm, height_mm, score)

        out_path = annotated_dir / f"{path.stem}_measured.jpg"
        cv2.imwrite(str(out_path), annotated)
        rows.append(
            {
                "image": path.name,
                "confidence": score,
                "width_mm": width_mm,
                "height_mm": height_mm,
                "true_width_mm": args.true_width_mm,
                "true_height_mm": args.true_height_mm,
                "width_abs_error_mm": abs(width_mm - args.true_width_mm),
                "height_abs_error_mm": abs(height_mm - args.true_height_mm),
                "width_percent_error": percent_error(width_mm, args.true_width_mm),
                "height_percent_error": percent_error(height_mm, args.true_height_mm),
                "annotated_output": str(out_path),
            }
        )
        print(f"{path.name}: W={width_mm:.1f}mm H={height_mm:.1f}mm score={score:.2f}")

    csv_path = output_dir / "measurement_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mae_width = sum(row["width_abs_error_mm"] for row in rows) / len(rows)
    mae_height = sum(row["height_abs_error_mm"] for row in rows) / len(rows)
    mpe_width = sum(row["width_percent_error"] for row in rows) / len(rows)
    mpe_height = sum(row["height_percent_error"] for row in rows) / len(rows)
    summary = {
        "count": len(rows),
        "mae_width_mm": mae_width,
        "mae_height_mm": mae_height,
        "mpe_width_percent": mpe_width,
        "mpe_height_percent": mpe_height,
        "mean_confidence": sum(row["confidence"] for row in rows) / len(rows),
    }
    with (output_dir / "measurement_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved results to {csv_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
