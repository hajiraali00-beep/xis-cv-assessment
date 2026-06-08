import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "training"))
from train_maskrcnn import build_model


def undistort(image, calibration_path):
    with Path(calibration_path).open("r", encoding="utf-8") as f:
        calibration = json.load(f)
    camera_matrix = np.array(calibration["camera_matrix"])
    dist_coeffs = np.array(calibration["dist_coeffs"])
    h, w = image.shape[:2]
    new_cm, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_cm)


def main():
    parser = argparse.ArgumentParser(description="Run calibrated Mask R-CNN book segmentation inference.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--weights", default="models/maskrcnn_book/best.pt", help="Trained checkpoint.")
    parser.add_argument("--calibration", default="calibration/calibration_params.json")
    parser.add_argument("--output", default="inference/output_maskrcnn.jpg")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=1, help="Keep only the highest scoring detections. Use 0 to keep all.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(args.image)
    image_bgr = undistort(image_bgr, args.calibration)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.as_tensor(image_rgb.transpose((2, 0, 1)), dtype=torch.float32).to(device) / 255.0

    model = build_model(num_classes=2).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        output = model([tensor])[0]

    overlay = image_bgr.copy()
    scores = output["scores"].cpu().numpy()
    masks = output["masks"].cpu().numpy()
    keep_indices = [idx for idx, score in enumerate(scores) if score >= args.score_threshold]
    keep_indices = sorted(keep_indices, key=lambda idx: scores[idx], reverse=True)
    if args.top_k > 0:
        keep_indices = keep_indices[: args.top_k]

    for idx in keep_indices:
        score = scores[idx]
        mask = masks[idx]
        binary = mask[0] >= 0.5
        color = np.zeros_like(overlay)
        color[:, :, 1] = 255
        overlay[binary] = cv2.addWeighted(overlay, 0.45, color, 0.55, 0)[binary]
        contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
        x, y, w, h = cv2.boundingRect(binary.astype(np.uint8))
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 180, 0), 2)
        cv2.putText(overlay, f"book {score:.2f}", (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 0), 2)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)
    print(f"Saved annotated result to {output_path}")


if __name__ == "__main__":
    main()
