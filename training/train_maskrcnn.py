import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

try:
    from coco_book_dataset import CocoBookDataset, collate_fn
except ModuleNotFoundError:
    from training.coco_book_dataset import CocoBookDataset, collate_fn


class RandomHorizontalFlip:
    def __init__(self, probability=0.5):
        self.probability = probability

    def __call__(self, image, target):
        if torch.rand(1).item() >= self.probability:
            return image, target

        _, _, width = image.shape
        image = torch.flip(image, dims=[2])
        target = target.copy()
        target["masks"] = torch.flip(target["masks"], dims=[2])
        boxes = target["boxes"].clone()
        xmin = width - boxes[:, 2]
        xmax = width - boxes[:, 0]
        boxes[:, 0] = xmin
        boxes[:, 2] = xmax
        target["boxes"] = boxes
        return image, target


def build_model(num_classes=2):
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model


def mask_iou(pred_mask, gt_mask):
    pred = pred_mask.bool()
    gt = gt_mask.bool()
    intersection = (pred & gt).sum().item()
    union = (pred | gt).sum().item()
    return intersection / union if union else 0.0


def average_precision(matches, scores, total_gt):
    if total_gt == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = []
    fp = []
    used_tp = 0
    for i in order:
        if matches[i]:
            used_tp += 1
            tp.append(used_tp)
            fp.append(len(fp))
        else:
            tp.append(used_tp)
            fp.append(len(fp) + 1)

    precisions = []
    recalls = []
    for tpi, fpi in zip(tp, fp):
        precisions.append(tpi / max(tpi + fpi, 1))
        recalls.append(tpi / total_gt)

    ap = 0.0
    for threshold in [x / 10 for x in range(0, 11)]:
        vals = [p for p, r in zip(precisions, recalls) if r >= threshold]
        ap += max(vals) if vals else 0.0
    return ap / 11


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.train()
    running_loss = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        running_loss += sum(loss for loss in loss_dict.values()).item()
    return running_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device, score_threshold=0.5):
    model.eval()
    thresholds = [0.5 + i * 0.05 for i in range(10)]
    per_threshold = {thr: {"matches": [], "scores": [], "tp": 0, "fp": 0, "fn": 0} for thr in thresholds}
    ious = []
    total_gt = 0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for output, target in zip(outputs, targets):
            gt_masks = target["masks"].to(device)
            total_gt += len(gt_masks)
            pred_scores = output["scores"].detach().cpu()
            pred_masks = (output["masks"][:, 0] >= 0.5).to(device)
            keep = pred_scores >= score_threshold
            pred_scores = pred_scores[keep]
            pred_masks = pred_masks[keep]

            best_ious = []
            for pred_mask in pred_masks:
                if len(gt_masks) == 0:
                    best_ious.append(0.0)
                else:
                    best_ious.append(max(mask_iou(pred_mask, gt_mask) for gt_mask in gt_masks))
            ious.extend(best_ious)

            for thr in thresholds:
                matched_gt = set()
                for score, pred_mask in sorted(zip(pred_scores.tolist(), pred_masks), reverse=True, key=lambda x: x[0]):
                    best_iou = 0.0
                    best_idx = None
                    for idx, gt_mask in enumerate(gt_masks):
                        if idx in matched_gt:
                            continue
                        iou = mask_iou(pred_mask, gt_mask)
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = idx
                    is_match = best_iou >= thr and best_idx is not None
                    per_threshold[thr]["matches"].append(is_match)
                    per_threshold[thr]["scores"].append(score)
                    if is_match:
                        matched_gt.add(best_idx)
                        per_threshold[thr]["tp"] += 1
                    else:
                        per_threshold[thr]["fp"] += 1
                per_threshold[thr]["fn"] += max(len(gt_masks) - len(matched_gt), 0)

    ap_by_threshold = {
        thr: average_precision(stats["matches"], stats["scores"], total_gt)
        for thr, stats in per_threshold.items()
    }
    stats_50 = per_threshold[0.5]
    precision = stats_50["tp"] / max(stats_50["tp"] + stats_50["fp"], 1)
    recall = stats_50["tp"] / max(stats_50["tp"] + stats_50["fn"], 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {
        "mask_iou_mean": sum(ious) / len(ious) if ious else 0.0,
        "map_50": ap_by_threshold[0.5],
        "map_50_95": sum(ap_by_threshold.values()) / len(ap_by_threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Mask R-CNN for book instance segmentation.")
    parser.add_argument("--data", default="dataset/coco", help="Prepared COCO dataset directory.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", default="models/maskrcnn_book")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CocoBookDataset(data_dir / "images", data_dir / "annotations" / "train.json", transforms=RandomHorizontalFlip(0.5))
    val_ds = CocoBookDataset(data_dir / "images", data_dir / "annotations" / "val.json")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    model = build_model(num_classes=2).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "mask_iou_mean", "map_50", "map_50_95", "precision", "recall", "f1"])
        writer.writeheader()

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)
        val_loss = evaluate_loss(model, val_loader, device)
        val_metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_metrics}
        with metrics_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writerow(row)

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "class_names": ["background", "book"],
            "metrics": row,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if val_metrics["map_50"] > best_map:
            best_map = val_metrics["map_50"]
            torch.save(checkpoint, output_dir / "best.pt")

        print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} mAP50={val_metrics['map_50']:.4f} IoU={val_metrics['mask_iou_mean']:.4f}")

    with (output_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args) | {"device": str(device), "architecture": "Mask R-CNN ResNet-50 FPN", "augmentation": "random horizontal flip p=0.5"}, f, indent=2)


if __name__ == "__main__":
    main()
