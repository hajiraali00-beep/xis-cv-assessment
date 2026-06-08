import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset


class CocoBookDataset(Dataset):
    def __init__(self, images_dir, annotation_file, transforms=None):
        self.images_dir = Path(images_dir)
        self.annotation_file = Path(annotation_file)
        self.transforms = transforms

        with self.annotation_file.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = sorted(coco["images"], key=lambda item: item["id"])
        self.annotations_by_image = {img["id"]: [] for img in self.images}
        for ann in coco["annotations"]:
            self.annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_info = self.images[index]
        image_path = self.images_dir / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []

        for ann in self.annotations_by_image.get(image_info["id"], []):
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(1)
            areas.append(float(ann.get("area", w * h)))
            iscrowd.append(int(ann.get("iscrowd", 0)))
            masks.append(self._decode_mask(ann["segmentation"], image_info["height"], image_info["width"]))

        if masks:
            masks_tensor = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        else:
            masks_tensor = torch.zeros((0, image_info["height"], image_info["width"]), dtype=torch.uint8)
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)

        image_tensor = torch.as_tensor(image_np.transpose((2, 0, 1)), dtype=torch.float32) / 255.0
        target = {
            "boxes": boxes_tensor,
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": masks_tensor,
            "image_id": torch.tensor([image_info["id"]]),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64),
        }

        if self.transforms:
            image_tensor, target = self.transforms(image_tensor, target)

        return image_tensor, target

    @staticmethod
    def _decode_mask(segmentation, height, width):
        if isinstance(segmentation, dict):
            rle = segmentation.copy()
            if isinstance(rle.get("counts"), list):
                rle = mask_utils.frPyObjects(rle, height, width)
            decoded = mask_utils.decode(rle)
        else:
            rles = mask_utils.frPyObjects(segmentation, height, width)
            decoded = mask_utils.decode(rles)
            if decoded.ndim == 3:
                decoded = np.any(decoded, axis=2)
        return np.asarray(decoded, dtype=np.uint8)


def collate_fn(batch):
    return tuple(zip(*batch))
