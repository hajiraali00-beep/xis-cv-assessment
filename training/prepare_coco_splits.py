import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path


def load_coco(annotation_path):
    with annotation_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_coco_subset(coco, image_ids, output_path):
    image_id_set = set(image_ids)
    images = [img for img in coco["images"] if img["id"] in image_id_set]
    annotations = [ann for ann in coco["annotations"] if ann["image_id"] in image_id_set]
    subset = {
        "licenses": coco.get("licenses", []),
        "info": coco.get("info", {}),
        "categories": coco["categories"],
        "images": images,
        "annotations": annotations,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Prepare 70/20/10 COCO splits from the Roboflow export.")
    parser.add_argument(
        "--zip",
        default="../Task Project.v1i.coco-segmentation.zip",
        help="Path to the Roboflow COCO-segmentation zip.",
    )
    parser.add_argument("--out", default="dataset/coco", help="Output dataset directory.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    args = parser.parse_args()

    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    extract_dir = out_dir / "roboflow_export"
    images_dir = out_dir / "images"
    annotations_dir = out_dir / "annotations"

    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    if images_dir.exists():
        shutil.rmtree(images_dir)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    source_train = extract_dir / "train"
    annotation_path = source_train / "_annotations.coco.json"
    coco = load_coco(annotation_path)

    for image in coco["images"]:
        src = source_train / image["file_name"]
        dst = images_dir / image["file_name"]
        shutil.copy2(src, dst)

    image_ids = [img["id"] for img in coco["images"]]
    random.Random(args.seed).shuffle(image_ids)

    n_total = len(image_ids)
    n_train = round(n_total * 0.70)
    n_val = round(n_total * 0.20)
    splits = {
        "train": image_ids[:n_train],
        "val": image_ids[n_train : n_train + n_val],
        "test": image_ids[n_train + n_val :],
    }

    for name, ids in splits.items():
        write_coco_subset(coco, ids, annotations_dir / f"{name}.json")

    summary = {name: len(ids) for name, ids in splits.items()}
    with (out_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "counts": summary}, f, indent=2)

    print(f"Prepared COCO dataset in {out_dir}")
    print(summary)


if __name__ == "__main__":
    main()
