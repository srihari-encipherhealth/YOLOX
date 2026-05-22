#!/usr/bin/env python3
"""
Prepare a Label Studio COCO export (with s3:// image URLs) for YOLOX training.

Steps performed:
  1. Read annotation JSON from zip
  2. Remap category IDs to 1-based (pycocotools requirement)
  3. Split into train / val
  4. Download all images from S3 into datasets/ppe/images/
  5. Rewrite file_name in JSONs to local relative paths
  6. Write dataset.yaml

Usage:
    python prepare_s3_dataset.py \
        --zip  project-45-at-2026-05-22-03-30-3c951f70.zip \
        --out  datasets/ppe
"""

import argparse
import json
import os
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse


def remap_category_ids(data: dict) -> dict:
    id_remap = {c["id"]: i + 1 for i, c in enumerate(data["categories"])}
    for c in data["categories"]:
        c["id"] = id_remap[c["id"]]
    for a in data["annotations"]:
        a["category_id"] = id_remap[a["category_id"]]
    return data


def split_dataset(data: dict, val_ratio: float, seed: int):
    imgs = data["images"][:]
    random.seed(seed)
    random.shuffle(imgs)
    n_val = max(1, int(len(imgs) * val_ratio))
    val_ids   = {img["id"] for img in imgs[:n_val]}
    train_ids = {img["id"] for img in imgs[n_val:]}

    def make_split(img_ids):
        return {
            "images":      [img for img in data["images"]      if img["id"] in img_ids],
            "annotations": [a   for a   in data["annotations"] if a["image_id"] in img_ids],
            "categories":  data["categories"],
            "info":        data.get("info", {}),
        }

    return make_split(train_ids), make_split(val_ids)


def download_image(s3_client, s3_url: str, save_dir: str):
    """Download one image from S3, save locally. Returns local filename."""
    parsed = urlparse(s3_url)
    bucket = parsed.netloc
    key    = parsed.path.lstrip("/")

    # flatten s3 path to a safe local filename
    local_name = key.replace("/", "_")
    local_path = os.path.join(save_dir, local_name)

    if os.path.exists(local_path):
        return local_name  # already downloaded

    resp = s3_client.get_object(Bucket=bucket, Key=key)
    with open(local_path, "wb") as f:
        f.write(resp["Body"].read())

    return local_name


def download_all(images: list, img_dir: str, workers: int = 8):
    """Download all images in parallel. Returns {original_url: local_filename}."""
    import boto3
    s3 = boto3.client("s3")

    os.makedirs(img_dir, exist_ok=True)
    url_to_local = {}
    total = len(images)

    print(f"Downloading {total} images to {img_dir} ...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_image, s3, img["file_name"], img_dir): img["file_name"]
            for img in images
        }
        done = 0
        for future in as_completed(futures):
            url = futures[future]
            local_name = future.result()
            url_to_local[url] = local_name
            done += 1
            if done % 20 == 0 or done == total:
                print(f"  {done}/{total}", flush=True)

    return url_to_local


def rewrite_filenames(split: dict, url_to_local: dict) -> dict:
    """Replace s3:// file_name with local relative path."""
    for img in split["images"]:
        img["file_name"] = url_to_local[img["file_name"]]
    return split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip",        required=True)
    parser.add_argument("--out",        default="datasets/ppe")
    parser.add_argument("--json-name",  default="result.json")
    parser.add_argument("--val-ratio",  type=float, default=0.2)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--workers",    type=int,   default=8,
                        help="Parallel S3 download threads")
    args = parser.parse_args()

    img_dir  = os.path.join(args.out, "images")
    ann_dir  = os.path.join(args.out, "annotations")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(img_dir,  exist_ok=True)
    os.makedirs(ann_dir,  exist_ok=True)

    # 1. load annotation JSON from zip
    with zipfile.ZipFile(args.zip) as zf:
        with zf.open(args.json_name) as f:
            data = json.load(f)

    print(f"Loaded  : {len(data['images'])} images  "
          f"{len(data['annotations'])} annotations  "
          f"{len(data['categories'])} categories")
    print("Classes :", [c["name"] for c in data["categories"]])

    # 2. fix category ids
    data = remap_category_ids(data)

    # 3. download all images from S3
    url_to_local = download_all(data["images"], img_dir, workers=args.workers)

    # 4. split
    train_data, val_data = split_dataset(data, args.val_ratio, args.seed)
    print(f"Split   : train={len(train_data['images'])}  val={len(val_data['images'])}")

    # 5. rewrite file_name to local paths
    train_data = rewrite_filenames(train_data, url_to_local)
    val_data   = rewrite_filenames(val_data,   url_to_local)

    # 6. write JSONs into annotations/ (COCODataset expects this structure)
    train_path = os.path.join(ann_dir, "train.json")
    val_path   = os.path.join(ann_dir, "val.json")
    with open(train_path, "w") as f:
        json.dump(train_data, f)
    with open(val_path, "w") as f:
        json.dump(val_data, f)

    # 7. write dataset yaml
    yaml_path = os.path.join(args.out, "dataset.yaml")
    names = [c["name"] for c in data["categories"]]
    with open(yaml_path, "w") as f:
        f.write("# Auto-generated by prepare_s3_dataset.py\n")
        f.write(f"path: {os.path.abspath(args.out)}\n")
        f.write(f"train_ann: train.json\n")
        f.write(f"val_ann:   val.json\n")
        f.write(f"image_dir: images\n")
        f.write(f"nc: {len(names)}\n")
        f.write(f"names: {names}\n")

    print(f"\nDataset structure:")
    print(f"  {args.out}/")
    print(f"  ├── annotations/")
    print(f"  │   ├── train.json  ({len(train_data['images'])} images)")
    print(f"  │   └── val.json    ({len(val_data['images'])} images)")
    print(f"  ├── images/         ({len(url_to_local)} files)")
    print(f"  └── dataset.yaml")
    print(f"\nNext: python Simple_train.py")


if __name__ == "__main__":
    main()
