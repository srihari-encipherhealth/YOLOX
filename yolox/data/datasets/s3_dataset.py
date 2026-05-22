#!/usr/bin/env python3
"""
S3-aware COCO dataset.

Reads annotation JSON files where image["file_name"] is an s3:// URL.
Images are downloaded on-the-fly using boto3 (credentials from environment /
~/.aws/credentials — no extra setup needed if already configured in terminal).

Optionally caches downloaded bytes to a local directory to avoid re-downloading
the same image across epochs.
"""

import io
import os
from urllib.parse import urlparse

import boto3
import cv2
import numpy as np

from .coco import COCODataset


def _parse_s3_url(url: str):
    """Return (bucket, key) from an s3://bucket/key URL."""
    parsed = urlparse(url)
    bucket = parsed.netloc
    key    = parsed.path.lstrip("/")
    return bucket, key


class S3COCODataset(COCODataset):
    """
    Drop-in replacement for COCODataset that fetches images from S3.

    The annotation JSON must have file_name fields like:
        s3://my-bucket/path/to/image.jpg

    Credentials are picked up automatically from the environment:
        AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
    or from ~/.aws/credentials (whichever is already configured).

    Args:
        local_cache_dir (str | None): If set, downloaded images are saved here
            so subsequent epochs read from disk instead of S3.
        s3_endpoint_url (str | None): Custom endpoint for S3-compatible storage
            (MinIO, etc.). Leave None for real AWS S3.
    """

    def __init__(
        self,
        data_dir: str,
        json_file: str,
        name: str = "train",
        img_size=(640, 640),
        preproc=None,
        cache=False,
        cache_type="ram",
        local_cache_dir: str = None,
        s3_endpoint_url: str = None,
    ):
        self._s3_client = boto3.client(
            "s3",
            endpoint_url=s3_endpoint_url,
        )
        self._local_cache_dir = local_cache_dir
        if local_cache_dir:
            os.makedirs(local_cache_dir, exist_ok=True)

        super().__init__(
            data_dir=data_dir,
            json_file=json_file,
            name=name,
            img_size=img_size,
            preproc=preproc,
            cache=cache,
            cache_type=cache_type,
        )

    # ------------------------------------------------------------------ #
    # Override only the image-loading method — everything else is reused  #
    # ------------------------------------------------------------------ #

    def load_image(self, index):
        s3_url = self.annotations[index][3]  # file_name field

        # --- local disk cache hit ---
        if self._local_cache_dir:
            local_path = os.path.join(
                self._local_cache_dir,
                s3_url.replace("s3://", "").replace("/", "_"),
            )
            if os.path.exists(local_path):
                img = cv2.imread(local_path)
                if img is not None:
                    return img

        # --- download from S3 ---
        bucket, key = _parse_s3_url(s3_url)
        response = self._s3_client.get_object(Bucket=bucket, Key=key)
        img_bytes = response["Body"].read()

        # decode in-memory
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert img is not None, f"Failed to decode image from {s3_url}"

        # --- save to local cache ---
        if self._local_cache_dir:
            cv2.imwrite(local_path, img)

        return img
