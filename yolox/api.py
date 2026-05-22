#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Simple high-level training API for YOLOX.

Usage:
    from yolox.api import YOLOX

    model = YOLOX("yolox-s")
    results = model.train(
        data="coco128.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
    )
"""

import argparse
import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Model variant presets
# Add a new model by adding an entry here — no other code changes needed.
#
# Fields:
#   depth       – CSP layer depth scale
#   width       – channel width scale
#   in_channels – base channel list from backbone (3-level or 4-level)
#   depthwise   – use depthwise-separable convolutions (lighter models)
#   strides     – detection head strides (add 4 for P2 tiny-object head)
#   description – human-readable note shown in __repr__ and YOLOX.info()
# ---------------------------------------------------------------------------
_PRESETS = {
    "yolox-nano": dict(
        depth=0.33, width=0.25,
        in_channels=[256, 512, 1024], depthwise=True,
        strides=[8, 16, 32],
        description="Nano — depthwise convs, 3-level head, 416 px",
    ),
    "yolox-tiny": dict(
        depth=0.33, width=0.375,
        in_channels=[256, 512, 1024], depthwise=True,
        strides=[8, 16, 32],
        description="Tiny — depthwise convs, 3-level head, 416 px",
    ),
    "yolox-s": dict(
        depth=0.33, width=0.50,
        in_channels=[128, 256, 512, 1024], depthwise=False,
        strides=[8, 16, 32],
        description="Small — standard 4-level head, 640 px",
    ),
    "yolox-m": dict(
        depth=0.67, width=0.75,
        in_channels=[128, 256, 512, 1024], depthwise=False,
        strides=[8, 16, 32],
        description="Medium — standard 4-level head, 640 px",
    ),
    "yolox-l": dict(
        depth=1.00, width=1.00,
        in_channels=[128, 256, 512, 1024], depthwise=False,
        strides=[8, 16, 32],
        description="Large — standard 4-level head, 640 px",
    ),
    "yolox-x": dict(
        depth=1.33, width=1.25,
        in_channels=[128, 256, 512, 1024], depthwise=False,
        strides=[8, 16, 32],
        description="XLarge — standard 4-level head, 640 px",
    ),
    # ── P2 tiny-object variants (stride-4 detection head) ──────────────────
    "yolox-p2-tiny": dict(
        depth=0.33, width=0.375,
        in_channels=[128, 256, 512, 1024], depthwise=False,
        strides=[4, 8, 16, 32],
        description="P2-Tiny — 4-level head with stride-4, tiny objects",
    ),
    "yolox-p2-s": dict(
        depth=0.33, width=0.50,
        in_channels=[128, 256, 512, 1024], depthwise=False,
        strides=[4, 8, 16, 32],
        description="P2-Small — 4-level head with stride-4, tiny objects",
    ),
}


def _parse_data_yaml(path: str):
    """Parse a minimal YAML file with train/val/nc/names fields."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML is required: pip install pyyaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def _build_exp(
    preset: str,
    data: str,
    num_classes: int,
    imgsz: int,
    epochs: int,
    batch: int,
    workers: int,
    lr: float,
    weight_decay: float,
    momentum: float,
    warmup_epochs: int,
    no_aug_epochs: int,
    mosaic_prob: float,
    mixup_prob: float,
    flip_prob: float,
    degrees: float,
    translate: float,
    shear: float,
    hsv_prob: float,
    conf_thr: float,
    nms_thr: float,
    ema: bool,
    use_tal: bool,
    tal_topk: int,
    tal_alpha: float,
    tal_beta: float,
    output_dir: str,
    exp_name: str,
    act: str,
    multiscale_range: int,
    save_history_ckpt: bool,
    eval_interval: int,
    print_interval: int,
    use_focal_cls: bool,
    use_focal_obj: bool,
    focal_gamma: float,
    focal_alpha: float,
):
    """Build a YOLOX Exp object programmatically from kwargs."""
    from yolox.exp import Exp as BaseExp

    p = _PRESETS[preset]

    # -- parse data yaml --------------------------------------------------- #
    data_cfg = _parse_data_yaml(data) if data.endswith((".yaml", ".yml")) else {}
    data_root = data_cfg.get("path", os.path.dirname(os.path.abspath(data)))
    train_ann = data_cfg.get("train_ann", "instances_train2017.json")
    val_ann   = data_cfg.get("val_ann",   "instances_val2017.json")
    image_dir = data_cfg.get("image_dir", "images")   # subfolder under data_root
    nc        = num_classes if num_classes is not None else data_cfg.get("nc", 80)

    class _Exp(BaseExp):
        def __init__(self):
            super().__init__()
            # model
            self.depth       = p["depth"]
            self.width       = p["width"]
            self.act         = act
            self.num_classes = nc

            # data
            self.data_dir        = data_root
            self.train_ann       = train_ann
            self.val_ann         = val_ann
            self.input_size      = (imgsz, imgsz)
            self.test_size       = (imgsz, imgsz)
            self.data_num_workers = workers
            self.multiscale_range = multiscale_range

            # augmentation
            self.mosaic_prob  = mosaic_prob
            self.mixup_prob   = mixup_prob
            self.flip_prob    = flip_prob
            self.degrees      = degrees
            self.translate    = translate
            self.shear        = shear
            self.hsv_prob     = hsv_prob
            self.enable_mixup = mixup_prob > 0.0

            # training
            self.max_epoch         = epochs
            self.warmup_epochs     = warmup_epochs
            self.no_aug_epochs     = no_aug_epochs
            self.basic_lr_per_img  = lr / batch
            self.weight_decay      = weight_decay
            self.momentum          = momentum
            self.ema               = ema
            self.save_history_ckpt = save_history_ckpt
            self.eval_interval     = eval_interval
            self.print_interval    = print_interval

            # inference
            self.test_conf = conf_thr
            self.nmsthre   = nms_thr

            # output
            self.output_dir = output_dir
            self.exp_name   = exp_name

            # image subfolder name (COCODataset `name` param)
            self._image_dir = image_dir

            # TAL flags (stored for get_model)
            self._use_tal   = use_tal
            self._tal_topk  = tal_topk
            self._tal_alpha = tal_alpha
            self._tal_beta  = tal_beta
            self._in_channels    = p["in_channels"]
            self._depthwise      = p["depthwise"]
            self._use_focal_cls  = use_focal_cls
            self._use_focal_obj  = use_focal_obj
            self._focal_gamma    = focal_gamma
            self._focal_alpha    = focal_alpha

        def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
            from yolox.data import COCODataset, TrainTransform
            return COCODataset(
                data_dir=self.data_dir,
                json_file=self.train_ann,
                name=self._image_dir,
                img_size=self.input_size,
                preproc=TrainTransform(
                    max_labels=50,
                    flip_prob=self.flip_prob,
                    hsv_prob=self.hsv_prob,
                ),
                cache=cache,
                cache_type=cache_type,
            )

        def get_eval_dataset(self, **kwargs):
            from yolox.data import COCODataset, ValTransform
            legacy = kwargs.get("legacy", False)
            return COCODataset(
                data_dir=self.data_dir,
                json_file=self.val_ann,
                name=self._image_dir,
                img_size=self.test_size,
                preproc=ValTransform(legacy=legacy),
            )

        def get_model(self):
            import torch.nn as nn
            from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

            def init_yolo(M):
                for m in M.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eps = 1e-3
                        m.momentum = 0.03

            if getattr(self, "model", None) is None:
                backbone = YOLOPAFPN(
                    self.depth, self.width,
                    in_channels=self._in_channels,
                    depthwise=self._depthwise,
                    act=self.act,
                )
                head = YOLOXHead(
                    self.num_classes, self.width,
                    in_channels=self._in_channels,
                    depthwise=self._depthwise,
                    act=self.act,
                    use_tal=self._use_tal,
                    tal_topk=self._tal_topk,
                    tal_alpha=self._tal_alpha,
                    tal_beta=self._tal_beta,
                    use_focal_cls=self._use_focal_cls,
                    use_focal_obj=self._use_focal_obj,
                    focal_gamma=self._focal_gamma,
                    focal_alpha=self._focal_alpha,
                )
                self.model = YOLOX(backbone, head)

            self.model.apply(init_yolo)
            self.model.head.initialize_biases(1e-2)
            self.model.train()
            return self.model

    return _Exp()


def _make_args(
    batch: int,
    fp16: bool,
    exp_name: str,
    cache: str | None,
    ckpt: str | None,
    resume: bool,
    devices: int,
    logger_type: str,
):
    """Build a minimal args namespace that Trainer expects."""
    args = argparse.Namespace(
        batch_size=batch,
        fp16=fp16,
        experiment_name=exp_name,
        cache=cache is not None,
        cache_type=cache or "ram",
        ckpt=ckpt,
        resume=resume,
        occupy=False,
        logger=logger_type,
        # distributed stubs (single-GPU path)
        devices=devices,
        num_machines=1,
        machine_rank=0,
        dist_url="auto",
        dist_backend="nccl",
    )
    return args


class YOLOX:
    """
    High-level YOLOX training wrapper.

    Args:
        model (str): Model variant name.
            One of: yolox-nano, yolox-tiny, yolox-s, yolox-m, yolox-l, yolox-x,
                    yolox-p2-tiny, yolox-p2-s
        ckpt (str, optional): Path to a pretrained / resume checkpoint.

    Example::

        model = YOLOX("yolox-s")
        results = model.train(
            data="coco128.yaml",
            epochs=100,
            imgsz=640,
            batch=16,
            device=0,
        )
    """

    VARIANTS = list(_PRESETS.keys())

    def __init__(self, model: str = "yolox-s", ckpt: str = None):
        if model not in _PRESETS:
            raise ValueError(
                f"Unknown model '{model}'. Choose from: {self.VARIANTS}"
            )
        self.model_name = model
        self.ckpt = ckpt

    # ---------------------------------------------------------------------- #
    def train(
        self,
        # --- data ---
        data: str,
        num_classes: int = None,
        imgsz: int = 640,
        # --- training ---
        epochs: int = 300,
        batch: int = 16,
        device: int | str = 0,
        workers: int = 4,
        fp16: bool = True,
        resume: bool = False,
        ckpt: str = None,
        cache: str = None,
        # --- optimizer / scheduler ---
        lr: float = 0.01,
        weight_decay: float = 5e-4,
        momentum: float = 0.9,
        warmup_epochs: int = 5,
        no_aug_epochs: int = 15,
        # --- augmentation ---
        mosaic_prob: float = 1.0,
        mixup_prob: float = 1.0,
        flip_prob: float = 0.5,
        degrees: float = 10.0,
        translate: float = 0.1,
        shear: float = 2.0,
        hsv_prob: float = 1.0,
        multiscale_range: int = 5,
        # --- inference thresholds ---
        conf_thr: float = 0.01,
        nms_thr: float = 0.65,
        # --- TAL assigner ---
        use_tal: bool = False,
        tal_topk: int = 13,
        tal_alpha: float = 1.0,
        tal_beta: float = 6.0,
        # --- model ---
        act: str = "silu",
        ema: bool = True,
        # --- logging / output ---
        output_dir: str = "YOLOX_outputs",
        exp_name: str = None,
        logger: str = "tensorboard",
        eval_interval: int = 10,
        print_interval: int = 10,
        save_history_ckpt: bool = True,
        # --- focal loss ---
        use_focal_cls: bool = True,
        use_focal_obj: bool = False,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
    ):
        """
        Train the model.

        Args:
            data (str): Path to dataset YAML or directory.
            num_classes (int): Number of classes. If None, read from YAML.
            imgsz (int): Training image size (square).
            epochs (int): Total training epochs.
            batch (int): Batch size.
            device (int | str): GPU index (0, 1, …) or 'cpu'.
            workers (int): DataLoader worker processes.
            fp16 (bool): Mixed-precision training.
            resume (bool): Resume from last checkpoint.
            ckpt (str): Path to checkpoint to load weights from.
            cache (str | None): Cache images — 'ram', 'disk', or None.
            lr (float): Base learning rate (scaled per image internally).
            weight_decay (float): L2 regularization.
            momentum (float): SGD momentum.
            warmup_epochs (int): Linear LR warmup epochs.
            no_aug_epochs (int): Epochs at the end with no mosaic/mixup.
            mosaic_prob (float): Mosaic augmentation probability [0-1].
            mixup_prob (float): Mixup augmentation probability [0-1].
            flip_prob (float): Horizontal flip probability [0-1].
            degrees (float): Rotation range in degrees.
            translate (float): Translation range as fraction of image.
            shear (float): Shear angle range in degrees.
            hsv_prob (float): HSV color-jitter probability [0-1].
            multiscale_range (int): ±N×32 px multiscale training range.
            conf_thr (float): Confidence threshold for evaluation.
            nms_thr (float): NMS IoU threshold for evaluation.
            use_tal (bool): Use TAL assigner instead of SimOTA.
            tal_topk (int): Top-k anchors per GT in TAL.
            tal_alpha (float): Classification exponent in TAL metric.
            tal_beta (float): IoU exponent in TAL metric (higher = more localization focus).
            act (str): Activation — 'silu', 'relu', 'lrelu'.
            ema (bool): Exponential Moving Average of weights.
            output_dir (str): Root directory for saving checkpoints and logs.
            exp_name (str): Experiment sub-folder name (auto-generated if None).
            logger (str): Logging backend — 'tensorboard', 'wandb', 'mlflow'.
            eval_interval (int): Evaluate every N epochs.
            print_interval (int): Print log every N iterations.
            save_history_ckpt (bool): Keep all epoch checkpoints.

        Returns:
            dict: Final evaluation results from the best checkpoint.
        """
        from yolox.core import Trainer

        ckpt = ckpt or self.ckpt
        if exp_name is None:
            exp_name = f"{self.model_name}_{Path(data).stem}"

        exp = _build_exp(
            preset=self.model_name,
            data=data,
            num_classes=num_classes,
            imgsz=imgsz,
            epochs=epochs,
            batch=batch,
            workers=workers,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            warmup_epochs=warmup_epochs,
            no_aug_epochs=no_aug_epochs,
            mosaic_prob=mosaic_prob,
            mixup_prob=mixup_prob,
            flip_prob=flip_prob,
            degrees=degrees,
            translate=translate,
            shear=shear,
            hsv_prob=hsv_prob,
            conf_thr=conf_thr,
            nms_thr=nms_thr,
            ema=ema,
            use_tal=use_tal,
            tal_topk=tal_topk,
            tal_alpha=tal_alpha,
            tal_beta=tal_beta,
            output_dir=output_dir,
            exp_name=exp_name,
            act=act,
            multiscale_range=multiscale_range,
            save_history_ckpt=save_history_ckpt,
            eval_interval=eval_interval,
            print_interval=print_interval,
            use_focal_cls=use_focal_cls,
            use_focal_obj=use_focal_obj,
            focal_gamma=focal_gamma,
            focal_alpha=focal_alpha,
        )

        import torch

        # resolve device
        if device == "auto":
            device = 0 if torch.cuda.is_available() else "cpu"

        cuda_available = torch.cuda.is_available()
        if isinstance(device, int):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
        elif device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            cuda_available = False

        # disable fp16 when no CUDA
        if not cuda_available:
            fp16 = False

        args = _make_args(
            batch=batch,
            fp16=fp16,
            exp_name=exp_name,
            cache=cache,
            ckpt=ckpt,
            resume=resume,
            devices=1 if cuda_available else 0,
            logger_type=logger,
        )

        trainer = Trainer(exp, args)
        trainer.train()

        return {"best_ap": trainer.best_ap, "output_dir": trainer.file_name}

    # ---------------------------------------------------------------------- #
    def __repr__(self):
        preset = _PRESETS[self.model_name]
        return (
            f"YOLOX(model={self.model_name!r}, "
            f"depth={preset['depth']}, width={preset['width']}, "
            f"ckpt={self.ckpt!r})"
        )
