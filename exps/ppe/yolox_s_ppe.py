#!/usr/bin/env python3
import os
from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()

        # YOLOX-S backbone (depth=0.33, width=0.50)
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

        # Dataset
        self.data_dir = "datasets/ppe"
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.num_classes = 8

        # Larger input for small object detection
        self.input_size = (1024, 1024)
        self.test_size = (1024, 1024)
        self.random_size = (22, 34)   # multiscale: 704–1088px

        # Training schedule
        self.max_epoch = 100
        self.no_aug_epochs = 10
        self.warmup_epochs = 5
        self.eval_interval = 5
        self.data_num_workers = 4

        # LR tuned for small dataset + tiny model
        self.basic_lr_per_img = 0.01 / 64

        # Augmentation — aggressive for small dataset
        self.mosaic_prob = 1.0
        self.mixup_prob = 0.3
        self.enable_mixup = True
        self.mosaic_scale = (0.1, 2.0)
        self.mixup_scale = (0.5, 1.5)
        self.hsv_prob = 1.0
        self.flip_prob = 0.5
        self.degrees = 15.0
        self.translate = 0.2
        self.shear = 3.0

    def get_model(self):
        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

        def init_yolo(M):
            for m in M.modules():
                if hasattr(m, "initialize_biases"):
                    m.initialize_biases(1e-2)

        if getattr(self, "model", None) is None:
            # 4-scale feature pyramid: P2(stride4), P3(stride8), P4(stride16), P5(stride32)
            in_channels = [128, 256, 512, 1024]
            backbone = YOLOPAFPN(
                self.depth, self.width,
                in_features=("dark2", "dark3", "dark4", "dark5"),
                in_channels=in_channels,
                act=self.act,
            )
            # Class weights = inv-frequency (median-normalized) × PPE priority boost
            # Violations (no_helmet, no_mask, no_vest) get 3× extra boost — highest priority
            # PPE worn (helmet, mask, vest) get 2× extra boost
            # Non-PPE (person, machine) unchanged
            # Classes: helmet, mask, no_helmet, no_mask, no_vest, person, vest, machine
            class_weights = [
                0.5257 * 2.0,   # [0] helmet      — PPE worn
                14.5769 * 2.0,  # [1] mask         — PPE worn (rare)
                2.1782 * 3.0,   # [2] no_helmet    — VIOLATION
                15.7917 * 3.0,  # [3] no_mask      — VIOLATION (rare)
                0.7979 * 3.0,   # [4] no_vest      — VIOLATION
                0.4188 * 1.0,   # [5] person       — context only
                1.0    * 2.0,   # [6] vest         — PPE worn
                0.2994 * 1.0,   # [7] machine      — context only
            ]
            head = YOLOXHead(
                self.num_classes, self.width,
                in_channels=in_channels,
                act=self.act,
                strides=[4, 8, 16, 32],
                class_weights=class_weights,
            )
            self.model = YOLOX(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
