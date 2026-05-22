from yolox import YOLOX

if __name__ == "__main__":
    model = YOLOX("yolox-s")

    results = model.train(
        # ── Data ──────────────────────────────────────────────────────────────
        data="datasets/ppe/dataset.yaml",
        num_classes=15,

        # ── Training ──────────────────────────────────────────────────────────
        epochs=1,
        imgsz=1280,
        batch=4,
        device="auto",
        workers=4,
        fp16=True,
        resume=False,
        ckpt=None,
        cache=None,

        # ── Optimizer ─────────────────────────────────────────────────────────
        lr=0.01,
        weight_decay=5e-4,
        momentum=0.9,
        warmup_epochs=5,
        no_aug_epochs=15,

        # ── Augmentation ──────────────────────────────────────────────────────
        mosaic_prob=1.0,
        mixup_prob=0.5,
        flip_prob=0.5,
        degrees=10.0,
        translate=0.1,
        shear=2.0,
        hsv_prob=1.0,
        multiscale_range=5,

        # ── Inference thresholds ──────────────────────────────────────────────
        conf_thr=0.01,
        nms_thr=0.65,

        # ── TAL assigner (better for small PPE objects) ────────────────────────
        use_tal=True,
        tal_topk=13,
        tal_alpha=1.0,
        tal_beta=6.0,

        # ── Focal loss ────────────────────────────────────────────────────────
        use_focal_cls=True,   # focal loss on classification
        use_focal_obj=False,  # focal loss on objectness
        focal_gamma=2.0,
        focal_alpha=0.25,

        # ── Model ─────────────────────────────────────────────────────────────
        act="silu",
        ema=True,

        # ── Logging / Output ──────────────────────────────────────────────────
        output_dir="YOLOX_outputs",
        exp_name="yolox-s_ppe",
        logger="tensorboard",
        eval_interval=5,
        print_interval=10,
        save_history_ckpt=True,
    )

    print("Best mAP :", results["best_ap"])
    print("Output   :", results["output_dir"])
