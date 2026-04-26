#!/usr/bin/env python3
"""PPE video inference — draws boxes for all classes except machine."""
import argparse
import os
import sys
import cv2
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from yolox.data.data_augment import ValTransform
from yolox.utils import postprocess

CLASSES = ["helmet", "mask", "no_helmet", "no_mask", "no_vest", "person", "vest", "machine"]
SKIP_CLASSES = {"machine"}

# BGR colors per class
COLORS = {
    "helmet":    (0, 200, 0),
    "mask":      (0, 200, 0),
    "vest":      (0, 200, 0),
    "no_helmet": (0, 0, 220),
    "no_mask":   (0, 0, 220),
    "no_vest":   (0, 0, 220),
    "person":    (220, 180, 0),
}


def make_parser():
    p = argparse.ArgumentParser("PPE video inference")
    p.add_argument("--video",  default="2026-04-21_09-57-57-255346.ts")
    p.add_argument("--ckpt",   default="YOLOX_outputs/yolox_s_ppe/best_ckpt.pth")
    p.add_argument("--exp",    default="exps/ppe/yolox_s_ppe.py")
    p.add_argument("--output", default="ppe_result.mp4")
    p.add_argument("--conf",   type=float, default=0.25)
    p.add_argument("--nms",    type=float, default=0.45)
    p.add_argument("--device", default="cuda")
    return p


def load_model(exp_file, ckpt_path, device):
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp", exp_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exp = mod.Exp()

    model = exp.get_model()
    model.eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model, exp.test_size


def preprocess(frame, test_size):
    from yolox.data.data_augment import preproc
    img, ratio = preproc(frame, test_size)
    img = torch.from_numpy(img).unsqueeze(0).float()
    return img, ratio


def draw(frame, boxes, scores, cls_ids, ratio):
    for box, score, cls_id in zip(boxes, scores, cls_ids):
        cls_name = CLASSES[int(cls_id)]
        if cls_name in SKIP_CLASSES:
            continue
        # boxes are in letterboxed space — divide by ratio to get original coords
        x0, y0, x1, y1 = box
        x0 = int(x0 / ratio); y0 = int(y0 / ratio)
        x1 = int(x1 / ratio); y1 = int(y1 / ratio)
        color = COLORS.get(cls_name, (200, 200, 200))
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        label = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x0, y0 - th - 6), (x0 + tw + 4, y0), color, -1)
        cv2.putText(frame, label, (x0 + 2, y0 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    args = make_parser().parse_args()
    device = torch.device(args.device)

    print("Loading model...")
    model, test_size = load_model(args.exp, args.ckpt, device)

    cap = cv2.VideoCapture(args.video)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {w_orig}x{h_orig} @ {fps:.1f}fps, {total} frames")

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w_orig, h_orig),
    )

    frame_idx = 0
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"  {frame_idx}/{total}")

            inp, ratio = preprocess(frame, test_size)
            inp = inp.to(device)
            if args.device == "cuda":
                inp = inp.half()
                model = model.half()

            outputs = model(inp)
            outputs = postprocess(outputs, len(CLASSES), args.conf, args.nms)

            if outputs[0] is not None:
                det = outputs[0].cpu()
                boxes   = det[:, :4]
                scores  = det[:, 4] * det[:, 5]
                cls_ids = det[:, 6]
                frame   = draw(frame, boxes, scores, cls_ids, ratio)

            writer.write(frame)

    cap.release()
    writer.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
