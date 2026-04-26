#!/usr/bin/env python3
"""PPE video inference — associates mask/no_mask status to each person box."""
import argparse
import os
import sys
import cv2
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from yolox.utils import postprocess

CLASSES = ["helmet", "mask", "no_helmet", "no_mask", "no_vest", "person", "vest", "machine"]

PPE_CLASSES  = {"helmet", "mask", "no_helmet", "no_mask", "no_vest", "vest"}
SKIP_CLASSES = {"machine"}

COLOR_SAFE      = (0, 200, 0)
COLOR_VIOLATION = (0, 0, 220)
COLOR_PERSON    = (220, 180, 0)

PPE_COLORS = {
    "helmet":    COLOR_SAFE,
    "mask":      COLOR_SAFE,
    "vest":      COLOR_SAFE,
    "no_helmet": COLOR_VIOLATION,
    "no_mask":   COLOR_VIOLATION,
    "no_vest":   COLOR_VIOLATION,
}


def make_parser():
    p = argparse.ArgumentParser("PPE person-linked inference")
    p.add_argument("--video",  default="2026-04-21_16-46-21-185888.ts")
    p.add_argument("--ckpt",   default="YOLOX_outputs/yolox_s_ppe/best_ckpt.pth")
    p.add_argument("--exp",    default="exps/ppe/yolox_s_ppe.py")
    p.add_argument("--output", default="ppe_result_person.mp4")
    p.add_argument("--conf",   type=float, default=0.25)
    p.add_argument("--nms",    type=float, default=0.45)
    p.add_argument("--device", default="cuda")
    return p


def load_model(exp_file, ckpt_path, device):
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp", exp_file)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exp   = mod.Exp()
    model = exp.get_model()
    model.eval()
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    model.to(device)
    return model, exp.test_size


def preprocess(frame, test_size):
    from yolox.data.data_augment import preproc
    img, ratio = preproc(frame, test_size)
    return torch.from_numpy(img).unsqueeze(0).float(), ratio


def overlap_ratio(ppe_box, person_box):
    """How much of ppe_box overlaps with person_box (0-1)."""
    px0, py0, px1, py1 = ppe_box
    bx0, by0, bx1, by1 = person_box
    ix0 = max(px0, bx0); iy0 = max(py0, by0)
    ix1 = min(px1, bx1); iy1 = min(py1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area  = max(1, (px1 - px0) * (py1 - py0))
    return inter / area


def put_label(frame, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y), color, -1)
    cv2.putText(frame, text, (x + 2, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def draw(frame, boxes, scores, cls_ids, ratio):
    # Scale to original resolution
    dets = []
    for box, score, cls_id in zip(boxes, scores, cls_ids):
        cls_name = CLASSES[int(cls_id)]
        if cls_name in SKIP_CLASSES:
            continue
        x0 = int(box[0] / ratio); y0 = int(box[1] / ratio)
        x1 = int(box[2] / ratio); y1 = int(box[3] / ratio)
        dets.append((cls_name, float(score), x0, y0, x1, y1))

    persons  = [(x0, y0, x1, y1, sc) for cls, sc, x0, y0, x1, y1 in dets if cls == "person"]
    ppe_dets = [(cls, sc, x0, y0, x1, y1) for cls, sc, x0, y0, x1, y1 in dets if cls in PPE_CLASSES]

    # Associate each PPE box to the best matching person
    person_ppe = {i: [] for i in range(len(persons))}
    unassigned = []

    for ppe in ppe_dets:
        cls, sc, px0, py0, px1, py1 = ppe
        cx = (px0 + px1) / 2
        cy = (py0 + py1) / 2
        best_i, best_s = None, 0.0
        for i, (bx0, by0, bx1, by1, _) in enumerate(persons):
            inside  = float((bx0 <= cx <= bx1) and (by0 <= cy <= by1))
            overlap = overlap_ratio((px0, py0, px1, py1), (bx0, by0, bx1, by1))
            score_m = inside + overlap
            if score_m > best_s:
                best_s = score_m
                best_i = i
        if best_i is not None and best_s > 0.1:
            person_ppe[best_i].append(ppe)
        else:
            unassigned.append(ppe)

    # Draw each person box + one label per PPE type
    # PPE pairs: pick the highest-confidence detection per type-group
    PPE_GROUPS = {
        "helmet":    "head",
        "no_helmet": "head",
        "mask":      "mask",
        "no_mask":   "mask",
        "vest":      "vest",
        "no_vest":   "vest",
    }
    for i, (bx0, by0, bx1, by1, _) in enumerate(persons):
        ppe_list = person_ppe[i]

        # For each group, keep only the highest-confidence detection
        groups = {}
        for cls, sc, *rest in ppe_list:
            g = PPE_GROUPS.get(cls)
            if g and (g not in groups or sc > groups[g][1]):
                groups[g] = (cls, sc, *rest)
        best_ppe = list(groups.values())

        has_violation = any(c in ("no_helmet", "no_mask", "no_vest") for c, *_ in best_ppe)
        border_color  = COLOR_VIOLATION if has_violation else COLOR_PERSON
        cv2.rectangle(frame, (bx0, by0), (bx1, by1), border_color, 2)

        label_y = by0
        for cls, sc, x0, y0, x1, y1 in best_ppe:
            color = PPE_COLORS.get(cls, (200, 200, 200))
            # Draw PPE bounding box
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            # Draw label on person box (stacked)
            put_label(frame, f"{cls} {sc:.2f}", bx0, label_y, color)
            (_, th), _ = cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            label_y += th + 8

        if not best_ppe:
            put_label(frame, "person", bx0, label_y, COLOR_PERSON)

    # Draw unassigned PPE boxes independently
    for cls, sc, x0, y0, x1, y1 in unassigned:
        color = PPE_COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        put_label(frame, f"{cls} {sc:.2f}", x0, y0, color)

    return frame


def main():
    args   = make_parser().parse_args()
    device = torch.device(args.device)

    print("Loading model...")
    model, test_size = load_model(args.exp, args.ckpt, device)

    cap    = cv2.VideoCapture(args.video)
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
                det     = outputs[0].cpu()
                frame   = draw(frame, det[:, :4], det[:, 4] * det[:, 5], det[:, 6], ratio)

            writer.write(frame)

    cap.release()
    writer.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
