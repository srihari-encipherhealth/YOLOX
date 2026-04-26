#!/usr/bin/env python3
"""PPE video inference using ONNX model — person-linked PPE status."""
import argparse
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import onnxruntime as ort

CLASSES = ["helmet", "mask", "no_helmet", "no_mask", "no_vest", "person", "vest", "machine"]
PPE_CLASSES  = {"helmet", "mask", "no_helmet", "no_mask", "no_vest", "vest"}
SKIP_CLASSES = {"machine"}

COLOR_SAFE      = (0, 200, 0)
COLOR_VIOLATION = (0, 0, 220)
COLOR_PERSON    = (220, 180, 0)
PPE_COLORS = {
    "helmet":    COLOR_SAFE,    "mask":      COLOR_SAFE,    "vest":      COLOR_SAFE,
    "no_helmet": COLOR_VIOLATION, "no_mask": COLOR_VIOLATION, "no_vest": COLOR_VIOLATION,
}
PPE_GROUPS = {
    "helmet": "head", "no_helmet": "head",
    "mask":   "mask", "no_mask":   "mask",
    "vest":   "vest", "no_vest":   "vest",
}


def make_parser():
    p = argparse.ArgumentParser("PPE ONNX inference")
    p.add_argument("--video",    default="2026-04-21_16-46-21-185888.ts")
    p.add_argument("--onnx",     default="ppe_yolox_s.onnx")
    p.add_argument("--output",   default="ppe_onnx_result.mp4")
    p.add_argument("--conf",     type=float, default=0.25)
    p.add_argument("--nms",      type=float, default=0.45)
    p.add_argument("--imsize",   type=int,   default=1024)
    return p


def preprocess(frame, imsize):
    h, w = frame.shape[:2]
    r = min(imsize / h, imsize / w)
    nh, nw = int(h * r), int(w * r)
    resized = cv2.resize(frame, (nw, nh))
    padded = np.full((imsize, imsize, 3), 114, dtype=np.uint8)
    padded[:nh, :nw] = resized
    img = padded.transpose(2, 0, 1).astype(np.float32)  # HWC -> CHW
    img = np.expand_dims(img, 0)
    return img, r


def nms(boxes, scores, iou_thresh):
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x1 - x0) * (y1 - y0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(x0[i], x0[order[1:]])
        yy0 = np.maximum(y0[i], y0[order[1:]])
        xx1 = np.minimum(x1[i], x1[order[1:]])
        yy1 = np.minimum(y1[i], y1[order[1:]])
        inter = np.maximum(0, xx1 - xx0) * np.maximum(0, yy1 - yy0)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def postprocess(output, conf_thresh, nms_thresh):
    # output: [1, N, 13] — x,y,w,h, obj_conf, cls0..cls7
    pred = output[0]  # [N, 13]
    obj_conf  = pred[:, 4]
    cls_probs = pred[:, 5:]
    cls_ids   = cls_probs.argmax(axis=1)
    cls_confs = cls_probs[np.arange(len(cls_ids)), cls_ids]
    scores    = obj_conf * cls_confs

    mask = scores > conf_thresh
    pred, scores, cls_ids = pred[mask], scores[mask], cls_ids[mask]
    if len(pred) == 0:
        return []

    # xywh -> xyxy
    boxes = np.zeros((len(pred), 4), dtype=np.float32)
    boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2
    boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2
    boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2
    boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2

    keep = nms(boxes, scores, nms_thresh)
    return list(zip(boxes[keep], scores[keep], cls_ids[keep]))


def overlap_ratio(ppe_box, person_box):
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


def draw(frame, detections, ratio):
    dets = []
    for box, score, cls_id in detections:
        cls_name = CLASSES[int(cls_id)]
        if cls_name in SKIP_CLASSES:
            continue
        x0 = int(box[0] / ratio); y0 = int(box[1] / ratio)
        x1 = int(box[2] / ratio); y1 = int(box[3] / ratio)
        dets.append((cls_name, float(score), x0, y0, x1, y1))

    persons  = [(x0, y0, x1, y1, sc) for cls, sc, x0, y0, x1, y1 in dets if cls == "person"]
    ppe_dets = [(cls, sc, x0, y0, x1, y1) for cls, sc, x0, y0, x1, y1 in dets if cls in PPE_CLASSES]

    person_ppe = {i: [] for i in range(len(persons))}
    unassigned = []

    for ppe in ppe_dets:
        cls, sc, px0, py0, px1, py1 = ppe
        cx = (px0 + px1) / 2; cy = (py0 + py1) / 2
        best_i, best_s = None, 0.0
        for i, (bx0, by0, bx1, by1, _) in enumerate(persons):
            inside  = float((bx0 <= cx <= bx1) and (by0 <= cy <= by1))
            overlap = overlap_ratio((px0, py0, px1, py1), (bx0, by0, bx1, by1))
            sm = inside + overlap
            if sm > best_s:
                best_s = sm; best_i = i
        if best_i is not None and best_s > 0.1:
            person_ppe[best_i].append(ppe)
        else:
            unassigned.append(ppe)

    for i, (bx0, by0, bx1, by1, _) in enumerate(persons):
        ppe_list = person_ppe[i]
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
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            put_label(frame, f"{cls} {sc:.2f}", bx0, label_y, color)
            (_, th), _ = cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            label_y += th + 8

        if not best_ppe:
            put_label(frame, "person", bx0, label_y, COLOR_PERSON)

    for cls, sc, x0, y0, x1, y1 in unassigned:
        color = PPE_COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        put_label(frame, f"{cls} {sc:.2f}", x0, y0, color)

    return frame


def main():
    args = make_parser().parse_args()

    print("Loading ONNX model...")
    sess = ort.InferenceSession(args.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print(f"Using provider: {sess.get_providers()[0]}")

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
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  {frame_idx}/{total}")

        inp, ratio = preprocess(frame, args.imsize)
        output = sess.run(None, {input_name: inp})[0]
        detections = postprocess(output, args.conf, args.nms)
        frame = draw(frame, detections, ratio)
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
