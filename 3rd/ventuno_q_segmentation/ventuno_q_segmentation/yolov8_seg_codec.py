# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Pure NumPy/OpenCV pre- and post-processing codec for YOLOv8n-seg."""

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np

# Standard 80 COCO class names used by Ultralytics YOLOv8n-seg.
COCO_CLASS_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

_COCO_NAME_TO_ID = {name: idx for idx, name in enumerate(COCO_CLASS_NAMES)}


@dataclass(frozen=True)
class LetterboxMeta:
    """Geometry metadata required to invert letterbox padding back to original image size."""

    orig_h: int
    orig_w: int
    input_size: int
    scale: float
    pad_x: int
    pad_y: int


def resolve_target_class_ids(target_classes: Iterable[str | int]) -> Tuple[int, ...]:
    """Resolve class names (e.g. 'person') or integer IDs into sorted unique COCO class IDs."""
    ids = set()
    for item in target_classes:
        if isinstance(item, int):
            if 0 <= item < len(COCO_CLASS_NAMES):
                ids.add(item)
            else:
                raise ValueError(f"COCO class id out of range: {item}")
        else:
            key = str(item).strip().lower()
            if key.isdigit():
                cid = int(key)
                if 0 <= cid < len(COCO_CLASS_NAMES):
                    ids.add(cid)
                else:
                    raise ValueError(f"COCO class id out of range: {cid}")
            elif key in _COCO_NAME_TO_ID:
                ids.add(_COCO_NAME_TO_ID[key])
            else:
                raise ValueError(f"Unknown COCO class name: '{item}'")
    return tuple(sorted(ids))


def preprocess_yolov8_seg(
    rgb_image: np.ndarray,
    input_size: int = 640,
    layout: str = "NHWC",
    dtype: str = "float32",
    pad_value: int = 114,
) -> Tuple[np.ndarray, LetterboxMeta]:
    """Letterbox-resize an HxWx3 RGB uint8 image into a YOLOv8n-seg input tensor."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {rgb_image.shape}")

    orig_h, orig_w = rgb_image.shape[:2]
    scale = min(input_size / float(orig_w), input_size / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2

    canvas = np.full((input_size, input_size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    if dtype == "float32":
        tensor = canvas.astype(np.float32) * (1.0 / 255.0)
    elif dtype == "uint8":
        tensor = canvas
    else:
        raise ValueError(f"Unsupported input dtype: {dtype}")

    layout_upper = layout.upper()
    if layout_upper == "NCHW":
        tensor = np.transpose(tensor, (2, 0, 1))
    elif layout_upper != "NHWC":
        raise ValueError(f"Unsupported input layout: {layout}")

    tensor = np.ascontiguousarray(tensor[None, ...])
    meta = LetterboxMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        input_size=input_size,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    return tensor, meta


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Pure NumPy greedy NMS returning kept indices sorted by descending score."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def _normalize_det_and_protos(
    det_output: np.ndarray,
    proto_output: np.ndarray,
    num_classes: int = 80,
    num_mask_coeffs: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize YOLOv8-seg outputs to det (N, 4+C+M) and protos (M, H_m, W_m)."""
    det = np.asarray(det_output, dtype=np.float32)
    protos = np.asarray(proto_output, dtype=np.float32)

    if det.ndim == 3 and det.shape[0] == 1:
        det = det[0]
    if det.ndim != 2:
        raise ValueError(f"Expected 2D/3D detection tensor, got shape {det_output.shape}")

    expected_ch = 4 + num_classes + num_mask_coeffs
    if det.shape[0] == expected_ch and det.shape[1] != expected_ch:
        det = det.T
    elif det.shape[1] != expected_ch:
        raise ValueError(
            f"Detection tensor shape {det_output.shape} does not match {expected_ch} channels"
        )

    if protos.ndim == 4 and protos.shape[0] == 1:
        protos = protos[0]
    if protos.ndim != 3:
        raise ValueError(f"Expected 3D/4D proto tensor, got shape {proto_output.shape}")

    if protos.shape[2] == num_mask_coeffs and protos.shape[0] != num_mask_coeffs:
        protos = np.transpose(protos, (2, 0, 1))
    elif protos.shape[0] != num_mask_coeffs:
        raise ValueError(
            f"Proto tensor shape {proto_output.shape} does not match {num_mask_coeffs} mask coeffs"
        )

    return det, protos


def postprocess_yolov8_seg(
    det_output: np.ndarray,
    proto_output: np.ndarray,
    meta: LetterboxMeta,
    target_class_ids: Sequence[int] = (0,),
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    mask_threshold: float = 0.5,
    max_detections: int = 64,
    num_classes: int = 80,
    num_mask_coeffs: int = 32,
) -> np.ndarray:
    """Decode YOLOv8n-seg outputs into an orig_h x orig_w mono8 mask (0=static, 255=dynamic)."""
    empty_mask = np.zeros((meta.orig_h, meta.orig_w), dtype=np.uint8)
    if not target_class_ids:
        return empty_mask

    det, protos = _normalize_det_and_protos(
        det_output,
        proto_output,
        num_classes=num_classes,
        num_mask_coeffs=num_mask_coeffs,
    )

    class_scores = det[:, 4:4 + num_classes]
    target_ids_arr = np.asarray(target_class_ids, dtype=np.int64)
    target_scores = class_scores[:, target_ids_arr]
    best_scores = target_scores.max(axis=1)

    keep_mask = best_scores >= conf_threshold
    if not np.any(keep_mask):
        return empty_mask

    det_sel = det[keep_mask]
    scores_sel = best_scores[keep_mask]

    cx = det_sel[:, 0]
    cy = det_sel[:, 1]
    bw = det_sel[:, 2]
    bh = det_sel[:, 3]

    # Handle normalized [0, 1] box outputs as well as pixel [0, input_size] outputs.
    if np.max(np.abs(det_sel[:, :4])) <= 2.0:
        cx = cx * meta.input_size
        cy = cy * meta.input_size
        bw = bw * meta.input_size
        bh = bh * meta.input_size

    boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
    boxes = np.clip(boxes, 0.0, float(meta.input_size))

    nms_idx = _nms_xyxy(boxes, scores_sel, iou_threshold)[:max_detections]
    if nms_idx.size == 0:
        return empty_mask

    boxes_kept = boxes[nms_idx]
    coeffs_kept = det_sel[nms_idx, 4 + num_classes:4 + num_classes + num_mask_coeffs]

    mh, mw = protos.shape[1], protos.shape[2]
    # (K, M) @ (M, mh*mw) -> (K, mh, mw)
    raw_masks = coeffs_kept @ protos.reshape(num_mask_coeffs, -1)
    raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -20.0, 20.0)))
    raw_masks = raw_masks.reshape(-1, mh, mw)

    scale_x = mw / float(meta.input_size)
    scale_y = mh / float(meta.input_size)
    combined_proto = np.zeros((mh, mw), dtype=np.uint8)

    for inst_mask, box in zip(raw_masks, boxes_kept):
        x1 = max(0, min(mw, int(np.floor(box[0] * scale_x))))
        y1 = max(0, min(mh, int(np.floor(box[1] * scale_y))))
        x2 = max(x1, min(mw, int(np.ceil(box[2] * scale_x))))
        y2 = max(y1, min(mh, int(np.ceil(box[3] * scale_y))))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = inst_mask[y1:y2, x1:x2] >= mask_threshold
        combined_proto[y1:y2, x1:x2] = np.where(crop, 255, combined_proto[y1:y2, x1:x2])

    if not np.any(combined_proto):
        return empty_mask

    # Upsample to letterboxed input resolution, strip padding, then resize to original image size.
    mask_letterbox = cv2.resize(
        combined_proto,
        (meta.input_size, meta.input_size),
        interpolation=cv2.INTER_NEAREST,
    )
    unpad_h = max(1, int(round(meta.orig_h * meta.scale)))
    unpad_w = max(1, int(round(meta.orig_w * meta.scale)))
    y_end = min(meta.input_size, meta.pad_y + unpad_h)
    x_end = min(meta.input_size, meta.pad_x + unpad_w)
    mask_unpadded = mask_letterbox[meta.pad_y:y_end, meta.pad_x:x_end]

    mask_orig = cv2.resize(
        mask_unpadded,
        (meta.orig_w, meta.orig_h),
        interpolation=cv2.INTER_NEAREST,
    )
    return np.where(mask_orig > 0, np.uint8(255), np.uint8(0))


def render_mask_overlay(rgb_image: np.ndarray, mono8_mask: np.ndarray) -> np.ndarray:
    """Blend a red overlay onto an RGB uint8 image for RViz2 debugging."""
    overlay = rgb_image.copy()
    fg = mono8_mask > 0
    if np.any(fg):
        overlay[fg, 0] = np.clip(
            overlay[fg, 0].astype(np.uint16) // 2 + 127, 0, 255
        ).astype(np.uint8)
        overlay[fg, 1] = overlay[fg, 1] // 2
        overlay[fg, 2] = overlay[fg, 2] // 2
    return overlay
