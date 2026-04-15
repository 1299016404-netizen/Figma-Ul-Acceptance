#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from skimage.metrics import structural_similarity

try:
    import pytesseract  # type: ignore
except ImportError:
    pytesseract = None


SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}
CATEGORY_ORDER = {
    "layout": 0,
    "size": 1,
    "typography": 2,
    "spacing": 3,
    "color": 4,
    "radius": 5,
    "content": 6,
    "visual": 7,
}
OVERLAY_ALPHA = 0.6


@dataclass
class Issue:
    issue_id: str
    category: str
    severity: str
    title: str
    summary: str
    expected: str
    actual: str
    bbox: tuple[int, int, int, int]
    metrics: dict[str, Any]
    confidence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a Figma export and a page screenshot, then generate an interactive HTML report."
    )
    parser.add_argument("--design", required=True, help="Absolute path to the reference design image.")
    parser.add_argument("--actual", required=True, help="Absolute path to the implementation screenshot.")
    parser.add_argument("--output", required=True, help="Directory where the report artifacts will be written.")
    parser.add_argument("--label", default="ui-acceptance", help="Optional label shown in the report header.")
    parser.add_argument("--color-tolerance", type=float, default=18.0, help="Delta threshold in Lab space.")
    parser.add_argument("--min-region-area", type=int, default=72, help="Suppress diff regions smaller than this.")
    parser.add_argument("--max-side", type=int, default=1800, help="Scale large images down before alignment.")
    parser.add_argument(
        "--ignore-system-ui",
        choices=("auto", "on", "off"),
        default="auto",
        help="Ignore mobile system UI such as status bars and home/gesture indicators.",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "force", "off"),
        default="auto",
        help="Use OCR when Tesseract is available, require it, or disable it entirely.",
    )
    parser.add_argument("--ocr-lang", default="eng", help="OCR language code passed to Tesseract.")
    parser.add_argument("--skip-align", action="store_true", help="Skip feature alignment and only resize actual.")
    return parser.parse_args()


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    alpha = None
    if image.shape[2] == 4:
        alpha = image[:, :, 3].copy()
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image, alpha


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    path.write_bytes(encoded.tobytes())


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = clamp_box(box, image.shape[1], image.shape[0])
    return image[y : y + h, x : x + w]


def bbox_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = float((x1 - x0) * (y1 - y0))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union else 0.0


def union_box(boxes: Iterable[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    boxes = list(boxes)
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[0] + box[2] for box in boxes)
    y1 = max(box[1] + box[3] for box in boxes)
    return x0, y0, x1 - x0, y1 - y0


def box_contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    cx, cy = bbox_center(inner)
    return ox <= cx <= ox + ow and oy <= cy <= oy + oh


def crop_content(image: np.ndarray, alpha: np.ndarray | None, padding: int = 8) -> np.ndarray:
    height, width = image.shape[:2]
    if alpha is not None and np.any(alpha > 0):
        mask = alpha > 0
        coords = np.argwhere(mask)
        if coords.size == 0:
            return image
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        y0 = max(0, int(y0) - padding)
        x0 = max(0, int(x0) - padding)
        y1 = min(height, int(y1) + padding)
        x1 = min(width, int(x1) + padding)
        return image[y0:y1, x0:x1]

    border_pixels = np.concatenate([image[0, :, :], image[-1, :, :], image[:, 0, :], image[:, -1, :]], axis=0)
    border_color = np.median(border_pixels.astype(np.float32), axis=0)
    delta = np.linalg.norm(image.astype(np.float32) - border_color, axis=2)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)

    row_signal = np.mean(delta > 10.0, axis=1) + np.mean(edges > 0, axis=1) * 0.5
    col_signal = np.mean(delta > 10.0, axis=0) + np.mean(edges > 0, axis=0) * 0.5

    def scan_forward(signal: np.ndarray, max_trim: int) -> int:
        trim = 0
        while trim < max_trim and float(signal[trim]) < 0.03:
            trim += 1
        return max(0, trim - 1)

    def scan_backward(signal: np.ndarray, max_trim: int) -> int:
        trim = 0
        index = len(signal) - 1
        while trim < max_trim and index - trim >= 0 and float(signal[index - trim]) < 0.03:
            trim += 1
        return max(0, trim - 1)

    max_trim_y = max(0, min(height // 8, 80))
    max_trim_x = max(0, min(width // 8, 80))
    top_trim = scan_forward(row_signal, max_trim_y)
    bottom_trim = scan_backward(row_signal, max_trim_y)
    left_trim = scan_forward(col_signal, max_trim_x)
    right_trim = scan_backward(col_signal, max_trim_x)

    if top_trim == 0 and bottom_trim == 0 and left_trim == 0 and right_trim == 0:
        return image

    y0 = max(0, top_trim - padding)
    x0 = max(0, left_trim - padding)
    y1 = min(height, height - bottom_trim + padding)
    x1 = min(width, width - right_trim + padding)
    if (y1 - y0) < height * 0.7 or (x1 - x0) < width * 0.7:
        return image
    return image[y0:y1, x0:x1]


def resize_to_limit(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / float(max(height, width)))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def compute_row_activity(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    activity = np.mean(np.abs(grad_x) + np.abs(grad_y), axis=1)
    kernel = np.ones(9, dtype=np.float32) / 9.0
    return np.convolve(activity, kernel, mode="same")


def looks_like_mobile_canvas(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    return width <= 1024 and (height / max(width, 1)) >= 1.55


def infer_system_ui_bands(image: np.ndarray, force: bool = False) -> dict[str, Any]:
    height, width = image.shape[:2]
    if not force and not looks_like_mobile_canvas(image):
        return {"enabled": False, "top": 0, "bottom": 0}
    default_top = int(np.clip(round(height * 0.045), 20, 72))
    default_bottom = int(np.clip(round(height * 0.05), 18, 88))
    activity = compute_row_activity(image)
    middle_start = min(height - 1, int(height * 0.18))
    middle_end = max(middle_start + 1, int(height * 0.82))
    baseline = float(np.median(activity[middle_start:middle_end])) if middle_end > middle_start else float(np.median(activity))
    threshold = max(4.0, baseline * 0.32)

    top = default_top
    top_search_end = min(height // 6, max(default_top * 2, default_top + 12))
    for index in range(max(10, default_top // 2), max(max(11, default_top // 2 + 1), top_search_end)):
        segment = activity[index : min(height, index + 6)]
        if segment.size and float(segment.mean()) >= threshold:
            top = max(default_top, index - 2)
            break

    bottom = default_bottom
    bottom_search_start = max(height - max(default_bottom * 3, int(height * 0.14)), height // 2)
    for index in range(height - max(10, default_bottom // 2) - 1, bottom_search_start, -1):
        segment = activity[max(0, index - 5) : index + 1]
        if segment.size and float(segment.mean()) >= threshold:
            bottom = max(default_bottom, height - index - 3)
            break

    top = int(np.clip(top, 12, min(96, int(height * 0.12))))
    bottom = int(np.clip(bottom, 12, min(110, int(height * 0.12))))
    return {"enabled": True, "top": top, "bottom": bottom}


def build_valid_mask(shape: tuple[int, int], top_ignore: int = 0, bottom_ignore: int = 0) -> np.ndarray:
    height, width = shape
    mask = np.ones((height, width), dtype=np.uint8) * 255
    if top_ignore > 0:
        mask[:top_ignore, :] = 0
    if bottom_ignore > 0:
        mask[height - bottom_ignore :, :] = 0
    return mask


def build_pair_valid_mask(reference: np.ndarray, target: np.ndarray, mode: str) -> tuple[np.ndarray, dict[str, Any]]:
    if mode == "off":
        return build_valid_mask(reference.shape[:2]), {"enabled": False, "top": 0, "bottom": 0, "mode": mode}
    force = mode == "on"
    reference_bands = infer_system_ui_bands(reference, force=force)
    target_bands = infer_system_ui_bands(target, force=force)
    enabled = reference_bands["enabled"] or target_bands["enabled"]
    if not enabled:
        return build_valid_mask(reference.shape[:2]), {"enabled": False, "top": 0, "bottom": 0, "mode": mode}
    top_ignore = max(reference_bands["top"], target_bands["top"])
    bottom_ignore = max(reference_bands["bottom"], target_bands["bottom"])
    return build_valid_mask(reference.shape[:2], top_ignore, bottom_ignore), {
        "enabled": True,
        "top": top_ignore,
        "bottom": bottom_ignore,
        "mode": mode,
    }


def preprocess_for_alignment(image: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.equalizeHist(gray)
    if valid_mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=valid_mask)
    return gray


def decompose_similarity(matrix: np.ndarray) -> tuple[float, float, float, float]:
    scale = float(math.sqrt(float(matrix[0, 0]) ** 2 + float(matrix[1, 0]) ** 2))
    rotation_deg = float(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
    return rotation_deg, scale, float(matrix[0, 2]), float(matrix[1, 2])


def is_safe_similarity(matrix: np.ndarray, shape: tuple[int, int]) -> bool:
    height, width = shape
    rotation_deg, scale, translate_x, translate_y = decompose_similarity(matrix)
    if abs(rotation_deg) > 2.0:
        return False
    if not 0.94 <= scale <= 1.06:
        return False
    if abs(translate_x) > width * 0.12 or abs(translate_y) > height * 0.12:
        return False
    return True


def refine_translation(
    reference: np.ndarray, target: np.ndarray, valid_mask: np.ndarray | None
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = reference.shape[:2]
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    if valid_mask is not None:
        mask = valid_mask.astype(np.uint8)
        reference_gray = np.where(mask > 0, reference_gray, 0.0)
        target_gray = np.where(mask > 0, target_gray, 0.0)
    else:
        mask = None
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6)
    try:
        ecc_score, warp_matrix = cv2.findTransformECC(
            reference_gray, target_gray, warp_matrix, cv2.MOTION_TRANSLATION, criteria, mask, 3
        )
        translate_x = float(warp_matrix[0, 2])
        translate_y = float(warp_matrix[1, 2])
        if abs(translate_x) > width * 0.08 or abs(translate_y) > height * 0.08:
            return target, {"applied": False}
        aligned = cv2.warpAffine(
            target,
            warp_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, {
            "applied": True,
            "ecc": float(ecc_score),
            "translate_x": round(translate_x, 3),
            "translate_y": round(translate_y, 3),
        }
    except cv2.error:
        return target, {"applied": False}


def align_to_reference(
    reference: np.ndarray, target: np.ndarray, valid_mask: np.ndarray | None, skip_align: bool
) -> tuple[np.ndarray, dict[str, Any]]:
    ref_h, ref_w = reference.shape[:2]
    resized_target = cv2.resize(target, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
    if skip_align:
        return resized_target, {"method": "resize-only", "inliers": 0}

    ref_gray = preprocess_for_alignment(reference, valid_mask)
    tgt_gray = preprocess_for_alignment(resized_target, valid_mask)
    orb = cv2.ORB_create(nfeatures=5000, fastThreshold=7)
    keypoints_ref, desc_ref = orb.detectAndCompute(ref_gray, valid_mask)
    keypoints_tgt, desc_tgt = orb.detectAndCompute(tgt_gray, valid_mask)
    if desc_ref is not None and desc_tgt is not None and len(keypoints_ref) >= 12 and len(keypoints_tgt) >= 12:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        raw_matches = matcher.knnMatch(desc_tgt, desc_ref, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good_matches.append(first)
        if len(good_matches) >= 12:
            src = np.float32([keypoints_tgt[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst = np.float32([keypoints_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            matrix, inlier_mask = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000, confidence=0.995
            )
            if matrix is not None and inlier_mask is not None:
                inliers = int(inlier_mask.sum())
                if inliers >= 10 and is_safe_similarity(matrix, (ref_h, ref_w)):
                    warped = cv2.warpAffine(
                        resized_target,
                        matrix,
                        (ref_w, ref_h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    refined, translation_meta = refine_translation(reference, warped, valid_mask)
                    rotation_deg, scale, translate_x, translate_y = decompose_similarity(matrix)
                    meta = {
                        "method": "partial-affine",
                        "inliers": inliers,
                        "matches": len(good_matches),
                        "rotation_deg": round(rotation_deg, 3),
                        "scale": round(scale, 4),
                        "translate_x": round(translate_x, 3),
                        "translate_y": round(translate_y, 3),
                    }
                    if translation_meta["applied"]:
                        meta["method"] = "partial-affine+translation"
                        meta["translation_refine"] = translation_meta
                        return refined, meta
                    return warped, meta

    refined, translation_meta = refine_translation(reference, resized_target, valid_mask)
    if translation_meta["applied"]:
        return refined, {"method": "translation-only", **translation_meta}
    return resized_target, {"method": "resize-fallback", "inliers": 0}


def filter_boxes_by_mask(
    boxes: list[tuple[int, int, int, int]], valid_mask: np.ndarray | None, overlap_threshold: float
) -> list[tuple[int, int, int, int]]:
    if valid_mask is None:
        return dedupe_boxes(boxes, overlap_threshold=overlap_threshold)
    filtered = []
    for box in boxes:
        x, y, w, h = clamp_box(box, valid_mask.shape[1], valid_mask.shape[0])
        roi = valid_mask[y : y + h, x : x + w]
        coverage = float(np.count_nonzero(roi)) / float(max(1, roi.size))
        center_x = min(valid_mask.shape[1] - 1, x + w // 2)
        center_y = min(valid_mask.shape[0] - 1, y + h // 2)
        if coverage < 0.6 or valid_mask[center_y, center_x] == 0:
            continue
        filtered.append((x, y, w, h))
    return dedupe_boxes(filtered, overlap_threshold=overlap_threshold)


def detect_component_boxes(
    image: np.ndarray, min_region_area: int, valid_mask: np.ndarray | None = None
) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    if valid_mask is not None:
        edges = cv2.bitwise_and(edges, edges, mask=valid_mask)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < max(min_region_area * 4, 300) or area > image_area * 0.85:
            continue
        if w < 36 or h < 24:
            continue
        if max(w, h) / max(1, min(w, h)) > 20 and min(w, h) < 24:
            continue
        edge_density = float(np.count_nonzero(edges[y : y + h, x : x + w])) / float(max(1, area))
        if edge_density > 0.12:
            continue
        boxes.append((x, y, w, h))
    return filter_boxes_by_mask(boxes, valid_mask, overlap_threshold=0.82)


def merge_text_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    merged = True
    result = boxes[:]
    while merged:
        merged = False
        next_boxes: list[tuple[int, int, int, int]] = []
        while result:
            current = result.pop(0)
            cx, cy, cw, ch = current
            changed = False
            remaining = []
            for candidate in result:
                ox = max(cx, candidate[0])
                oy = max(cy, candidate[1])
                ox2 = min(cx + cw, candidate[0] + candidate[2])
                oy2 = min(cy + ch, candidate[1] + candidate[3])
                vertical_overlap = max(0, oy2 - oy)
                same_line = vertical_overlap >= min(ch, candidate[3]) * 0.45
                gap = max(candidate[0] - (cx + cw), cx - (candidate[0] + candidate[2]), 0)
                if same_line and gap <= max(14, min(ch, candidate[3]) * 2):
                    current = union_box([current, candidate])
                    cx, cy, cw, ch = current
                    changed = True
                    merged = True
                else:
                    remaining.append(candidate)
            result = remaining
            next_boxes.append(current)
            if changed:
                break
        result.extend(next_boxes)
    return dedupe_boxes(result, overlap_threshold=0.9)


def detect_text_boxes(image: np.ndarray, valid_mask: np.ndarray | None = None) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    dark = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11
    )
    light = cv2.adaptiveThreshold(
        255 - blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11
    )
    mask = cv2.bitwise_or(dark, light)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    if valid_mask is not None:
        mask = cv2.bitwise_and(mask, mask, mask=valid_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, image.shape[1] // 70), 3))
    mask = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 96 or w < 24 or h < 8 or h > max(120, image.shape[0] // 4):
            continue
        if w / max(h, 1) < 1.2:
            continue
        boxes.append((x, y, w, h))
    edges = cv2.Canny(blur, 60, 180)
    if valid_mask is not None:
        edges = cv2.bitwise_and(edges, edges, mask=valid_mask)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, image.shape[1] // 35), 3))
    edge_mask = cv2.dilate(edges, edge_kernel, iterations=1)
    edge_contours, _ = cv2.findContours(edge_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in edge_contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 120 or w < 32 or h < 8 or h > max(140, image.shape[0] // 3):
            continue
        if w / max(h, 1) < 1.5:
            continue
        boxes.append((x, y, w, h))
    mser = cv2.MSER_create()
    for source in (gray, 255 - gray):
        _, mser_boxes = mser.detectRegions(source)
        for x, y, w, h in mser_boxes:
            area = w * h
            if area < 96 or area > image.shape[0] * image.shape[1] * 0.15:
                continue
            if w < 20 or h < 8 or h > max(120, image.shape[0] // 3):
                continue
            if w / max(h, 1) < 1.1:
                continue
            boxes.append((x, y, w, h))
    return filter_boxes_by_mask(merge_text_boxes(boxes), valid_mask, overlap_threshold=0.9)


def dedupe_boxes(boxes: list[tuple[int, int, int, int]], overlap_threshold: float) -> list[tuple[int, int, int, int]]:
    deduped: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        if all(bbox_iou(box, existing) < overlap_threshold for existing in deduped):
            deduped.append(box)
    return sorted(deduped, key=lambda item: (item[1], item[0]))


def match_regions(
    reference_boxes: list[tuple[int, int, int, int]], actual_boxes: list[tuple[int, int, int, int]]
) -> tuple[list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], float]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    matches = []
    used_actual: set[int] = set()
    for reference_box in reference_boxes:
        rx, ry, rw, rh = reference_box
        r_center = bbox_center(reference_box)
        best_idx = -1
        best_score = 0.0
        for index, actual_box in enumerate(actual_boxes):
            if index in used_actual:
                continue
            a_center = bbox_center(actual_box)
            center_distance = math.dist(r_center, a_center)
            size_reference = max(math.hypot(rw, rh), 1.0)
            center_score = max(0.0, 1.0 - center_distance / max(40.0, size_reference * 0.85))
            iou = bbox_iou(reference_box, actual_box)
            area_ratio = min(rw * rh, actual_box[2] * actual_box[3]) / max(rw * rh, actual_box[2] * actual_box[3])
            score = iou * 0.55 + center_score * 0.30 + area_ratio * 0.15
            if score > best_score:
                best_score = score
                best_idx = index
        if best_idx >= 0 and best_score >= 0.33:
            used_actual.add(best_idx)
            matches.append((reference_box, actual_boxes[best_idx], best_score))
    unmatched_reference = [box for box in reference_boxes if all(box != matched[0] for matched in matches)]
    unmatched_actual = [box for idx, box in enumerate(actual_boxes) if idx not in used_actual]
    return matches, unmatched_reference, unmatched_actual


def dominant_color(image: np.ndarray) -> tuple[str, np.ndarray]:
    if image.size == 0:
        return "#000000", np.array([0, 0, 0], dtype=np.float32)
    pixels = image.reshape(-1, 3)
    if len(pixels) > 5000:
        indices = np.linspace(0, len(pixels) - 1, 5000, dtype=int)
        pixels = pixels[indices]
    quantized = (pixels // 16) * 16
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    color = colors[counts.argmax()].astype(np.float32)
    rgb = tuple(int(channel) for channel in color[::-1])
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}", color


def lab_distance(color_a: np.ndarray, color_b: np.ndarray) -> float:
    sample = np.array([[color_a.astype(np.uint8), color_b.astype(np.uint8)]], dtype=np.uint8)
    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[0, 0] - lab[0, 1]))


def estimate_fill_mask(image: np.ndarray) -> np.ndarray | None:
    if image.size == 0:
        return None
    height, width = image.shape[:2]
    inner = image[height // 4 : max(height // 4 + 1, (height * 3) // 4), width // 4 : max(width // 4 + 1, (width * 3) // 4)]
    center_color = np.median(inner.reshape(-1, 3), axis=0)
    delta = np.linalg.norm(image.astype(np.float32) - center_color, axis=2)
    mask = (delta < 26.0).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < image.shape[0] * image.shape[1] * 0.25:
        return None
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [contour], -1, 255, thickness=cv2.FILLED)
    return clean


def first_foreground_offset(line: np.ndarray) -> float | None:
    indices = np.flatnonzero(line > 0)
    if indices.size == 0:
        return None
    return float(indices[0])


def last_foreground_offset(line: np.ndarray) -> float | None:
    indices = np.flatnonzero(line > 0)
    if indices.size == 0:
        return None
    return float(len(line) - 1 - indices[-1])


def estimate_corner_radius(image: np.ndarray) -> float | None:
    mask = estimate_fill_mask(image)
    if mask is None:
        return None
    offsets: list[float] = []
    rows = max(2, min(8, mask.shape[0] // 6))
    cols = max(2, min(8, mask.shape[1] // 6))
    for row in range(rows):
        for value in (first_foreground_offset(mask[row, :]), last_foreground_offset(mask[row, :])):
            if value is not None:
                offsets.append(value)
    for col in range(cols):
        for value in (first_foreground_offset(mask[:, col]), last_foreground_offset(mask[:, col])):
            if value is not None:
                offsets.append(value)
    if not offsets:
        return None
    return float(np.median(offsets))


def build_text_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    dark = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 7
    )
    light = cv2.adaptiveThreshold(
        255 - blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 7
    )
    mask = cv2.bitwise_or(dark, light)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))


def estimate_text_metrics(image: np.ndarray) -> dict[str, float]:
    mask = build_text_mask(image)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for index in range(1, num_labels):
        x, y, w, h, area = stats[index]
        if area < 3 or w < 1 or h < 2:
            continue
        if area > image.shape[0] * image.shape[1] * 0.15 or h > image.shape[0] * 0.95:
            continue
        components.append((x, y, w, h, area))
    if not components:
        return {"glyph_height": 0.0, "glyph_gap": 0.0, "ink_ratio": 0.0}
    components.sort(key=lambda item: item[0])
    gaps = []
    last_end = None
    for x, _, w, _, _ in components:
        if last_end is not None:
            gap = x - last_end
            if gap >= 0:
                gaps.append(gap)
        last_end = x + w
    heights = [component[3] for component in components]
    areas = [component[4] for component in components]
    return {
        "glyph_height": float(np.median(heights)),
        "glyph_gap": float(np.median(gaps)) if gaps else 0.0,
        "ink_ratio": float(sum(areas) / float(image.shape[0] * image.shape[1])),
    }


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def ocr_available(mode: str) -> bool:
    ready = pytesseract is not None and shutil.which("tesseract") is not None
    if mode == "force" and not ready:
        raise RuntimeError("OCR was forced, but pytesseract or the tesseract binary is not available.")
    return ready and mode != "off"


def extract_text_via_ocr(image: np.ndarray, lang: str) -> str:
    if pytesseract is None:
        return ""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    text = pytesseract.image_to_string(rgb, config="--psm 7", lang=lang)
    if not normalize_text(text):
        inverted = cv2.cvtColor(255 - image, cv2.COLOR_BGR2RGB)
        text = pytesseract.image_to_string(inverted, config="--psm 7", lang=lang)
    return normalize_text(text)


def analyze_difference_maps(
    reference: np.ndarray, actual: np.ndarray, color_tolerance: float, valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    actual_lab = cv2.cvtColor(actual, cv2.COLOR_BGR2LAB).astype(np.float32)
    if valid_mask is not None:
        ref_lab[valid_mask == 0] = 0
        actual_lab[valid_mask == 0] = 0
    delta = np.linalg.norm(ref_lab - actual_lab, axis=2)
    color_mask = (delta > color_tolerance).astype(np.uint8) * 255
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    actual_gray = cv2.cvtColor(actual, cv2.COLOR_BGR2GRAY)
    if valid_mask is not None:
        ref_gray = np.where(valid_mask > 0, ref_gray, 0).astype(np.uint8)
        actual_gray = np.where(valid_mask > 0, actual_gray, 0).astype(np.uint8)
    ssim_score, ssim_map = structural_similarity(ref_gray, actual_gray, full=True)
    ssim_mask = ((1.0 - ssim_map) * 255.0).astype(np.uint8)
    _, ssim_mask = cv2.threshold(ssim_mask, 34, 255, cv2.THRESH_BINARY)
    combined = cv2.bitwise_or(color_mask, ssim_mask)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
    if valid_mask is not None:
        combined = cv2.bitwise_and(combined, combined, mask=valid_mask)
    return combined, float(ssim_score)


def extract_diff_regions(mask: np.ndarray, min_region_area: int) -> list[tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_region_area:
            regions.append((x, y, w, h))
    return dedupe_boxes(regions, overlap_threshold=0.9)


def tighten_box_to_mask(box: tuple[int, int, int, int], mask: np.ndarray, padding: int = 4) -> tuple[int, int, int, int]:
    x, y, w, h = clamp_box(box, mask.shape[1], mask.shape[0])
    roi = mask[y : y + h, x : x + w]
    coords = np.argwhere(roi > 0)
    if coords.size == 0:
        return x, y, w, h
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    tightened = (x + int(x0) - padding, y + int(y0) - padding, int(x1 - x0) + padding * 2, int(y1 - y0) + padding * 2)
    return clamp_box(tightened, mask.shape[1], mask.shape[0])


def precise_region_from_boxes(
    boxes: list[tuple[int, int, int, int]], diff_mask: np.ndarray, padding: int = 4
) -> tuple[int, int, int, int]:
    return tighten_box_to_mask(union_box(boxes), diff_mask, padding=padding)


def format_box(box: tuple[int, int, int, int]) -> str:
    x, y, w, h = box
    return f"x={x}, y={y}, w={w}, h={h}"


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def add_issue(
    issues: list[Issue],
    category: str,
    severity: str,
    title: str,
    summary: str,
    expected: str,
    actual: str,
    bbox: tuple[int, int, int, int],
    metrics: dict[str, Any],
    confidence: float,
) -> None:
    issue_id = f"{category}-{len(issues) + 1:03d}"
    issues.append(
        Issue(
            issue_id=issue_id,
            category=category,
            severity=severity,
            title=title,
            summary=summary,
            expected=expected,
            actual=actual,
            bbox=tuple(int(value) for value in bbox),
            metrics=to_builtin(metrics),
            confidence=round(float(confidence), 3),
        )
    )


def compare_components(
    reference: np.ndarray,
    actual: np.ndarray,
    component_matches: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], float]],
    reference_text_boxes: list[tuple[int, int, int, int]],
    actual_text_boxes: list[tuple[int, int, int, int]],
    color_tolerance: float,
    diff_mask: np.ndarray,
) -> list[Issue]:
    issues: list[Issue] = []
    for reference_box, actual_box, score in component_matches:
        rx, ry, rw, rh = reference_box
        ax, ay, aw, ah = actual_box
        reference_roi = crop_box(reference, reference_box)
        actual_roi = crop_box(actual, actual_box)
        width_delta = aw - rw
        height_delta = ah - rh
        shift = math.dist(bbox_center(reference_box), bbox_center(actual_box))
        focused_box = precise_region_from_boxes([reference_box, actual_box], diff_mask)
        if abs(width_delta) >= max(4, rw * 0.08) or abs(height_delta) >= max(4, rh * 0.08):
            severity = "high" if max(abs(width_delta), abs(height_delta)) >= max(10, min(rw, rh) * 0.15) else "medium"
            add_issue(
                issues,
                "size",
                severity,
                "Component size drift",
                f"Matched component size changed by {width_delta:+d}px width and {height_delta:+d}px height.",
                f"{rw}x{rh}px at {format_box(reference_box)}",
                f"{aw}x{ah}px at {format_box(actual_box)}",
                focused_box,
                {"width_delta": width_delta, "height_delta": height_delta},
                score,
            )
        if shift >= max(6.0, min(rw, rh) * 0.08):
            severity = "high" if shift >= max(12.0, min(rw, rh) * 0.16) else "medium"
            add_issue(
                issues,
                "layout",
                severity,
                "Component position drift",
                f"Matched component center moved by {shift:.1f}px after alignment.",
                f"center {tuple(round(value, 1) for value in bbox_center(reference_box))}",
                f"center {tuple(round(value, 1) for value in bbox_center(actual_box))}",
                focused_box,
                {"center_shift": round(shift, 2)},
                score,
            )

        ref_color_hex, ref_color = dominant_color(reference_roi)
        actual_color_hex, actual_color = dominant_color(actual_roi)
        color_delta = lab_distance(ref_color, actual_color)
        if color_delta > color_tolerance * 1.2:
            severity = "medium" if color_delta < color_tolerance * 2.2 else "high"
            add_issue(
                issues,
                "color",
                severity,
                "Color mismatch",
                f"Dominant surface color differs by DeltaE {color_delta:.2f} in the matched region.",
                ref_color_hex,
                actual_color_hex,
                focused_box,
                {"delta_e": round(color_delta, 2)},
                min(0.99, score + 0.1),
            )

        ref_radius = estimate_corner_radius(reference_roi)
        actual_radius = estimate_corner_radius(actual_roi)
        if ref_radius is not None and actual_radius is not None:
            radius_delta = abs(actual_radius - ref_radius)
            if radius_delta >= 3.0:
                add_issue(
                    issues,
                    "radius",
                    "medium" if radius_delta < 6.0 else "high",
                    "Corner radius mismatch",
                    f"Rounded corner estimate differs by {radius_delta:.1f}px.",
                    f"{ref_radius:.1f}px",
                    f"{actual_radius:.1f}px",
                    focused_box,
                    {"radius_delta": round(radius_delta, 2)},
                    min(0.95, score + 0.08),
                )

        ref_children = [box for box in reference_text_boxes if box_contains(reference_box, box)]
        actual_children = [box for box in actual_text_boxes if box_contains(actual_box, box)]
        if ref_children and actual_children:
            ref_union = union_box(ref_children)
            actual_union = union_box(actual_children)
            ref_padding = {
                "left": ref_union[0] - rx,
                "right": rx + rw - (ref_union[0] + ref_union[2]),
                "top": ref_union[1] - ry,
                "bottom": ry + rh - (ref_union[1] + ref_union[3]),
            }
            actual_padding = {
                "left": actual_union[0] - ax,
                "right": ax + aw - (actual_union[0] + actual_union[2]),
                "top": actual_union[1] - ay,
                "bottom": ay + ah - (actual_union[1] + actual_union[3]),
            }
            max_delta = max(abs(actual_padding[side] - ref_padding[side]) for side in ref_padding)
            if max_delta >= 4:
                padding_box = precise_region_from_boxes([reference_box, actual_box, ref_union, actual_union], diff_mask)
                add_issue(
                    issues,
                    "spacing",
                    "medium" if max_delta < 10 else "high",
                    "Container padding drift",
                    f"Inner padding changed by up to {max_delta}px around the matched text content.",
                    ", ".join(f"{key}:{value}px" for key, value in ref_padding.items()),
                    ", ".join(f"{key}:{value}px" for key, value in actual_padding.items()),
                    padding_box,
                    {"max_padding_delta": max_delta},
                    min(0.94, score + 0.07),
                )
    return issues


def compare_text_boxes(
    reference: np.ndarray,
    actual: np.ndarray,
    text_matches: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], float]],
    enable_ocr: bool,
    ocr_lang: str,
    diff_mask: np.ndarray,
) -> list[Issue]:
    issues: list[Issue] = []
    sorted_matches = sorted(text_matches, key=lambda item: (item[0][1], item[0][0]))
    for index, (reference_box, actual_box, score) in enumerate(sorted_matches):
        reference_roi = crop_box(reference, reference_box)
        actual_roi = crop_box(actual, actual_box)
        ref_metrics = estimate_text_metrics(reference_roi)
        actual_metrics = estimate_text_metrics(actual_roi)
        line_height_delta = abs(actual_box[3] - reference_box[3])
        glyph_height_delta = abs(actual_metrics["glyph_height"] - ref_metrics["glyph_height"])
        gap_delta = abs(actual_metrics["glyph_gap"] - ref_metrics["glyph_gap"])
        ink_delta = abs(actual_metrics["ink_ratio"] - ref_metrics["ink_ratio"])
        focused_box = precise_region_from_boxes([reference_box, actual_box], diff_mask, padding=3)

        if line_height_delta >= 2 or glyph_height_delta >= 2:
            add_issue(
                issues,
                "typography",
                "medium" if max(line_height_delta, glyph_height_delta) < 5 else "high",
                "Typography scale drift",
                f"Text line box changed by {line_height_delta}px and median glyph height changed by {glyph_height_delta:.1f}px.",
                f"line {reference_box[3]}px, glyph {ref_metrics['glyph_height']:.1f}px",
                f"line {actual_box[3]}px, glyph {actual_metrics['glyph_height']:.1f}px",
                focused_box,
                {
                    "line_height_delta": line_height_delta,
                    "glyph_height_delta": round(glyph_height_delta, 2),
                },
                min(0.95, score + 0.05),
            )

        if gap_delta >= 1.5:
            add_issue(
                issues,
                "spacing",
                "medium",
                "Glyph spacing anomaly",
                f"Median gap between glyph groups changed by {gap_delta:.1f}px.",
                f"{ref_metrics['glyph_gap']:.1f}px",
                f"{actual_metrics['glyph_gap']:.1f}px",
                focused_box,
                {"glyph_gap_delta": round(gap_delta, 2)},
                min(0.9, score + 0.03),
            )

        if ink_delta >= 0.03:
            add_issue(
                issues,
                "typography",
                "medium" if ink_delta < 0.08 else "high",
                "Font weight / rendering drift",
                f"Ink density changed by {ink_delta:.3f}, suggesting a weight, font-face, or antialiasing mismatch.",
                f"{ref_metrics['ink_ratio']:.3f}",
                f"{actual_metrics['ink_ratio']:.3f}",
                focused_box,
                {"ink_ratio_delta": round(ink_delta, 3)},
                min(0.88, score + 0.04),
            )

        if enable_ocr:
            ref_text = extract_text_via_ocr(reference_roi, ocr_lang)
            actual_text = extract_text_via_ocr(actual_roi, ocr_lang)
            if ref_text and actual_text and ref_text != actual_text:
                add_issue(
                    issues,
                    "content",
                    "high",
                    "Text content mismatch",
                    "OCR extracted different text strings from the aligned regions.",
                    ref_text,
                    actual_text,
                    focused_box,
                    {},
                    min(0.98, score + 0.1),
                )
        else:
            width_ratio = actual_box[2] / max(reference_box[2], 1)
            if width_ratio < 0.78 or width_ratio > 1.28:
                add_issue(
                    issues,
                    "content",
                    "medium",
                    "Possible truncation or wrap anomaly",
                    f"Text line width ratio is {width_ratio:.3f}, which suggests truncation, wrapping, or different content.",
                    f"line width {reference_box[2]}px",
                    f"line width {actual_box[2]}px",
                    focused_box,
                    {"width_ratio": round(width_ratio, 3)},
                    min(0.76, score + 0.02),
                )

        if index < len(sorted_matches) - 1:
            next_reference = sorted_matches[index + 1][0]
            next_actual = sorted_matches[index + 1][1]
            gap_reference = next_reference[1] - (reference_box[1] + reference_box[3])
            gap_actual = next_actual[1] - (actual_box[1] + actual_box[3])
            if abs(gap_actual - gap_reference) >= 3:
                line_gap_box = precise_region_from_boxes(
                    [reference_box, next_reference, actual_box, next_actual], diff_mask, padding=3
                )
                add_issue(
                    issues,
                    "spacing",
                    "medium",
                    "Line-gap mismatch",
                    f"Adjacent text lines differ by {abs(gap_actual - gap_reference)}px in vertical gap.",
                    f"{gap_reference}px",
                    f"{gap_actual}px",
                    line_gap_box,
                    {"line_gap_delta": abs(gap_actual - gap_reference)},
                    0.86,
                )
    return issues


def compare_unmatched_regions(
    unmatched_reference: list[tuple[int, int, int, int]],
    unmatched_actual: list[tuple[int, int, int, int]],
    label_reference: str,
    label_actual: str,
    diff_mask: np.ndarray,
) -> list[Issue]:
    issues: list[Issue] = []
    for box in unmatched_reference:
        if box[2] * box[3] < 360:
            continue
        focused_box = tighten_box_to_mask(box, diff_mask, padding=3)
        diff_coverage = float(np.count_nonzero(crop_box(diff_mask, focused_box))) / float(
            max(1, focused_box[2] * focused_box[3])
        )
        if diff_coverage < 0.08:
            continue
        add_issue(
            issues,
            "layout",
            "high",
            "Missing or heavily shifted element",
            f"Reference region {format_box(box)} did not find a matching implementation region after masked alignment.",
            f"{label_reference} region at {format_box(box)}",
            f"No stable match in {label_actual}",
            focused_box,
            {},
            0.92,
        )
    for box in unmatched_actual:
        if box[2] * box[3] < 360:
            continue
        focused_box = tighten_box_to_mask(box, diff_mask, padding=3)
        diff_coverage = float(np.count_nonzero(crop_box(diff_mask, focused_box))) / float(
            max(1, focused_box[2] * focused_box[3])
        )
        if diff_coverage < 0.08:
            continue
        add_issue(
            issues,
            "layout",
            "high",
            "Unexpected extra element",
            f"Implementation region {format_box(box)} has no corresponding reference region after masked alignment.",
            f"No stable match in {label_reference}",
            f"{label_actual} region at {format_box(box)}",
            focused_box,
            {},
            0.92,
        )
    return issues


def add_generic_visual_issues(
    issues: list[Issue], diff_regions: list[tuple[int, int, int, int]], already_covered: list[Issue]
) -> None:
    for region in diff_regions:
        if any(bbox_iou(region, issue.bbox) > 0.35 for issue in already_covered):
            continue
        area = region[2] * region[3]
        severity = "medium" if area < 8000 else "high"
        add_issue(
            issues,
            "visual",
            severity,
            "Unclassified visual difference",
            f"Residual diff region {format_box(region)} remains after masked alignment and did not map to a typed issue.",
            "match reference",
            "visible drift",
            region,
            {"area": area},
            0.68,
        )


def dedupe_issues(issues: list[Issue]) -> list[Issue]:
    deduped: list[Issue] = []
    for issue in sorted(
        issues,
        key=lambda item: (
            SEVERITY_RANK[item.severity],
            CATEGORY_ORDER.get(item.category, 99),
            item.confidence,
            item.bbox[2] * item.bbox[3],
        ),
        reverse=True,
    ):
        duplicate = False
        for existing in deduped:
            if issue.category == existing.category and bbox_iou(issue.bbox, existing.bbox) > 0.68:
                duplicate = True
                break
        if not duplicate:
            deduped.append(issue)
    deduped = sorted(
        deduped,
        key=lambda item: (
            -SEVERITY_RANK[item.severity],
            CATEGORY_ORDER.get(item.category, 99),
            item.bbox[1],
            item.bbox[0],
        ),
    )
    for index, issue in enumerate(deduped, start=1):
        issue.issue_id = f"ISSUE-{index:03d}"
    return deduped


def make_overlay(reference: np.ndarray, actual: np.ndarray, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(reference, alpha, actual, 1.0 - alpha, 0)


def image_to_base64(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode image for HTML embedding.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def build_html_report(payload: dict[str, Any], design_b64: str, actual_b64: str, overlay_b64: str, diff_b64: str) -> str:
    summary_items = "".join(
        f'<div class="stat"><strong>{html.escape(key)}</strong><span>{html.escape(str(value))}</span></div>'
        for key, value in payload["summary"].items()
    )
    payload_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(payload["label"])} UI acceptance report</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7fb;
      --panel: #ffffff;
      --text: #16213b;
      --muted: #667085;
      --accent: #155eef;
      --high: #d92d20;
      --medium: #f79009;
      --low: #12b76a;
      --border: #d0d5dd;
      --shadow: 0 14px 34px rgba(16, 24, 40, 0.08);
      --radius: 18px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: radial-gradient(circle at top left, rgba(21, 94, 239, 0.07), transparent 30%), var(--bg);
      color: var(--text);
    }}
    main {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 28px;
    }}
    .hero {{
      display: grid;
      grid-template-columns: 1.5fr 1fr;
      gap: 20px;
      margin-bottom: 20px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 20px;
    }}
    h1, h2, h3, p {{
      margin: 0;
    }}
    .eyebrow {{
      display: inline-flex;
      gap: 8px;
      align-items: center;
      color: var(--accent);
      font-size: 13px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      margin-bottom: 10px;
    }}
    .hero h1 {{
      font-size: clamp(28px, 4vw, 42px);
      line-height: 1.05;
      margin-bottom: 10px;
    }}
    .hero p {{
      color: var(--muted);
      line-height: 1.6;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }}
    .stat {{
      padding: 14px;
      border-radius: 14px;
      background: linear-gradient(180deg, rgba(21, 94, 239, 0.04), rgba(21, 94, 239, 0.01));
      border: 1px solid rgba(21, 94, 239, 0.12);
    }}
    .stat strong {{
      display: block;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .stat span {{
      font-size: 20px;
      font-weight: 700;
    }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(360px, 0.85fr);
      gap: 20px;
      align-items: start;
    }}
    .viewer-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 16px;
      justify-items: center;
    }}
    .canvas-card {{
      width: min(100%, 750px);
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      background: #fff;
    }}
    .canvas-card header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      font-size: 14px;
      font-weight: 700;
    }}
    .canvas-wrap {{
      position: relative;
      width: 100%;
      max-width: 750px;
      margin: 0 auto;
      background:
        linear-gradient(45deg, #f8fafc 25%, transparent 25%, transparent 75%, #f8fafc 75%, #f8fafc),
        linear-gradient(45deg, #f8fafc 25%, transparent 25%, transparent 75%, #f8fafc 75%, #f8fafc);
      background-position: 0 0, 12px 12px;
      background-size: 24px 24px;
    }}
    .canvas-wrap img {{
      display: block;
      width: 100%;
      max-width: 750px;
      height: auto;
      object-fit: contain;
      object-position: top center;
    }}
    .highlight {{
      position: absolute;
      border: 3px solid var(--high);
      background: rgba(217, 45, 32, 0.12);
      box-shadow: 0 0 0 200vmax rgba(15, 23, 42, 0.12);
      opacity: 0;
      transition: opacity 0.2s ease;
      pointer-events: none;
    }}
    .highlight.active {{
      opacity: 1;
    }}
    .issues {{
      display: flex;
      flex-direction: column;
      gap: 12px;
      max-height: 920px;
      overflow: auto;
      padding-right: 4px;
    }}
    .issue-btn {{
      width: 100%;
      text-align: left;
      padding: 16px;
      border-radius: 16px;
      border: 1px solid var(--border);
      background: #fff;
      cursor: pointer;
      transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    }}
    .issue-btn:hover,
    .issue-btn.active {{
      transform: translateY(-1px);
      border-color: rgba(21, 94, 239, 0.5);
      box-shadow: 0 10px 24px rgba(21, 94, 239, 0.12);
    }}
    .issue-header {{
      display: flex;
      align-items: flex-start;
      gap: 12px;
      margin-bottom: 10px;
    }}
    .issue-seq {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 40px;
      height: 40px;
      border-radius: 999px;
      background: linear-gradient(180deg, rgba(21, 94, 239, 0.12), rgba(21, 94, 239, 0.04));
      border: 1px solid rgba(21, 94, 239, 0.2);
      color: var(--accent);
      font-size: 14px;
      font-weight: 800;
      letter-spacing: 0.04em;
      flex: none;
    }}
    .issue-main {{
      flex: 1;
      min-width: 0;
    }}
    .issue-meta {{
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 6px;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .issue-code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: var(--muted);
      font-weight: 700;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      padding: 4px 10px;
      font-weight: 700;
    }}
    .pill.high {{ background: rgba(217, 45, 32, 0.12); color: var(--high); }}
    .pill.medium {{ background: rgba(247, 144, 9, 0.14); color: var(--medium); }}
    .pill.low {{ background: rgba(18, 183, 106, 0.12); color: var(--low); }}
    .issue-title {{
      font-size: 17px;
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .issue-summary {{
      color: var(--muted);
      line-height: 1.55;
      margin-bottom: 10px;
    }}
    .issue-region {{
      display: inline-flex;
      align-items: center;
      margin-bottom: 10px;
      padding: 6px 10px;
      border-radius: 999px;
      background: #f8fafc;
      border: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    .issue-details {{
      display: grid;
      gap: 8px;
      font-size: 13px;
    }}
    .issue-details strong {{
      display: block;
      margin-bottom: 2px;
      color: var(--text);
    }}
    .detail-panel {{
      margin-top: 16px;
      padding: 16px;
      border-radius: 16px;
      background: #f8fafc;
      border: 1px solid var(--border);
      min-height: 140px;
    }}
    .detail-panel p {{
      color: var(--muted);
      line-height: 1.6;
      margin-top: 10px;
    }}
    .detail-panel .metrics {{
      display: grid;
      gap: 6px;
      margin-top: 10px;
      padding: 12px;
      border-radius: 14px;
      background: #ffffff;
      border: 1px solid var(--border);
    }}
    .detail-panel .metric-row {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-size: 13px;
    }}
    .detail-panel .metric-row strong {{
      margin-bottom: 0;
    }}
    @media (max-width: 1120px) {{
      .hero,
      .grid,
      .viewer-grid {{
        grid-template-columns: 1fr;
      }}
      .issues {{
        max-height: none;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <div class="panel">
        <div class="eyebrow">UI Acceptance Report</div>
        <h1>{html.escape(payload["label"])}</h1>
        <p>{html.escape(payload["headline"])}</p>
      </div>
      <div class="panel">
        <div class="stats">{summary_items}</div>
      </div>
    </section>

    <section class="grid">
      <div class="panel">
        <div class="viewer-grid">
          <div class="canvas-card">
            <header><span>Reference design</span><span>{payload["meta"]["image_size"]}</span></header>
            <div class="canvas-wrap" id="design-canvas">
              <img src="data:image/png;base64,{design_b64}" alt="reference design">
              <div class="highlight" id="design-highlight"></div>
            </div>
          </div>
          <div class="canvas-card">
            <header><span>Aligned implementation</span><span>{html.escape(payload["meta"]["alignment_method"])}</span></header>
            <div class="canvas-wrap" id="actual-canvas">
              <img src="data:image/png;base64,{actual_b64}" alt="aligned implementation">
              <div class="highlight" id="actual-highlight"></div>
            </div>
          </div>
          <div class="canvas-card">
            <header><span>Transparent overlay</span><span>design 60% / actual 40%</span></header>
            <div class="canvas-wrap" id="overlay-canvas">
              <img src="data:image/png;base64,{overlay_b64}" alt="overlay">
              <div class="highlight" id="overlay-highlight"></div>
            </div>
          </div>
          <div class="canvas-card">
            <header><span>Raw diff mask</span><span>pixel + structure</span></header>
            <div class="canvas-wrap" id="diff-canvas">
              <img src="data:image/png;base64,{diff_b64}" alt="diff mask">
              <div class="highlight" id="diff-highlight"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="panel">
        <h2 style="margin-bottom: 14px;">Issue List</h2>
        <div class="issues" id="issues"></div>
        <div class="detail-panel" id="detail-panel">
          <strong>Select an issue</strong>
          <p>Issues are displayed in a fixed order: severity descending, category order, then top-to-bottom and left-to-right. Click any issue card to highlight the affected region across the compared images and inspect the detailed mismatch data.</p>
        </div>
      </div>
    </section>
  </main>

  <script type="application/json" id="report-data">{html.escape(payload_json)}</script>
  <script>
    const payload = JSON.parse(document.getElementById("report-data").textContent);
    const issuesRoot = document.getElementById("issues");
    const detailPanel = document.getElementById("detail-panel");
    const highlights = [
      document.getElementById("design-highlight"),
      document.getElementById("actual-highlight"),
      document.getElementById("overlay-highlight"),
      document.getElementById("diff-highlight"),
    ];
    const canvasIds = ["design-canvas", "actual-canvas", "overlay-canvas", "diff-canvas"];

    function applyHighlight(box) {{
      canvasIds.forEach((id, index) => {{
        const root = document.getElementById(id);
        const img = root.querySelector("img");
        const highlight = highlights[index];
        const width = img.clientWidth;
        const height = img.clientHeight;
        highlight.style.left = `${{(box[0] / payload.meta.width) * width}}px`;
        highlight.style.top = `${{(box[1] / payload.meta.height) * height}}px`;
        highlight.style.width = `${{(box[2] / payload.meta.width) * width}}px`;
        highlight.style.height = `${{(box[3] / payload.meta.height) * height}}px`;
        highlight.classList.add("active");
      }});
    }}

    function renderDetails(issue) {{
      const metrics = Object.entries(issue.metrics || {{}}).sort(([left], [right]) => left.localeCompare(right));
      const metricsHtml = metrics.length
        ? `<div class="metrics">${{metrics.map(([key, value]) => `
            <div class="metric-row">
              <strong>${{key}}</strong>
              <span>${{value}}</span>
            </div>
          `).join("")}}</div>`
        : "<p><strong>Metrics</strong><br>n/a</p>";
      detailPanel.innerHTML = `
        <strong>${{issue.title}}</strong>
        <p>${{issue.summary}}</p>
        <p><strong>Expected</strong><br>${{issue.expected || "n/a"}}</p>
        <p><strong>Actual</strong><br>${{issue.actual || "n/a"}}</p>
        <p><strong>Region</strong><br>x=${{issue.bbox[0]}}, y=${{issue.bbox[1]}}, w=${{issue.bbox[2]}}, h=${{issue.bbox[3]}}</p>
        ${{metricsHtml}}
        <p><strong>Confidence</strong><br>${{issue.confidence}}</p>
      `;
    }}

    function focusIssue(issueId) {{
      const issue = payload.issues.find((item) => item.issue_id === issueId);
      if (!issue) return;
      document.querySelectorAll(".issue-btn").forEach((node) => node.classList.toggle("active", node.dataset.issueId === issueId));
      applyHighlight(issue.bbox);
      renderDetails(issue);
    }}

    payload.issues.forEach((issue, index) => {{
      const btn = document.createElement("button");
      btn.className = "issue-btn";
      btn.dataset.issueId = issue.issue_id;
      const issueNumber = String(index + 1).padStart(2, "0");
      btn.innerHTML = `
        <div class="issue-header">
          <span class="issue-seq">#${{issueNumber}}</span>
          <div class="issue-main">
            <div class="issue-meta">
              <span class="pill ${{issue.severity}}">${{issue.severity}}</span>
              <span>${{issue.category}}</span>
              <span class="issue-code">${{issue.issue_id}}</span>
            </div>
            <div class="issue-title">${{issue.title}}</div>
          </div>
        </div>
        <div class="issue-summary">${{issue.summary}}</div>
        <div class="issue-region">x=${{issue.bbox[0]}} y=${{issue.bbox[1]}} w=${{issue.bbox[2]}} h=${{issue.bbox[3]}}</div>
        <div class="issue-details">
          <div><strong>Expected</strong>${{issue.expected || "n/a"}}</div>
          <div><strong>Actual</strong>${{issue.actual || "n/a"}}</div>
        </div>
      `;
      btn.addEventListener("click", () => focusIssue(issue.issue_id));
      issuesRoot.appendChild(btn);
      if (index === 0) {{
        focusIssue(issue.issue_id);
      }}
    }});
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    design_path = Path(args.design).expanduser().resolve()
    actual_path = Path(args.actual).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    design_image, design_alpha = read_image(design_path)
    actual_image, actual_alpha = read_image(actual_path)
    design_image = crop_content(design_image, design_alpha)
    actual_image = crop_content(actual_image, actual_alpha)

    design_image, design_scale = resize_to_limit(design_image, args.max_side)
    actual_image, actual_scale = resize_to_limit(actual_image, args.max_side)

    actual_probe = cv2.resize(actual_image, (design_image.shape[1], design_image.shape[0]), interpolation=cv2.INTER_LINEAR)
    valid_mask, system_ui_meta = build_pair_valid_mask(design_image, actual_probe, args.ignore_system_ui)

    aligned_actual, alignment_meta = align_to_reference(design_image, actual_image, valid_mask, args.skip_align)
    enable_ocr = ocr_available(args.ocr)

    diff_mask, ssim_score = analyze_difference_maps(design_image, aligned_actual, args.color_tolerance, valid_mask)
    overlay_image = make_overlay(design_image, aligned_actual)

    component_reference = detect_component_boxes(design_image, args.min_region_area, valid_mask)
    component_actual = detect_component_boxes(aligned_actual, args.min_region_area, valid_mask)
    text_reference = detect_text_boxes(design_image, valid_mask)
    text_actual = detect_text_boxes(aligned_actual, valid_mask)

    component_matches, unmatched_reference_components, unmatched_actual_components = match_regions(
        component_reference, component_actual
    )
    text_matches, unmatched_reference_text, unmatched_actual_text = match_regions(text_reference, text_actual)

    issues: list[Issue] = []
    issues.extend(
        compare_components(
            design_image,
            aligned_actual,
            component_matches,
            text_reference,
            text_actual,
            args.color_tolerance,
            diff_mask,
        )
    )
    issues.extend(compare_text_boxes(design_image, aligned_actual, text_matches, enable_ocr, args.ocr_lang, diff_mask))
    issues.extend(
        compare_unmatched_regions(
            unmatched_reference_components + unmatched_reference_text,
            unmatched_actual_components + unmatched_actual_text,
            "reference design",
            "implementation",
            diff_mask,
        )
    )

    diff_regions = extract_diff_regions(diff_mask, args.min_region_area)
    add_generic_visual_issues(issues, diff_regions, issues)
    issues = dedupe_issues(issues)

    severity_counts = Counter(issue.severity for issue in issues)
    category_counts = Counter(issue.category for issue in issues)
    summary = {
        "Total issues": len(issues),
        "High severity": severity_counts.get("high", 0),
        "Medium severity": severity_counts.get("medium", 0),
        "Low severity": severity_counts.get("low", 0),
        "SSIM": f"{ssim_score:.4f}",
        "OCR": "enabled" if enable_ocr else "heuristic only",
    }
    if system_ui_meta["enabled"]:
        summary["Ignored system UI"] = f"top {system_ui_meta['top']}px / bottom {system_ui_meta['bottom']}px"
    headline = (
        "Masked similarity alignment completed, then the tool scanned for layout, color, typography, spacing, and content drift."
    )
    if not issues:
        headline = "No material visual drift was detected by the current heuristics."

    payload = {
        "label": args.label,
        "headline": headline,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "meta": {
            "design_path": str(design_path),
            "actual_path": str(actual_path),
            "width": design_image.shape[1],
            "height": design_image.shape[0],
            "image_size": f"{design_image.shape[1]}x{design_image.shape[0]}",
            "alignment_method": alignment_meta["method"],
            "overlay_mode": "transparent-alpha",
            "overlay_alpha": OVERLAY_ALPHA,
            "system_ui_ignored": system_ui_meta,
            "scaled_design": design_scale,
            "scaled_actual": actual_scale,
            "category_counts": dict(category_counts),
        },
        "issues": [asdict(issue) for issue in issues],
    }

    save_image(output_dir / "aligned-actual.png", aligned_actual)
    save_image(output_dir / "diff-mask.png", diff_mask)
    save_image(output_dir / "overlay.png", overlay_image)
    (output_dir / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report_html = build_html_report(
        payload,
        image_to_base64(design_image),
        image_to_base64(aligned_actual),
        image_to_base64(overlay_image),
        image_to_base64(cv2.cvtColor(diff_mask, cv2.COLOR_GRAY2BGR)),
    )
    (output_dir / "report.html").write_text(report_html, encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(output_dir / "report.html"), "issues": len(issues)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
