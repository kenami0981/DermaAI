"""
Detection-merging logic: validation, confidence normalization, voting.

"""
import json
import math

from loguru import logger

import prod_config

# Geometry helpers 
def _conf_value(det: dict) -> float:
    """Extract numeric confidence score for sorting."""
    raw = det.get("confidence", det.get("conf", det.get("score", 0.0)))
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return val if math.isfinite(val) else 0.0


def _sort_by_conf_desc(detections: list[dict]) -> list[dict]:
    """Sort detections from highest to lowest confidence."""
    return sorted(detections, key=_conf_value, reverse=True)


def cxcywh_to_xyxy(bbox) -> list[float]:
    """Convert [cx, cy, w, h] to [x1, y1, x2, y2]."""
    cx, cy, w, h = [float(v) for v in bbox]
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


# Validation
def validate_detections(raw_detections, model_label: str) -> list[dict]:
    """
    Validate raw model output: each detection must be a dict with a class name,
    numeric confidence in [0, 1] and a valid bbox ([cx, cy, w, h], x1..y2 or dict).
    Invalid records are dropped and counted in logs.
    """
    if raw_detections is None or not isinstance(raw_detections, (list, tuple)):
        logger.warning(f"[VALIDATION] {model_label}: expected a list, got "
                       f"{type(raw_detections).__name__}; treating as empty.")
        return []

    validated = []
    rejected = 0
    for idx, det in enumerate(raw_detections):
        if not isinstance(det, dict):
            rejected += 1
            logger.debug(f"[VALIDATION] {model_label} det#{idx}: not a dict, rejected.")
            continue

        class_name = str(det.get("class") or det.get("className") or det.get("label") or "").strip()
        confidence = det.get("confidence", det.get("conf", det.get("score")))

        bbox = det.get("bbox")
        if isinstance(bbox, str):
            try:
                bbox = json.loads(bbox)
            except (ValueError, TypeError):
                bbox = None

        if bbox is None and all(det.get(k) is not None for k in ("x1", "y1", "x2", "y2")):
            try:
                x1, y1, x2, y2 = (float(det[k]) for k in ("x1", "y1", "x2", "y2"))
            except (TypeError, ValueError):
                bbox = None
            else:
                bbox = [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]

        if isinstance(bbox, dict):
            if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
                x1, y1, x2, y2 = (float(bbox[k]) for k in ("x1", "y1", "x2", "y2"))
                bbox = [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]
            elif all(k in bbox for k in ("cx", "cy", "w", "h")):
                bbox = [float(bbox["cx"]), float(bbox["cy"]), float(bbox["w"]), float(bbox["h"])]
            else:
                bbox = None
        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            bbox = [float(v) for v in bbox]
        else:
            bbox = None

        valid = (
            bool(class_name)
            and isinstance(confidence, (int, float))
            and 0.0 <= float(confidence) <= 1.0
            and bbox is not None
            and all(math.isfinite(v) for v in bbox)
            and bbox[2] > 0.0
            and bbox[3] > 0.0
        )
        if not valid:
            rejected += 1
            logger.debug(f"[VALIDATION] {model_label} det#{idx}: invalid fields, rejected.")
            continue

        validated.append({"class": class_name, "confidence": float(confidence), "bbox": bbox})

    if rejected:
        logger.warning(f"[VALIDATION] {model_label}: rejected {rejected}/{len(raw_detections)} detections.")
    logger.debug(f"[VALIDATION] {model_label}: {len(validated)} valid detections.")
    return _sort_by_conf_desc(validated)


# Confidence normalization (Z-score + sigmoid)

def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def normalize_confidences_zscore(dets: list[dict], model_label: str, raw_min_conf: float) -> list[dict]:
    """Filter by raw threshold and rescale confidences via Z-score + sigmoid
    so both models are comparable, without dropping normalized records."""
    candidates = [d for d in dets if float(d["confidence"]) >= raw_min_conf]
    if not candidates:
        logger.debug(f"[VOTE] {model_label}: no candidates above raw_min_conf={raw_min_conf}.")
        return []

    vals = [float(d["confidence"]) for d in candidates]
    mean_c = sum(vals) / len(vals)
    std_c = math.sqrt(sum((v - mean_c) ** 2 for v in vals) / len(vals))

    normalized = []
    for d in candidates:
        z_conf = 0.5 if std_c <= 1e-9 else _sigmoid((float(d["confidence"]) - mean_c) / std_c)
        normalized.append({**d, "confidence": round(z_conf, 4)})
    logger.debug(f"[VOTE] {model_label}: normalized n={len(normalized)} mean={mean_c:.4f} std={std_c:.4f}")
    return _sort_by_conf_desc(normalized)


# YOLO + Faster R-CNN voting

def vote_model_detections(
    yolo_detections: list[dict],
    faster_rcnn_detections: list[dict],
    iou_threshold: float = prod_config.VOTING_IOU_THRESHOLD,
) -> list[dict]:
    """
    Merge YOLO and Faster R-CNN detections into the final result:
    - normalize both confidence scales (Z-score + sigmoid),
    - match detections by maximum IoU (>= iou_threshold),
    - confirmed detections get the winner box and class + a dynamic confidence
        boost -> min(z_conf_a, z_conf_b) * IoU,
    - unmatched detections pass through with their normalized confidence,
    - final filtering by prod_config.VOTE_FINAL_MIN_CONF

    Fallback to single-model when one is empty/invalid.
    """
    if not prod_config.VOTING_ENABLED:
        logger.debug("[VOTE] Disabled (VOTING_ENABLED=false); YOLO passthrough.")
        return _sort_by_conf_desc(validate_detections(yolo_detections, "YOLO(passthrough)"))

    yolo_valid = validate_detections(yolo_detections, "YOLO")
    frcnn_valid = validate_detections(faster_rcnn_detections, "Faster R-CNN")

    if not frcnn_valid:
        logger.warning("[FALLBACK] Faster R-CNN returned no valid detections; YOLO-only passthrough.")
        return _sort_by_conf_desc(yolo_valid)
    if not yolo_valid:
        logger.warning("[FALLBACK] YOLO returned no valid detections; Faster R-CNN-only passthrough.")
        return _sort_by_conf_desc(frcnn_valid)

    yolo_norm = normalize_confidences_zscore(yolo_valid, "YOLO", prod_config.VOTE_YOLO_RAW_MIN_CONF)
    frcnn_norm = normalize_confidences_zscore(frcnn_valid, "Faster R-CNN", prod_config.VOTE_FRCNN_RAW_MIN_CONF)

    if not yolo_norm or not frcnn_norm:
        passthrough = yolo_norm or frcnn_norm
        logger.warning("[FALLBACK] One model had no candidates above raw threshold; passthrough used.")
        filtered = [d for d in passthrough if _conf_value(d) >= prod_config.VOTE_FINAL_MIN_CONF]
        return _sort_by_conf_desc(filtered)

    matched_frcnn = set()
    merged: list[dict] = []
    n_both = n_yolo = 0

    for y in yolo_norm:
        box_y = cxcywh_to_xyxy(y["bbox"])
        best_j, best_iou = -1, 0.0
        for j, f in enumerate(frcnn_norm):
            iou = compute_iou(box_y, cxcywh_to_xyxy(f["bbox"]))
            if iou > best_iou:
                best_iou, best_j = iou, j

        if best_j >= 0 and best_iou >= iou_threshold:
            matched_frcnn.add(best_j)
            f = frcnn_norm[best_j]
            base = f if _conf_value(f) > _conf_value(y) else y
            boost = prod_config.VOTE_MAX_CONF_BOOST * min(_conf_value(y), _conf_value(f)) * best_iou
            final_conf = round(min(1.0, _conf_value(base) + boost), 4)
            merged.append({"class": base["class"], "confidence": final_conf,
                           "bbox": base["bbox"], "source": "both"})
            n_both += 1
            logger.debug(f"[VOTE] both iou={best_iou:.3f} yolo_z={y['confidence']:.3f} "
                         f"frcnn_z={f['confidence']:.3f} boost={boost:.3f} final={final_conf:.3f}")
        else:
            merged.append({**y, "source": "yolo"})
            n_yolo += 1

    n_frcnn = 0
    for j, f in enumerate(frcnn_norm):
        if j not in matched_frcnn:
            merged.append({**f, "source": "frcnn"})
            n_frcnn += 1

    final = [d for d in merged if _conf_value(d) >= prod_config.VOTE_FINAL_MIN_CONF]
    final.sort(key=_conf_value, reverse=True)
    logger.info(f"[VOTE] Merged detections: both={n_both}, yolo_only={n_yolo}, frcnn_only={n_frcnn}; "
                f"final after conf>={prod_config.VOTE_FINAL_MIN_CONF}: {len(final)}.")
    return final


# YOLO v3.2 + v4.1 merge (detector + classifier)
def merge_v3_v4_detections(
    v3_detections: list[dict],
    v4_detections: list[dict],
    v3_min_conf: float = prod_config.V3_MIN_CONF,
    match_iou_thresh: float = prod_config.V4_MATCH_IOU,
    v4_boost_min_conf: float = prod_config.V4_BOOST_MIN_CONF,
    v4_other_min_conf: float = prod_config.V4_OTHER_MIN_CONF,
    conf_boost: float = prod_config.V4_CONF_BOOST,
    other_demote: float = prod_config.V4_OTHER_DEMOTE,
    final_min_conf: float = prod_config.FINAL_MIN_CONF,
) -> list[dict]:
    """Merge v3.2 base detections with v4.1 classifications (boost/demote by matched class)."""
    filtered_v3 = [dict(d) for d in (v3_detections or [])
                   if _conf_value(d) > v3_min_conf]
    v4_list = [dict(d) for d in (v4_detections or [])]
    v4_xyxy = [cxcywh_to_xyxy(d["bbox"]) for d in v4_list]

    merged: list[dict] = []
    for det3 in filtered_v3:
        box3 = cxcywh_to_xyxy(det3["bbox"])
        best_j, best_iou = -1, 0.0
        for j, box4 in enumerate(v4_xyxy):
            iou = compute_iou(box3, box4)
            if iou > best_iou:
                best_iou, best_j = iou, j

        conf = _conf_value(det3)
        item = {**det3, "class": "acne", "confidence": conf}

        if best_j >= 0 and best_iou > match_iou_thresh:
            det4 = v4_list[best_j]
            v4_cls = str(det4.get("class", "")).strip()
            v4_conf = _conf_value(det4)
            if v4_cls == "other_lesion":
                if v4_conf >= v4_other_min_conf:
                    conf *= other_demote
            elif v4_conf >= v4_boost_min_conf and v4_cls:
                conf = min(1.0, conf * conf_boost)
                item["class"] = v4_cls

        item["confidence"] = conf
        if conf >= final_min_conf:
            merged.append(item)

    return _sort_by_conf_desc(merged)