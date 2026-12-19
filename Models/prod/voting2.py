"""TESTOWO
Alternative model combination: union of YOLO and Faster R-CNN detections.

This mode intentionally does NOT match, merge or deduplicate detections.
Every valid detection from both models is kept and passed to the result.
Use it only for experiments/comparisons with the regular voting pipeline.
"""
from loguru import logger

from voting import _sort_by_conf_desc, validate_detections


def combine_model_detections(
    yolo_detections: list[dict],
    faster_rcnn_detections: list[dict],
) -> list[dict]:
    """Return the concatenation of both models' valid detections."""
    yolo_valid = validate_detections(yolo_detections, "YOLO(union)")
    frcnn_valid = validate_detections(faster_rcnn_detections, "Faster R-CNN(union)")

    combined = [{**det, "source": "yolo"} for det in yolo_valid]
    combined.extend({**det, "source": "frcnn"} for det in frcnn_valid)

    logger.info(
        f"[VOTING2] Union: yolo={len(yolo_valid)}, frcnn={len(frcnn_valid)}, "
        f"total={len(combined)}; no matching/deduplication/final filtering."
    )
    return _sort_by_conf_desc(combined)
