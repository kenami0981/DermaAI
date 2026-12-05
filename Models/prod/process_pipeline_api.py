"""
Main integration pipeline: DermaAPI + detection models
"""

import argparse
import sys
import time
import uuid
import json
from pathlib import Path
from PIL import Image as PILImage
import requests 
from loguru import logger



try:
    import prod_config
    import voting
    import api_client
    from prod_config import logger

    prod_config.log_configured_paths()

    for path_candidate in (str(prod_config.MODEL_SRC_DIR.resolve()), str(prod_config.SCRIPT_DIR)):
        if path_candidate not in sys.path:
            sys.path.insert(0, path_candidate)

    from utils import save_drawn_detections, calculate_score
    from predict import load_model as load_yolo_model, run_inference as run_yolo_inference  # noqa: E402
except Exception as exc:
    logger.exception(f"FATAL: failed to import detection modules: {exc}")
    raise

# ==============================================================================
# FASTER R-CNN INFERENCE & VOTING PLACEHOLDERS
# ==============================================================================
def load_faster_rcnn_model(weights_path: str | Path | None = None):
    """
    Placeholder. Currently reads Faster R-CNN detections JSON.
    """
    target = Path(weights_path) if weights_path else (
        Path(prod_config.FASTER_RCNN_WEIGHTS_PATH) if prod_config.FASTER_RCNN_WEIGHTS_PATH else None
    )

    if prod_config.FASTER_RCNN_JSON_PATH and prod_config.FASTER_RCNN_JSON_PATH.is_file():
        try:
            data = json.loads(prod_config.FASTER_RCNN_JSON_PATH.read_text(encoding="utf-8"))
            logger.info(f"[FRCNN-TEST] Loaded Faster R-CNN detections from {prod_config.FASTER_RCNN_JSON_PATH.name}")
            return {"type": "json", "data": data}
        except (ValueError, OSError) as exc:
            logger.warning(f"[FALLBACK] Could not read Faster R-CNN JSON ({exc}).")
            return None

    if target:
        logger.info(f"[PLACEHOLDER] Faster R-CNN weights path set: {target}")
    return None


def _parse_frcnn_detections(data: dict) -> list[dict]:
    """
    Placeholder. Convert JSON detections to the pipeline detection format.
    Maps classId and className, rejects non-lesions classes, validates and applies the score threshold 
    """
    class_id_to_name = {
        i: name for i, name in enumerate(data.get("model", {}).get("classes") or [])
    }
    id_map = {cid: prod_config.FASTER_RCNN_CLASS_MAP.get(cid) for cid in class_id_to_name}

    raw = []
    rejected_non_acne = 0
    for det in data.get("detections") or []:
        cid = int(det.get("classId", -1))
        canonical = map_class_id(id_map, cid) if cid in id_map else prod_config.FASTER_RCNN_CLASS_MAP.get(cid)
        if canonical is None:
            raw_name = str(det.get("className", "")).strip()
            canonical = raw_name if raw_name in prod_config.CANONICAL_CLASS_TO_ID else None
        if canonical is None:
            rejected_non_acne += 1
            continue

        raw.append({
            "class": canonical,
            "confidence": float(det.get("score", 0.0)),
            "x1": det.get("x1"), "y1": det.get("y1"),
            "x2": det.get("x2"), "y2": det.get("y2"),
        })

    if rejected_non_acne:
        logger.info(f"[FRCNN-TEST] Rejected {rejected_non_acne} non-acne detections (class map).")

    validated = voting.validate_detections(raw, "FRCNN(json)")
    return [d for d in validated if d["confidence"] >= prod_config.FASTER_RCNN_MIN_SCORE]


def run_faster_rcnn_inference(image_path: Path, faster_rcnn_model, source_name: str | None = None) -> list[dict]:
    """
    Placeholder. Returns detections from a JSON.
    """
    if faster_rcnn_model is None:
        return []

    if faster_rcnn_model.get("type") == "json":
        data = faster_rcnn_model["data"]

        effective_name = source_name or image_path.name

        detections = _parse_frcnn_detections(data)
        logger.info(f"[FRCNN-TEST] Serving {len(detections)} detections from JSON for '{effective_name}'")
        return detections

    logger.info(f"[PLACEHOLDER] Faster R-CNN inference skipped for {image_path}")
    return []

def map_class_id(canonical_label_map: dict[int, str | None], raw_class_id: int) -> str | None:
    """
    Map a raw faster R-CNN classId to the canonical class name shared with YOLO.

    Returns:
        canonical class name (e.g. "acne", "pustule"), or
        None when the class is non-acne (nevus, scars, melasma, other)

    """
    canonical = canonical_label_map.get(int(raw_class_id))
    if canonical is None:
        logger.debug(f"[FRCNN] classId={raw_class_id} has no canonical mapping; rejecting.")
    return canonical

def _safe_load_yolo_model(label: str, weights_path: Path | None = None):
    """Safely load a YOLO model; log a warning and return None on failure."""
    try:
        if weights_path is not None:
            if not weights_path.is_file():
                logger.warning(f"[FALLBACK] {label} weights file not found at {weights_path}; skipping {label}.")
                return None
            return load_yolo_model(str(weights_path))
        return load_yolo_model()
    except TypeError:
        try:
            return load_yolo_model()
        except Exception as exc:
            logger.warning(f"[FALLBACK] Failed to load {label} model ({exc}); skipping {label}.")
            return None
    except Exception as exc:
        logger.warning(f"[FALLBACK] Failed to load {label} model ({exc}); skipping {label}.")
        return None


def _model_label(weights_path: Path) -> str:
    stem = weights_path.stem.lower().removeprefix("best").strip("_")
    return f"yolo_{stem}"


def _safe_run_yolo(label, model, image_path, session_dir, preprocess, tta, sahi,
                   save_outputs=prod_config.SAVE_LOCAL_ARTIFACTS, model_label=None) -> dict | None:
    if model is None:
        logger.debug(f"[FALLBACK] {label} model is unavailable; skipping inference.")
        return None
    try:
        if save_outputs:
            session_dir.mkdir(parents=True, exist_ok=True)
        result = run_yolo_inference(
            image_path=image_path, model=model, session_dir=session_dir,
            preprocess=preprocess, tta=tta, sahi=sahi, save_outputs=save_outputs,
        )
        if not result:
            logger.warning(f"[FALLBACK] {label} returned an empty result for {image_path}.")
            return None
        if model_label:
            current = str(result.get("model") or "").strip()
            if not current or current == "unknown_model":
                result["model"] = model_label
        return result
    except Exception as exc:
        logger.warning(f"[FALLBACK] {label} inference failed for {image_path} ({exc}); skipping {label}.")
        return None


def _save_output_image(
    yolo_output_raw,
    input_image_path,
    detections=None,
    bbox_format="xywh",
    legend: bool = False,
    legend_tmp_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Save final image to OUTPUTS_DIR"""
    prod_config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = (prod_config.OUTPUTS_DIR / input_image_path.name).resolve()
    if detections is not None:
        drawn = save_drawn_detections(
            image_path=input_image_path,
            output_path=dest_path,
            detections=detections,
            bbox_format=bbox_format,
            legend=legend,
            legend_tmp_dir=legend_tmp_dir,
        )
        if isinstance(drawn, tuple):
            saved_img, legend_path = drawn
            return Path(saved_img).resolve(), Path(legend_path).resolve() if legend_path else None
        return Path(drawn).resolve(), None

    import shutil
    source_path = prod_config._clean_path(yolo_output_raw, prod_config.YOLO_RUNS_DIR).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"YOLO output image not found: {source_path}")
    shutil.copy2(source_path, dest_path)
    return dest_path, None


def run_pipeline(analysis_id: str | None = None) -> None:
    """Fetch pending analyses, run model inference, and submit results to DermaAPI."""
    logger.info("Starting the DermaAPI + detection integration pipeline...")
    headers = api_client.build_headers()

    try:
        pending_records = api_client.fetch_pending_analyses(headers, analysis_id)
    except Exception as exc:
        logger.exception(f"Could not fetch pending analyses: {exc}")
        return

    if not pending_records:
        logger.warning("No pending analyses found.")
        return

    # Load models
    v3_model = v4_model = default_yolo_model = None
    if prod_config.MERGE_MODELS_ENABLED:
        v3_model = _safe_load_yolo_model("YOLO v3.2", prod_config.V3_DETECTOR_WEIGHTS)
        v4_model = _safe_load_yolo_model("YOLO v4.1", prod_config.V4_CLASSIFIER_WEIGHTS)
        if v3_model is None and v4_model is None:
            logger.warning("[FALLBACK] Both v3.2 and v4.1 failed to load; trying default YOLO model.")
            default_yolo_model = _safe_load_yolo_model("default YOLO", None)
    else:
        default_yolo_model = _safe_load_yolo_model("default YOLO", None)
        if default_yolo_model is None:
            v3_model = _safe_load_yolo_model("YOLO v3.2", prod_config.V3_DETECTOR_WEIGHTS)
            v4_model = _safe_load_yolo_model("YOLO v4.1", prod_config.V4_CLASSIFIER_WEIGHTS)

    frcnn_model = load_faster_rcnn_model()

    if v3_model is None and v4_model is None and default_yolo_model is None and frcnn_model is None:
        logger.error("No detection models are available; aborting pipeline run.")
        return

    use_tta, use_sahi, use_preprocess = True, False, True

    for record in pending_records:
        raw_id = record.get("id") or record.get("Id")
        current_analysis_id = str(raw_id) if raw_id else ""
        if not current_analysis_id:
            logger.warning("Skipping a record with no analysis ID.")
            continue

        logger.info(f"--- Processing analysis ID: {current_analysis_id}")
        api_client.set_analysis_status(current_analysis_id, 1, headers)
        details = api_client.fetch_and_display_analysis(current_analysis_id, headers, record)

        old_result = (details.get("result") or details.get("Result")
                      if isinstance(details, dict) else None)
        if old_result:
            if not prod_config.FORCE_REPROCESS:
                logger.warning(f"Analysis {current_analysis_id} already has a result - skipping.")
                api_client.set_analysis_status(current_analysis_id, 3, headers)
                continue
            old_result_id = old_result.get("id") or old_result.get("Id")
            if not api_client.delete_result(old_result_id, headers):
                continue

        image_url = (details.get("imageUrl") or details.get("ImageUrl")
                     or record.get("imageUrl") or record.get("ImageUrl") or "")
        image_path = api_client.resolve_image_path(image_url, current_analysis_id, headers)
        if not image_path or not image_path.is_file():
            logger.error(f"Image is unavailable for analysis {current_analysis_id}: {image_url}")
            continue

        logger.info(f"Resolved input image: {image_path.resolve()}")

        # Inference
        try:
            v3_result = v4_result = yolo_result = None

            if prod_config.MERGE_MODELS_ENABLED and (v3_model is not None or v4_model is not None):
                t3 = time.perf_counter()
                v3_result = _safe_run_yolo("YOLO v3.2", v3_model, image_path,
                                           prod_config.SESSION_DIR / "v3_2", use_preprocess, use_tta, use_sahi,
                                           model_label=_model_label(prod_config.V3_DETECTOR_WEIGHTS))
                v3_wall = time.perf_counter() - t3

                t4 = time.perf_counter()
                v4_result = _safe_run_yolo("YOLO v4.1", v4_model, image_path,
                                           prod_config.SESSION_DIR / "v4_1", use_preprocess, use_tta, use_sahi,
                                           model_label=_model_label(prod_config.V4_CLASSIFIER_WEIGHTS))
                v4_wall = time.perf_counter() - t4

                v3_dets = list((v3_result or {}).get("detections") or [])
                v4_dets = list((v4_result or {}).get("detections") or [])

                if v3_result is not None and v4_result is not None:
                    merged_dets = voting.merge_v3_v4_detections(v3_detections=v3_dets, v4_detections=v4_dets)
                    yolo_result = {
                        **v4_result, **v3_result,
                        "model": f"{_model_label(prod_config.V3_DETECTOR_WEIGHTS)}+{_model_label(prod_config.V4_CLASSIFIER_WEIGHTS)}_merged",
                        "time": round(float((v3_result or {}).get("time") or 0.0) +
                                      float((v4_result or {}).get("time") or 0.0), 4),
                        "wall_time_s": round(v3_wall + v4_wall, 4),
                        "detections": merged_dets,
                    }
                elif v3_result is not None:
                    logger.warning("[FALLBACK] Using v3.2 detections only because v4.1 did not return a result.")
                    yolo_result = {**v3_result, "detections": [
                        {**dict(d), "class": "acne"} for d in v3_dets
                        if float(d.get("confidence", 0.0)) >= prod_config.V3_MIN_CONF]}
                elif v4_result is not None:
                    logger.warning("[FALLBACK] Using v4.1 detections only because v3.2 did not return a result.")
                    yolo_result = {**v4_result, "detections": [
                        dict(d) for d in v4_dets
                        if str(d.get("class", "")).strip() != "other_lesion"
                        and float(d.get("confidence", 0.0)) > prod_config.V4_BOOST_MIN_CONF]}
                elif default_yolo_model is not None:
                    logger.warning("[FALLBACK] Both v3.2 and v4.1 returned no result; running default YOLO model.")
                    yolo_result = _safe_run_yolo("default YOLO", default_yolo_model, image_path,
                                                 prod_config.SESSION_DIR / "default_yolo",
                                                 use_preprocess, use_tta, use_sahi)
            else:
                active_single = default_yolo_model or v3_model or v4_model
                yolo_result = _safe_run_yolo("YOLO", active_single, image_path, prod_config.SESSION_DIR,
                                             use_preprocess, use_tta, use_sahi)

            # Faster R-CNN + voting
            logger.info(f"Resolved input image: {image_path.resolve()}")

            original_name = Path(str(image_url)).name
            frcnn_detections = run_faster_rcnn_inference(
                image_path=image_path, faster_rcnn_model=frcnn_model,
                source_name=original_name,
            )

            if yolo_result is None:
                logger.warning("[FALLBACK] YOLO produced no result; falling back to Faster R-CNN detections if available.")
                yolo_result = {"score": 0.0, "tta_applied": use_tta, "sahi_applied": use_sahi,
                               "image": {"output": str(image_path)}, "detections": []}

            final_detections = voting.vote_model_detections(
                yolo_detections=list(yolo_result.get("detections") or []),
                faster_rcnn_detections=frcnn_detections,
            )
            yolo_result["detections"] = final_detections
            logger.success("Model inference completed.")
        except Exception as exc:
            logger.exception(f"Inference failed for analysis {current_analysis_id}: {exc}")
            api_client.set_analysis_status(current_analysis_id, 3, headers)
            continue

        # Build + submit AnalysisResult
        try:
            detections_list = yolo_result.get("detections") or []
            acne_count = len(detections_list)
            tta_applied = bool(yolo_result.get("tta_applied", use_tta))
            sahi_applied = bool(yolo_result.get("sahi_applied", use_sahi))
            
            with PILImage.open(image_path) as img:
                img_shape = (img.height, img.width)
            nasi = calculate_score(detections_list, image_shape=img_shape, bbox_format="xywh")
            acne_score = round(nasi, 3)

            output_image_relative = (yolo_result.get("image") or {}).get("output") or str(image_path)
            saved_img_path, legend_tmp_path = _save_output_image(
                output_image_relative,
                image_path,
                detections_list,
                legend=prod_config.LEGEND,
            )
            output_image_abs = str(saved_img_path)
            if legend_tmp_path is not None:
                logger.info(f"Saved class legend to: {legend_tmp_path}")

            result_id = str(uuid.uuid4())
            detections_payload = [{
                "id": str(uuid.uuid4()),
                "analysisResultId": result_id,
                "className": str(d["class"]),
                "bbox": api_client.normalize_bbox(d["bbox"]),
                "confidence": float(d["confidence"]),
            } for d in detections_list]

            request_payload = {
                "id": result_id,
                "skinAnalysisId": current_analysis_id,
                "acneScore": acne_score,
                "acneCount": acne_count,
                "outputImageUrl": output_image_abs,
                "tta_applied": tta_applied,
                "sahi_applied": sahi_applied,
                "detections": detections_payload,
            }
            logger.info(f"[RESULT] Score={acne_score} | detections={acne_count} | "
                        f"TTA={tta_applied} | SAHI={sahi_applied} | time={yolo_result.get('time')}s")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            logger.exception(f"Could not build AnalysisResult for {current_analysis_id}: {exc}")
            api_client.set_analysis_status(current_analysis_id, 3, headers)
            continue

        try:
            response = api_client.submit_result(current_analysis_id, request_payload, headers)
            logger.info(f"Submit response: {response.status_code} | {response.text}")
            response.raise_for_status()
            logger.success(f"Saved result and {acne_count} detection(s) for analysis {current_analysis_id}.")
            api_client.set_analysis_status(current_analysis_id, 2, headers)
        except requests.RequestException as exc:
            logger.exception(f"Failed to submit result for analysis {current_analysis_id}: {exc}")
            api_client.set_analysis_status(current_analysis_id, 3, headers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-id", required=False, default=None,
                        help="ID analizy do przetworzenia")
    args = parser.parse_args()
    run_pipeline(args.analysis_id)