"""
HTTP communication with DermaAPI: fetch analyses, resolve images, submit results.
"""

import json
import os
from pathlib import Path

import requests
from loguru import logger

import prod_config

if not prod_config.API_SSL_VERIFY:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def build_headers() -> dict:
    headers = {"Accept": "application/json"}
    if prod_config.API_KEY:
        headers["X-API-Key"] = prod_config.API_KEY
    return headers


def fetch_pending_analyses(headers: dict, analysis_id: str | None = None) -> list[dict]:
    url = f"{prod_config.BASE_URL}/api/SkinAnalysis"
    logger.info(f"Fetching skin analyses from GET {url}...")
    response = requests.get(url, headers=headers, timeout=30, verify=prod_config.API_SSL_VERIFY)
    logger.info(f"GET /api/SkinAnalysis status: {response.status_code}")
    response.raise_for_status()

    data = response.json()
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("items") or data.get("data") or []
    else:
        items = []

    pending = []
    accepted = {0, "0", "pending", "new", 3, "3", "failed"}
    for item in items:
        item_id = str(item.get("id") or item.get("Id") or "").strip()
        if analysis_id:
            if item_id.lower() == analysis_id.strip().lower():
                pending.append(item)
            continue
        if item.get("status", item.get("Status")) in accepted:
            pending.append(item)

    logger.info(f"Found {len(pending)} pending analysis record(s) out of {len(items)} returned item(s).")
    return pending


def fetch_and_display_analysis(analysis_id: str, headers: dict, fallback_record: dict) -> dict:
    url = f"{prod_config.BASE_URL}/api/SkinAnalysis/{analysis_id}"
    logger.info(f"Fetching analysis details from GET {url}...")
    try:
        response = requests.get(url, headers=headers, timeout=30, verify=prod_config.API_SSL_VERIFY)
        response.raise_for_status()
        details = response.json()

        result = details.get("result") if isinstance(details, dict) else None
        if result:
            detections = result.get("detections") or []
            logger.info(f"Existing result: acneScore={result.get('acneScore')}, "
                        f"acneCount={result.get('acneCount')}, detections={len(detections)}")
            for index, detection in enumerate(detections, start=1):
                logger.info(f"Detection #{index}: class={detection.get('className')}, "
                            f"bbox={detection.get('bbox')}, confidence={detection.get('confidence')}")

        return details if isinstance(details, dict) else fallback_record
    except Exception as exc:
        logger.warning(f"Could not fetch analysis {analysis_id}: {exc}")
        print(json.dumps(fallback_record, indent=2, ensure_ascii=False))
        return fallback_record


def resolve_image_path(image_url: str, analysis_id: str, headers: dict) -> Path | None:
    """Find the input image locally or download it from the API."""
    if not image_url:
        return None

    local_candidate = prod_config._clean_path(image_url, prod_config.PROJECT_ROOT)
    if local_candidate.is_file():
        return local_candidate

    relative_path = str(image_url).strip().lstrip("/\\").replace("/", os.sep)
    for candidate in (
        prod_config.UPLOADS_DIR / Path(relative_path).name,
        prod_config.UPLOADS_DIR / relative_path,
    ):
        candidate = prod_config._clean_path(candidate)
        if candidate.is_file():
            return candidate

    if image_url.startswith(("http://", "https://")):
        candidates = [image_url]
    else:
        url_relative = str(image_url).lstrip("/")
        candidates = [
            f"{prod_config.BASE_URL}/{url_relative}",
            f"{prod_config.BASE_URL}/uploads/{url_relative}",
            f"{prod_config.BASE_URL}/api/SkinAnalysis/{analysis_id}/image",
        ]

    prod_config.API_INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(relative_path).suffix or ".jpg"
    downloaded_file = prod_config.API_INPUTS_DIR / f"{analysis_id}{suffix}"

    for download_url in dict.fromkeys(candidates):
        logger.info(f"Trying image download from {download_url}...")
        try:
            response = requests.get(download_url, headers=headers, timeout=30, verify=prod_config.API_SSL_VERIFY)
            if response.ok and response.content:
                downloaded_file.write_bytes(response.content)
                logger.info(f"Downloaded image to {downloaded_file.resolve()}")
                return downloaded_file
            logger.debug(f"Image URL returned status {response.status_code}: {download_url}")
        except requests.RequestException as exc:
            logger.debug(f"Image download failed for {download_url}: {exc}")

    logger.warning(f"Image not found locally or through API: {image_url}")
    return None


def submit_result(analysis_id: str, request_payload: dict, headers: dict) -> requests.Response:
    """Submit the AnalysisResult DTO (fields at JSON root, no wrapper)."""
    json_headers = {**headers, "Content-Type": "application/json"}
    if prod_config.RESULT_SUBMIT_ENDPOINT:
        endpoint = prod_config.RESULT_SUBMIT_ENDPOINT.format(id=analysis_id, analysisId=analysis_id)
        target_url = f"{prod_config.BASE_URL}/{endpoint.lstrip('/')}"
        method = prod_config.RESULT_SUBMIT_METHOD
    else:
        target_url = f"{prod_config.BASE_URL}/api/AnalysisResult"
        method = "POST"

    logger.info(f"Submitting AnalysisResult using {method} {target_url}")
    return requests.request(method, target_url, headers=json_headers,
                            json=request_payload, timeout=30, verify=prod_config.API_SSL_VERIFY)


def set_analysis_status(analysis_id: str, status: int, headers: dict) -> None:
    """Update SkinAnalysis status via existing PUT /api/SkinAnalysis/{id}."""
    url = f"{prod_config.BASE_URL}/api/SkinAnalysis/{analysis_id}"
    try:
        response = requests.get(url, headers=headers, timeout=30, verify=prod_config.API_SSL_VERIFY)
        response.raise_for_status()
        data = response.json()
        data["id"] = analysis_id
        data["status"] = status  # 0=Pending, 1=Processing, 2=Completed, 3=Failed
        response = requests.put(url, headers={**headers, "Content-Type": "application/json"},
                                json=data, timeout=30, verify=prod_config.API_SSL_VERIFY)
        response.raise_for_status()
        logger.info(f"Status of analysis {analysis_id} set to {status}.")
    except (requests.RequestException, ValueError) as exc:
        logger.warning(f"Could not set status={status} for analysis {analysis_id}: {exc}")


def delete_result(result_id: str, headers: dict) -> bool:
    try:
        response = requests.delete(
            f"{prod_config.BASE_URL}/api/AnalysisResult/{result_id}", headers=headers, timeout=30, verify=prod_config.API_SSL_VERIFY)
        response.raise_for_status()
        return True
    except requests.RequestException as exc:
        logger.warning(f"Could not delete previous result {result_id}: {exc}")
        return False


def normalize_bbox(raw_bbox) -> list[float]:
    """Convert a YOLO bounding box to a list of floats for the API."""
    parsed = json.loads(raw_bbox) if isinstance(raw_bbox, str) else raw_bbox
    if isinstance(parsed, dict):
        keys = ("x1", "y1", "x2", "y2")
        if any(parsed.get(key) is None for key in keys):
            raise ValueError(f"Incomplete bbox dictionary: {parsed}")
        return [float(parsed[key]) for key in keys]
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"Unsupported bbox format: {type(parsed).__name__}")
    return [float(c) for c in parsed]