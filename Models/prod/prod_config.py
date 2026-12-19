"""
Central configuration: environment variables, paths, thresholds, logging.
"""
from loguru import logger
try:
    import sys
    import os
    from pathlib import Path
    from urllib.parse import urlparse
    
    from dotenv import load_dotenv
    logger.info("Detection modules imported.")
except Exception as exc:
    logger.exception(f"FATAL: failed to import detection modules: {exc}")
    raise



SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = MODELS_DIR.parent

# Logging (walls off stderr + rotating file)
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | "
           "<cyan>{function:<24}:{line:<3}</cyan> | <level>{message}</level>",
)
LOG_DIR = SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger.add(
    LOG_DIR / "pipeline.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {function}:{line} | {message}",
    level="DEBUG",
    rotation="10 MB",
    retention="14 days",
    encoding="utf-8",
)

# .env loading
for env_candidate in (MODELS_DIR / ".env", PROJECT_ROOT / ".env"):
    if env_candidate.is_file():
        load_dotenv(env_candidate, override=False)
load_dotenv(override=False)


def _clean_path(raw_path, base_dir=None) -> Path:
    cleaned = str(raw_path).strip().strip('"').strip("'").replace("/", os.sep)
    path = Path(cleaned)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


# API connection and authentication settings
BASE_URL = os.getenv("DERMA_API_URL", "").strip().rstrip("/")
API_KEY = os.getenv("DERMA_API_KEY", "").strip()
_ssl_verify_raw = os.getenv("DERMA_API_SSL_VERIFY", "").strip().lower()
if _ssl_verify_raw in ("0", "false", "no", "off"):
    API_SSL_VERIFY = False
elif _ssl_verify_raw in ("1", "true", "yes", "on"):
    API_SSL_VERIFY = True
else:
    API_SSL_VERIFY = (urlparse(BASE_URL).hostname or "") not in ("localhost", "127.0.0.1", "::1")
RESULT_SUBMIT_ENDPOINT = os.getenv("RESULT_SUBMIT_ENDPOINT", "").strip()
RESULT_SUBMIT_METHOD = os.getenv("RESULT_SUBMIT_METHOD", "POST").strip().upper()

# Portable filesystem paths
MODEL_SRC_DIR = _clean_path(os.getenv("MODEL_SRC_DIR", Path("Models") / "yolo" / "src"), PROJECT_ROOT)
YOLO_RUNS_DIR = _clean_path(os.getenv("YOLO_RUNS_DIR", Path("Models") / "yolo" / "runs"), PROJECT_ROOT)
SESSION_DIR = _clean_path(os.getenv("SESSION_DIR", Path("Models") / "yolo" / "runs" / "predict" / "pipeline_session"), PROJECT_ROOT)
API_INPUTS_DIR = _clean_path(os.getenv("API_INPUTS_DIR", Path("Models") / "yolo" / "runs" / "predict" / "api_inputs"), PROJECT_ROOT)
UPLOADS_DIR = _clean_path(os.getenv("UPLOADS_DIR", Path("Backend") / "DermaAPI" / "Uploads"), PROJECT_ROOT)
OUTPUTS_DIR = _clean_path(os.getenv("OUTPUTS_DIR", Path("Backend") / "DermaAPI" / "Outputs"), PROJECT_ROOT)

MERGED_SESSION_DIR = SESSION_DIR / "merged_yolo"

# Merged YOLO configuration (v3.2 detector + v4.1 classifier)
MERGE_MODELS_ENABLED = os.getenv("MERGE_MODELS_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
V3_DETECTOR_WEIGHTS = _clean_path(os.getenv("V3_DETECTOR_WEIGHTS", Path("Models") / "yolo" / "weights" / "best_v3.2.pt"), PROJECT_ROOT)
V4_CLASSIFIER_WEIGHTS = _clean_path(os.getenv("V4_CLASSIFIER_WEIGHTS", Path("Models") / "yolo" / "weights" / "best_v4.1.pt"), PROJECT_ROOT)
V3_MIN_CONF = float(os.getenv("V3_MIN_CONF", "0.10"))
V4_MATCH_IOU = float(os.getenv("V4_MATCH_IOU", "0.20"))
V4_BOOST_MIN_CONF = float(os.getenv("V4_BOOST_MIN_CONF", "0.40"))
V4_OTHER_MIN_CONF = float(os.getenv("V4_OTHER_MIN_CONF", "0.60"))
V4_CONF_BOOST = float(os.getenv("V4_CONF_BOOST", "1.15"))
V4_OTHER_DEMOTE = float(os.getenv("V4_OTHER_DEMOTE", "0.50"))
FINAL_MIN_CONF = float(os.getenv("FINAL_MIN_CONF", "0.20"))

# Faster R-CNN / Detectron2 configuration
_frcnn_weights_raw = os.getenv("FASTER_RCNN_WEIGHTS_PATH", "").strip()
FASTER_RCNN_WEIGHTS_PATH = str(_clean_path(_frcnn_weights_raw, PROJECT_ROOT)) if _frcnn_weights_raw else ""
FASTER_RCNN_MIN_SCORE = float(os.getenv("FASTER_RCNN_MIN_SCORE", "0.40"))
FASTER_RCNN_SCORE_THRESH = float(os.getenv("FASTER_RCNN_SCORE_THRESH", "0.20"))
FASTER_RCNN_DEVICE = os.getenv("FASTER_RCNN_DEVICE", "").strip()
FASTER_RCNN_CONFIG = os.getenv(
    "FASTER_RCNN_CONFIG", "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
).strip()
FASTER_RCNN_MIN_SIZE_TEST = int(os.getenv("FASTER_RCNN_MIN_SIZE_TEST", "1300"))
FASTER_RCNN_MAX_SIZE_TEST = int(os.getenv("FASTER_RCNN_MAX_SIZE_TEST", "2000"))
FASTER_RCNN_DETECTIONS_PER_IMAGE = int(os.getenv("FASTER_RCNN_DETECTIONS_PER_IMAGE", "300"))
FASTER_RCNN_NUM_CLASSES = int(os.getenv("FASTER_RCNN_NUM_CLASSES", "11"))

# Detection voting (YOLO + Faster R-CNN)
VOTING_MODE = os.getenv("VOTING_MODE", "vote").strip().lower()
if VOTING_MODE not in {"vote", "union"}:
    VOTING_MODE = "vote"
VOTING_ENABLED = os.getenv("VOTING_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
VOTING_IOU_THRESHOLD = float(os.getenv("VOTING_IOU_THRESHOLD", "0.30"))
VOTE_YOLO_RAW_MIN_CONF = float(os.getenv("VOTE_YOLO_RAW_MIN_CONF", "0.20"))
VOTE_FRCNN_RAW_MIN_CONF = float(os.getenv("VOTE_FRCNN_RAW_MIN_CONF", "0.20"))
VOTE_MAX_CONF_BOOST = float(os.getenv("VOTE_MAX_CONF_BOOST", "0.25"))
VOTE_FINAL_MIN_CONF = float(os.getenv("VOTE_FINAL_MIN_CONF", "0.20"))

FORCE_REPROCESS = True
SAVE_LOCAL_ARTIFACTS = os.getenv("SAVE_LOCAL_ARTIFACTS", "true").strip().lower() in {"1", "true", "yes"}

CANONICAL_CLASSES = ["acne", "closed_comedo", "nodule", "open_comedo", "papule", "pustule"]
CANONICAL_CLASS_TO_ID = {name: i for i, name in enumerate(CANONICAL_CLASSES)}

FASTER_RCNN_CLASS_MAP_11 = {
    0: "acne", 1: None, 2: "papule", 3: None, 4: None, 5: None,
    6: "closed_comedo", 7: None, 8: "open_comedo", 9: "pustule", 10: "nodule",
}
# Roboflow fine-tune / 10 classes: acne_unclassified removed.
FASTER_RCNN_CLASS_MAP_10 = {
    0: None, 1: "papule", 2: None, 3: None, 4: None,
    5: "closed_comedo", 6: None, 7: "open_comedo", 8: "pustule", 9: "nodule",
}
FASTER_RCNN_CLASS_MAPS = {
    11: FASTER_RCNN_CLASS_MAP_11,
    10: FASTER_RCNN_CLASS_MAP_10,
}
FASTER_RCNN_CLASS_MAP = FASTER_RCNN_CLASS_MAP_11

# tmp: 
FASTER_RCNN_JSON_PATH = _clean_path(os.getenv("FASTER_RCNN_JSON_PATH", ""), PROJECT_ROOT)
LEGEND=os.getenv("LEGEND", "true").strip().lower() in {"1", "true", "yes"}

# Face-only acne detection
FACE_FILTER_ENABLED = os.getenv("FACE_FILTER_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
FACE_FALLBACK_FULL_IMAGE = os.getenv("FACE_FALLBACK_FULL_IMAGE", "true").strip().lower() in {"1", "true", "yes"}
FACE_CROP_MARGIN = float(os.getenv("FACE_CROP_MARGIN", "0.15"))
FACE_MIN_INSIDE_RATIO = float(os.getenv("FACE_MIN_INSIDE_RATIO", "0.30"))
FACE_EXCLUDE_EYES = os.getenv("FACE_EXCLUDE_EYES", "true").strip().lower() in {"1", "true", "yes"}
FACE_EXCLUDE_NOSTRILS = os.getenv("FACE_EXCLUDE_NOSTRILS", "true").strip().lower() in {"1", "true", "yes"}
FACE_LANDMARKER_MODEL = _clean_path(
    os.getenv("FACE_LANDMARKER_MODEL", Path("Models") / "prod" / "models" / "face_landmarker.task"),
    PROJECT_ROOT,
)

def log_configured_paths() -> None:
    """Log configured paths and API settings (called once from pipeline.py)."""
    logger.info("=== Configured Paths & Environment ===")
    logger.info(f"PROJECT_ROOT           : {PROJECT_ROOT}")
    logger.info(f"DERMA_API_URL          : {BASE_URL}")
    logger.info(f"API_KEY set            : {bool(API_KEY)}")
    logger.info(f"API_SSL_VERIFY         : {API_SSL_VERIFY}")
    logger.info(f"MERGE_MODELS_ENABLED   : {MERGE_MODELS_ENABLED}")
    logger.info(f"V3_DETECTOR_WEIGHTS    : {V3_DETECTOR_WEIGHTS.resolve()}")
    logger.info(f"V4_CLASSIFIER_WEIGHTS  : {V4_CLASSIFIER_WEIGHTS.resolve()}")
    logger.info(f"FASTER_RCNN_WEIGHTS    : {FASTER_RCNN_WEIGHTS_PATH or '<not configured>'}")
    logger.info(f"FASTER_RCNN_DEVICE     : {FASTER_RCNN_DEVICE or '<auto>'} | "
                f"score>={FASTER_RCNN_SCORE_THRESH} | min_score={FASTER_RCNN_MIN_SCORE} | "
                f"min_size={FASTER_RCNN_MIN_SIZE_TEST} | max_size={FASTER_RCNN_MAX_SIZE_TEST}")
    logger.info(f"VOTING_MODE            : {VOTING_MODE}")
    logger.info(f"VOTING_ENABLED         : {VOTING_ENABLED} | IoU={VOTING_IOU_THRESHOLD} | "
                f"yolo_min={VOTE_YOLO_RAW_MIN_CONF} | frcnn_min={VOTE_FRCNN_RAW_MIN_CONF} | "
                f"boost={VOTE_MAX_CONF_BOOST} | final_min={VOTE_FINAL_MIN_CONF}")
    logger.info(f"FACE_FILTER_ENABLED    : {FACE_FILTER_ENABLED} | fallback={FACE_FALLBACK_FULL_IMAGE} | "
                f"crop_margin={FACE_CROP_MARGIN} | min_inside={FACE_MIN_INSIDE_RATIO} | "
                f"eyes={FACE_EXCLUDE_EYES} | nostrils={FACE_EXCLUDE_NOSTRILS}")
    logger.info(f"FACE_LANDMARKER_MODEL  : {FACE_LANDMARKER_MODEL}")
    logger.info(f"SCRIPT_DIR             : {SCRIPT_DIR}")
    logger.info(f"MODEL_SRC_DIR          : {MODEL_SRC_DIR.resolve()}")
    logger.info(f"utils.py exists        : {(MODEL_SRC_DIR / 'utils.py').is_file()}")
    logger.info(f"predict.py exists      : {(MODEL_SRC_DIR / 'predict.py').is_file()}")
    logger.info("======================================")