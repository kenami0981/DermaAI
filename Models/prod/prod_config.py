"""
Central configuration: environment variables, paths, thresholds, logging.
"""
from loguru import logger
try:
    import sys
    import os
    from pathlib import Path
    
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

# FASTER R-CNN CONFIGURATION (PLACEHOLDER)
FASTER_RCNN_WEIGHTS_PATH = os.getenv("FASTER_RCNN_WEIGHTS_PATH", "").strip()
FASTER_RCNN_MIN_SCORE = float(os.getenv("FASTER_RCNN_MIN_SCORE", "0.40"))

# Detection voting (YOLO + Faster R-CNN)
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
FASTER_RCNN_CLASS_MAP = {
    0: "acne", 1: None, 2: "papule", 3: None, 4: None, 5: None,
    6: "closed_comedo", 7: None, 8: "open_comedo", 9: "pustule", 10: "nodule",
}

# tmp: 
FASTER_RCNN_JSON_PATH = _clean_path(os.getenv("FASTER_RCNN_JSON_PATH", ""), PROJECT_ROOT)
LEGEND=os.getenv("LEGEND", "true").strip().lower() in {"1", "true", "yes"}

def log_configured_paths() -> None:
    """Log configured paths and API settings (called once from pipeline.py)."""
    logger.info("=== Configured Paths & Environment ===")
    logger.info(f"PROJECT_ROOT           : {PROJECT_ROOT}")
    logger.info(f"DERMA_API_URL          : {BASE_URL}")
    logger.info(f"API_KEY set            : {bool(API_KEY)}")
    logger.info(f"MERGE_MODELS_ENABLED   : {MERGE_MODELS_ENABLED}")
    logger.info(f"V3_DETECTOR_WEIGHTS    : {V3_DETECTOR_WEIGHTS.resolve()}")
    logger.info(f"V4_CLASSIFIER_WEIGHTS  : {V4_CLASSIFIER_WEIGHTS.resolve()}")
    logger.info(f"FASTER_RCNN_WEIGHTS    : {FASTER_RCNN_WEIGHTS_PATH or '<not configured>'}")
    logger.info(f"VOTING_ENABLED         : {VOTING_ENABLED} | IoU={VOTING_IOU_THRESHOLD} | "
                f"yolo_min={VOTE_YOLO_RAW_MIN_CONF} | frcnn_min={VOTE_FRCNN_RAW_MIN_CONF} | "
                f"boost={VOTE_MAX_CONF_BOOST} | final_min={VOTE_FINAL_MIN_CONF}")
    logger.info(f"SCRIPT_DIR             : {SCRIPT_DIR}")
    logger.info(f"MODEL_SRC_DIR          : {MODEL_SRC_DIR.resolve()}")
    logger.info(f"utils.py exists        : {(MODEL_SRC_DIR / 'utils.py').is_file()}")
    logger.info(f"predict.py exists      : {(MODEL_SRC_DIR / 'predict.py').is_file()}")
    logger.info("======================================")