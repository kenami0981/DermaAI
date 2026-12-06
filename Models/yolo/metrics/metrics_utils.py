from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import re
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

sns.set_theme(style="whitegrid", context="notebook")


# 1. SHARED CONSTANTS, MAPPINGS AND COLOR PALETTES

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CONF_LIST = [0.05, 0.1, 0.2, 0.25, 0.3, 0.5]
IOU_LIST = [0.3, 0.5, 0.75]
FIXED_IOU = 0.50
EVAL_IOU = 0.50
IOU_THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
RULE_TEST_IOUS = [0.05, 0.1, 0.2, 0.3, 0.5]
IOU_5095 = np.round(np.linspace(0.50, 0.95, 10), 2).tolist()

TARGET_CLASS = "acne"
ID_TO_CLASS = {0: TARGET_CLASS}

ACNE_CLASS_IDS = {1, 2, 3, 4, 5}
ACNE_ID = 0  # Generic 'acne' class compatible with any acne subtype

ID_TO_NAME = {
    1: "closed_comedo",
    2: "open_comedo",
    3: "papule",
    4: "nodule",
    5: "pustule",
    ACNE_ID: "acne",
}
NAME_TO_ID = {v: k for k, v in ID_TO_NAME.items()}

V4_ID_TO_CLASS = {
    0: "other_lesion",
    1: "closed_comedo",
    2: "open_comedo",
    3: "papule",
    4: "nodule",
    5: "pustule",
}

MERGE_MAP = {
    0: 0,  # atrophic_scar -> other_lesion
    2: 0,  # hypertrophic_scar -> other_lesion
    3: 0,  # melasma -> other_lesion
    4: 0,  # nevus -> other_lesion
    7: 0,  # other -> other_lesion
    1: 1,  # closed_comedo -> closed_comedo
    6: 2,  # open_comedo -> open_comedo
    8: 3,  # papule -> papule
    5: 4,  # nodule -> nodule
    9: 5,  # pustule -> pustule
}

EXCLUDED_COMP_CLASSES = {"other_lesion"}
SEVERITY_ORDER = ["levle0", "levle1", "levle2", "levle3"]

CLASS_INDEX_ORDER = {
    "other_lesion": 0,
    "closed_comedo": 1,
    "open_comedo": 2,
    "papule": 3,
    "nodule": 4,
    "pustule": 5,
    "acne": 0,
}

DEFAULT_MODES = {
    "standard": dict(tta=False, sahi=False),
    "tta":      dict(tta=True,  sahi=False),
    "sahi":     dict(tta=False, sahi=True),
}

# Paleta inspirowana Okabe-Ito (bezpieczna dla daltonistów, dobra do druku i publikacji)
MODEL_PALETTE = {
    "v3.2 (acne)": "#0072B2",               # niebieski 
    "v3.2 (conf>=0.20)": "#56B4E9",
    "merged (prod)": "#009E73",            # morski 
    "v4.1 (bez other_lesion)": "#E69F00",   # pomarańczowy 
}

METRIC_PALETTE = {
    # Precision -> granat 
    "precision": "#0072B2",
    "Precision": "#0072B2",
    "Precision@0.5": "#0072B2",
    "delta_P": "#0072B2",
    "ΔP": "#0072B2",

    # Recall -> pomarańczowo-czerwony 
    "recall": "#D55E00",
    "Recall": "#D55E00",
    "Recall@0.5": "#D55E00",
    "delta_R": "#D55E00",
    "ΔR": "#D55E00",

    # mAP50 / AP50 -> zieleń
    "mAP50": "#009E73",
    "AP50": "#009E73",

    # mAP50_95 / AP50_95 -> błękit 
    "mAP50_95": "#56B4E9",
    "AP50_95": "#56B4E9",

    # F1 -> róż
    "f1": "#CC79A7",
    "F1": "#CC79A7",
    "F1@0.5": "#CC79A7",
    "delta_F1": "#CC79A7",
    "ΔF1": "#CC79A7",
}

BAR_COLOR_PRIMARY = "#0072B2"
BAR_COLOR_ACCENT = "#009E73"

BAR_COLOR_PRIMARY = "#1f77b4"
BAR_COLOR_ACCENT = "#6d4aff"


# 2. MODULE, FILE AND DATASET HELPERS

def load_pipeline_module(pipeline_file: Path, module_name: str = "derma_pipeline"):
    """Load the production integration script (e.g., process_pipeline_api.py)."""
    pipeline_path = Path(pipeline_file).resolve()
    assert pipeline_path.is_file(), f"Pipeline script not found: {pipeline_path}"
    parent_str = str(pipeline_path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    spec = importlib.util.spec_from_file_location(module_name, pipeline_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_predict_module(yolo_src: Path, module_name: str = "predict"):
    """Load YOLO inference module (e.g., yolo/src/predict.py)."""
    src_path = Path(yolo_src).resolve()
    assert src_path.exists(), f"Missing YOLO_SRC: {src_path}"
    import_dir = src_path.parent if src_path.is_file() else src_path
    import_dir_str = str(import_dir.resolve())
    if import_dir_str not in sys.path:
        sys.path.insert(0, import_dir_str)
    target_file = src_path if src_path.is_file() else src_path / "predict.py"
    spec = importlib.util.spec_from_file_location(module_name, target_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_images(img_dir: Path, exts: set[str] | None = None) -> list[Path]:
    """Collect a sorted list of image paths recursively."""
    img_path = Path(img_dir).resolve()
    assert img_path.exists(), f"Image directory not found: {img_path}"
    valid_exts = exts or IMAGE_EXTS
    imgs = sorted(
        p.resolve()
        for p in img_path.rglob("*")
        if p.is_file() and p.suffix.lower() in valid_exts
    )
    assert len(imgs) > 0, f"No images found in {img_path}"
    return imgs


def find_model_json(runs_dir: Path, img_stem: str) -> Path | None:
    """Locate results.json for a given image stem."""
    runs_path = Path(runs_dir)
    for p in (
        runs_path / f"img_{img_stem}" / "results.json",
        runs_path / img_stem / "results.json",
        runs_path / f"img_{img_stem}.json",
        runs_path / f"{img_stem}.json",
    ):
        if p.exists():
            return p
    return None


def find_ready_items(
    test_images_dir: Path,
    test_labels_dir: Path,
    v3_runs_dir: Path,
    v4_runs_dir: Path,
    exts: set[str] | None = None,
) -> tuple[list[dict], dict[str, list[str]], list[Path]]:
    """Return (ready_items, missing_dict, img_files) for complete GT + v3 + v4 pairs."""
    valid_exts = exts or IMAGE_EXTS
    img_files = sorted(
        p for p in Path(test_images_dir).iterdir()
        if p.is_file() and p.suffix.lower() in valid_exts
    )
    missing = {"gt": [], "v3": [], "v4": []}
    ready_items = []

    labels_dir = Path(test_labels_dir)
    for img_path in img_files:
        stem = img_path.stem
        gt_path = labels_dir / f"{stem}.txt"
        v3_json = find_model_json(v3_runs_dir, stem)
        v4_json = find_model_json(v4_runs_dir, stem)

        if not gt_path.exists():
            missing["gt"].append(stem)
            continue
        if v3_json is None:
            missing["v3"].append(stem)
            continue
        if v4_json is None:
            missing["v4"].append(stem)
            continue

        ready_items.append({
            "stem": stem,
            "img_path": img_path,
            "gt_path": gt_path,
            "v3_json": v3_json,
            "v4_json": v4_json,
        })

    return ready_items, missing, img_files



# 3. INFERENCE RECORD AND OUTPUT HELPERS

def load_existing_records(raw_path: Path) -> tuple[list[dict], set[tuple]]:
    """Load existing detections_raw.json records and return (records, done_keys)."""
    raw_file = Path(raw_path).resolve()
    records = []
    if raw_file.exists():
        try:
            loaded = json.loads(raw_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                records = loaded
                print(f"[CHK-JSON] loaded {len(records)} records from {raw_file.name}")
            else:
                print(f"[WARN-JSON] {raw_file.name} is not a list - starting fresh")
        except Exception as e:
            print(f"[WARN-JSON] failed to read {raw_file.name}: {e} - starting fresh")
    else:
        print("[CHK-JSON] detections_raw.json not found - starting fresh")

    done_keys = {
        (r.get("model_key", r.get("model")), r.get("variant"), r.get("image"))
        for r in records
    }
    done_by_mv = defaultdict(int)
    for m_k, v_k, _ in done_keys:
        done_by_mv[(m_k, v_k)] += 1
    if done_by_mv:
        print("[CHK-DONE] completed images by (model_key, variant):", dict(sorted(done_by_mv.items())))
    return records, done_keys


def build_record(
    m_key: str,
    mode: str,
    args: dict,
    img_p: Path,
    res: dict | None,
    dt: float,
    force_model_name: str | None = None,
) -> dict:
    res = res or {}
    dets = res.get("detections") or []
    res_model = res.get("model")
    model_val = force_model_name or (res_model if res_model not in (None, "") else m_key)
    return {
        "model_key": m_key,
        "model": model_val,
        "variant": mode,
        "image": img_p.name,
        "score": res.get("score"),
        "time": res.get("time", round(dt, 4)),
        "wall_time_s": round(dt, 4),
        "internal_time_s": res.get("time"),
        "tta_applied": bool(res.get("tta_applied", args.get("tta", False))),
        "sahi_applied": bool(res.get("sahi_applied", args.get("sahi", False))),
        "n_dets": len(dets),
        "detections": dets,
    }


def save_outputs(recs: list, out_dir: Path) -> tuple[Path, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_p = (out_path / "detections_raw.json").resolve()
    raw_p.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")

    tim_p = (out_path / "timing_summary.csv").resolve()
    agg = defaultdict(lambda: [0.0, 0, 0])
    for r in recs:
        m_grp = r.get("model_key", r.get("model"))
        v_grp = r.get("variant")
        a = agg[(m_grp, v_grp)]
        a[0] += float(r.get("wall_time_s") or 0.0)
        a[1] += 1
        a[2] += int(r.get("n_dets") or 0)

    with open(tim_p, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=["model", "variant", "n_images", "total_detections", "wall_time_total_s", "s_per_image"],
        )
        wr.writeheader()
        for (m, v), (t, n, nd) in sorted(agg.items()):
            wr.writerow({
                "model": m,
                "variant": v,
                "n_images": n,
                "total_detections": nd,
                "wall_time_total_s": round(t, 1),
                "s_per_image": round(t / n, 4) if n else 0.0,
            })
    return raw_p, tim_p



# 4. GEOMETRY, GT, PREDICTIONS AND EVALUATION FUNCTIONS

def compute_iou_matrix(boxes_a, boxes_b) -> np.ndarray:
    """Pairwise IoU matrix for boxes formatted as [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=float)
    a = np.asarray(boxes_a, dtype=float)[:, None, :]
    b = np.asarray(boxes_b, dtype=float)[None, :, :]
    inter_w = np.maximum(0.0, np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]))
    inter_h = np.maximum(0.0, np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]))
    inter_area = inter_w * inter_h
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter_area
    return np.where(union > 0, inter_area / union, 0.0)


def yolo_norm_to_xyxy(cx, cy, w, h, img_w, img_h) -> np.ndarray:
    """Convert normalized YOLO box [cx, cy, w, h] to pixel [x1, y1, x2, y2]."""
    return np.array([
        (cx - w / 2.0) * img_w, (cy - h / 2.0) * img_h,
        (cx + w / 2.0) * img_w, (cy + h / 2.0) * img_h,
    ], dtype=float)


def load_v3_acne_gt(gt_path: Path, img_w: int, img_h: int) -> list[dict]:
    """Load GT labels from v3.2 variant where every lesion is mapped to 'acne'."""
    gts = []
    gt_file = Path(gt_path)
    if not gt_file.exists():
        return gts
    with open(gt_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cx, cy, w, h = map(float, parts[1:5])
            gts.append({
                "class_id": ACNE_ID,
                "class_name": "acne",
                "bbox_xyxy": yolo_norm_to_xyxy(cx, cy, w, h, img_w, img_h),
            })
    return gts


def load_acne_gt(gt_path: Path, img_w: int, img_h: int) -> list[dict]:
    """Load GT labels skipping classes mapped to other_lesion (ID 0)."""
    gts = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            mapped_id = MERGE_MAP.get(int(float(parts[0])), 0)
            if mapped_id not in ACNE_CLASS_IDS:
                continue
            cx, cy, w, h = map(float, parts[1:5])
            gts.append({
                "class_id": mapped_id,
                "class_name": ID_TO_NAME[mapped_id],
                "bbox_xyxy": yolo_norm_to_xyxy(cx, cy, w, h, img_w, img_h),
            })
    return gts


def prepare_v3_preds(v3_dets: list[dict], dp, min_conf: float = 0.0) -> list[dict]:
    """Prepare raw v3.2 detections as generic 'acne'."""
    preds = []
    for d in v3_dets:
        conf = float(d.get("confidence", 0.0))
        if conf < min_conf:
            continue
        preds.append({
            "class_id": ACNE_ID,
            "class_name": "acne",
            "conf": conf,
            "bbox_xyxy": dp.cxcywh_to_xyxy(d["bbox"]),
        })
    preds.sort(key=lambda x: x["conf"], reverse=True)
    return preds


def prepare_v4_preds(v4_dets: list[dict], dp) -> list[dict]:
    """Prepare raw v4.1 detections excluding other_lesion."""
    preds = []
    for d in v4_dets:
        if d.get("class") == "other_lesion":
            continue
        cls_id = NAME_TO_ID.get(d.get("class", ""), ACNE_ID)
        preds.append({
            "class_id": cls_id,
            "class_name": ID_TO_NAME[cls_id],
            "conf": float(d.get("confidence", 0.0)),
            "bbox_xyxy": dp.cxcywh_to_xyxy(d["bbox"]),
        })
    preds.sort(key=lambda x: x["conf"], reverse=True)
    return preds


def merge_via_production(
    v3_dets: list[dict],
    v4_dets: list[dict],
    dp,
    v3_min_conf: float | None = None,
    match_iou_thresh: float | None = None,
    v4_boost_min_conf: float | None = None,
    v4_other_min_conf: float | None = None,
    conf_boost: float | None = None,
    other_demote: float | None = None,
    final_min_conf: float | None = None,
    v4_conf_thresh: float | None = None,
) -> list[dict]:
    """Merge detections via production dp.merge_v3_v4_detections."""
    resolved_boost_min = v4_boost_min_conf if v4_boost_min_conf is not None else v4_conf_thresh

    kwargs = {}
    if v3_min_conf is not None:
        kwargs["v3_min_conf"] = v3_min_conf
    elif hasattr(dp, "V3_MIN_CONF"):
        kwargs["v3_min_conf"] = dp.V3_MIN_CONF

    if match_iou_thresh is not None:
        kwargs["match_iou_thresh"] = match_iou_thresh
    elif hasattr(dp, "V4_MATCH_IOU"):
        kwargs["match_iou_thresh"] = dp.V4_MATCH_IOU

    if resolved_boost_min is not None:
        kwargs["v4_boost_min_conf"] = resolved_boost_min
    elif hasattr(dp, "V4_BOOST_MIN_CONF"):
        kwargs["v4_boost_min_conf"] = dp.V4_BOOST_MIN_CONF

    if v4_other_min_conf is not None:
        kwargs["v4_other_min_conf"] = v4_other_min_conf
    elif hasattr(dp, "V4_OTHER_MIN_CONF"):
        kwargs["v4_other_min_conf"] = dp.V4_OTHER_MIN_CONF

    if conf_boost is not None:
        kwargs["conf_boost"] = conf_boost
    elif hasattr(dp, "V4_CONF_BOOST"):
        kwargs["conf_boost"] = dp.V4_CONF_BOOST

    if other_demote is not None:
        kwargs["other_demote"] = other_demote
    elif hasattr(dp, "V4_OTHER_DEMOTE"):
        kwargs["other_demote"] = dp.V4_OTHER_DEMOTE

    if final_min_conf is not None:
        kwargs["final_min_conf"] = final_min_conf
    elif hasattr(dp, "FINAL_MIN_CONF"):
        kwargs["final_min_conf"] = dp.FINAL_MIN_CONF

    merged = dp.merge_v3_v4_detections(
        v3_detections=v3_dets,
        v4_detections=v4_dets,
        **kwargs,
    )
    preds = []
    for m in merged:
        cls_name = str(m.get("class", "")).strip()
        if not cls_name or cls_name == "other_lesion":
            continue
        cls_id = NAME_TO_ID.get(cls_name, ACNE_ID)
        preds.append({
            "class_id": cls_id,
            "class_name": ID_TO_NAME[cls_id],
            "conf": float(m.get("confidence", 0.0)),
            "bbox_xyxy": dp.cxcywh_to_xyxy(m["bbox"]),
        })
    return preds

def build_dataset_items(ready_items: list[dict], dp, use_v3_gt: bool = True) -> list[dict]:
    """Build per-image evaluation items with GT and v3, v4, and merged predictions."""
    dataset_items = []
    for it in ready_items:
        with Image.open(it["img_path"]) as im:
            img_w, img_h = im.size
        with open(it["v3_json"], "r", encoding="utf-8") as f:
            v3_raw = json.load(f).get("detections", [])
        with open(it["v4_json"], "r", encoding="utf-8") as f:
            v4_raw = json.load(f).get("detections", [])

        gts = (
            load_v3_acne_gt(it["gt_path"], img_w, img_h)
            if use_v3_gt
            else load_acne_gt(it["gt_path"], img_w, img_h)
        )
        dataset_items.append({
            "stem": it["stem"],
            "v3_raw": v3_raw,
            "v4_raw": v4_raw,
            "gts": gts,
            "v3_preds": prepare_v3_preds(v3_raw, dp),
            "v4_preds": prepare_v4_preds(v4_raw, dp),
            "merged_preds": merge_via_production(v3_raw, v4_raw, dp),
        })
    return dataset_items


def classes_compatible(pred_cls_id: int, gt_cls_id: int, class_aware: bool = True) -> bool:
    if not class_aware:
        return True
    if pred_cls_id == ACNE_ID:
        return gt_cls_id in ACNE_CLASS_IDS or gt_cls_id == ACNE_ID
    if gt_cls_id == ACNE_ID and pred_cls_id in ACNE_CLASS_IDS:
        return True
    return pred_cls_id == gt_cls_id


def evaluate(
    preds: list[dict],
    gts: list[dict],
    iou_thresh: float = 0.5,
    class_aware: bool = True,
) -> dict:
    """Compute TP, FP, FN, Precision, Recall, F1, and mean IoU on TPs."""
    if not gts:
        return {
            "tp": 0, "fp": len(preds), "fn": 0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou": np.nan,
        }

    iou_mat = compute_iou_matrix(
        [p["bbox_xyxy"] for p in preds],
        [g["bbox_xyxy"] for g in gts],
    )
    matched_gt, tp, ious = set(), 0, []

    for i, p in enumerate(preds):
        best_iou, best_g = -1.0, -1
        for j, g in enumerate(gts):
            if j in matched_gt or not classes_compatible(p["class_id"], g["class_id"], class_aware):
                continue
            if iou_mat[i, j] > best_iou:
                best_iou, best_g = iou_mat[i, j], j
        if best_g >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_g)
            tp += 1
            ious.append(best_iou)

    fp = len(preds) - tp
    fn = len(gts) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "mean_iou": float(np.mean(ious)) if ious else np.nan,
    }


def compute_global_metrics(tp: int, fp: int, fn: int, iou_list: list[float]):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(iou_list)) if iou_list else np.nan
    return precision, recall, f1, mean_iou


def evaluate_all_models_table(
    dataset_items: list[dict],
    iou_thresholds: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df_test, df_diff) across IoU thresholds."""
    thrs = iou_thresholds or IOU_THRESHOLDS

    def _eval_one_thr(iou_thr: float) -> dict:
        stats = {k: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for k in ("v3", "v4", "merged")}
        for item in dataset_items:
            for key in stats:
                res = evaluate(item[f"{key}_preds"], item["gts"], iou_thresh=iou_thr, class_aware=True)
                s = stats[key]
                s["tp"] += res["tp"]
                s["fp"] += res["fp"]
                s["fn"] += res["fn"]
                if res["tp"] > 0 and not np.isnan(res["mean_iou"]):
                    s["ious"].extend([res["mean_iou"]] * res["tp"])
        row = {"iou_thr": iou_thr}
        for key in stats:
            p, r, f1, miou = compute_global_metrics(
                stats[key]["tp"], stats[key]["fp"], stats[key]["fn"], stats[key]["ious"]
            )
            row.update({
                f"{key}_P": round(p, 3),
                f"{key}_R": round(r, 3),
                f"{key}_F1": round(f1, 3),
                f"{key}_IoU": round(miou, 3) if not np.isnan(miou) else np.nan,
            })
        return row

    df_test = pd.DataFrame([_eval_one_thr(thr) for thr in thrs])
    df_diff = pd.DataFrame({
        "iou_thr": df_test["iou_thr"],
        "delta_P": (df_test["merged_P"] - df_test["v3_P"]).round(3),
        "delta_R": (df_test["merged_R"] - df_test["v3_R"]).round(3),
        "delta_F1": (df_test["merged_F1"] - df_test["v3_F1"]).round(3),
    })
    return df_test, df_diff


def eval_acne_detection_ap50_pr(
    preds_flat: list[dict],
    gts_by_image: dict,
    iou_thr: float = EVAL_IOU,
) -> dict:
    """Compute AP50, Precision, and Recall against GT ('acne')."""
    preds = sorted(preds_flat, key=lambda p: -p["conf"])
    n_gt = sum(len(g) for g in gts_by_image.values())
    if n_gt == 0:
        return {
            "AP50": np.nan, "Precision": np.nan, "Recall": np.nan,
            "TP": 0, "FP": len(preds), "FN": 0, "n_pred": len(preds),
        }
    if len(preds) == 0:
        return {
            "AP50": 0.0, "Precision": 0.0, "Recall": 0.0,
            "TP": 0, "FP": 0, "FN": n_gt, "n_pred": 0,
        }

    matched = {stem: np.zeros(len(g), dtype=bool) for stem, g in gts_by_image.items()}
    tp_arr = np.zeros(len(preds))
    fp_arr = np.zeros(len(preds))

    for i, p in enumerate(preds):
        gts = gts_by_image.get(p["stem"], [])
        if not gts:
            fp_arr[i] = 1.0
            continue
        ious = compute_iou_matrix([p["bbox_xyxy"]], [g["bbox_xyxy"] for g in gts])[0]
        best_j = int(np.argmax(ious))
        best_iou = float(ious[best_j])
        if not matched[p["stem"]][best_j] and best_iou >= iou_thr:
            matched[p["stem"]][best_j] = True
            tp_arr[i] = 1.0
        else:
            fp_arr[i] = 1.0

    cum_tp = np.cumsum(tp_arr)
    cum_fp = np.cumsum(fp_arr)
    rec = cum_tp / n_gt
    prec = cum_tp / np.maximum(cum_tp + cum_fp, np.finfo(float).eps)

    mrec = np.concatenate(([0.0], rec, [rec[-1]]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for k in range(len(mpre) - 1, 0, -1):
        mpre[k - 1] = max(mpre[k - 1], mpre[k])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap50 = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    total_tp = int(tp_arr.sum())
    total_fp = int(fp_arr.sum())
    total_fn = int(n_gt - total_tp)

    return {
        "AP50": ap50,
        "Precision": float(prec[-1]),
        "Recall": float(rec[-1]),
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "n_pred": len(preds),
    }


def calc_f1(p: float, r: float) -> float:
    if np.isnan(p) or np.isnan(r) or (p + r) == 0:
        return 0.0
    return float(2 * p * r / (p + r))


def parse_severity(text: str) -> str:
    """Extract severity tag such as 'levle0'..'levle3' from filename, stem, or path."""
    s = str(text).lower()
    m = re.search(r"lev(?:le|el|l)[_-]?(\d+)", s)
    if not m:
        return "unknown"
    return f"levle{int(m.group(1))}"


def map_gt_class_id(
    raw_cid: int,
    id_to_class: dict[int, str] | None,
    merge_map: dict[int, int] | None,
    default_class: str,
) -> str:
    """Map raw GT class ID (optionally via merge_map) to class name."""
    if id_to_class is None:
        return default_class.lower()
    mapped_cid = merge_map.get(raw_cid, raw_cid) if merge_map is not None else raw_cid
    return id_to_class.get(mapped_cid, str(mapped_cid)).lower()


def load_gt(
    images_dir: Path,
    labels_dir: Path,
    id_to_class: dict[int, str] | None = None,
    merge_map: dict[int, int] | None = None,
    default_class: str = TARGET_CLASS,
) -> tuple[dict, dict]:
    """Load GT boxes in pixels and image metadata keyed by stem."""
    sizes = {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            im = cv2.imread(str(p))
            if im is not None:
                sizes[p.stem] = (im.shape[1], im.shape[0])

    gt_boxes, gt_meta = {}, {}
    for lf in sorted(labels_dir.rglob("*.txt")):
        stem = lf.stem
        if stem not in sizes:
            continue
        W, H = sizes[stem]
        sev = parse_severity(f"{lf.parent.name}/{stem}")
        boxes = []
        for line in lf.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            raw_cid = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:])
            cname = map_gt_class_id(raw_cid, id_to_class, merge_map, default_class)
            boxes.append((cname, [
                (cx - bw / 2.0) * W,
                (cy - bh / 2.0) * H,
                (cx + bw / 2.0) * W,
                (cy + bh / 2.0) * H,
            ]))
        gt_boxes[stem] = boxes
        gt_meta[stem] = {
            "stem": stem,
            "severity": sev,
            "n_gt": len(boxes),
            "width": W,
            "height": H,
        }
    return gt_boxes, gt_meta


def load_run_results(runs_dir: Path, default_class: str = TARGET_CLASS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load image-level and detection-level records from runs/<run_name>/img_<stem>/results.json."""
    img_rows, det_rows = [], []
    if not runs_dir.exists():
        return pd.DataFrame(), pd.DataFrame()

    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        run_name = run_dir.name
        parts = run_name.split("_")
        variant = parts[-1] if (len(parts) >= 2 and parts[-1] in {"standard", "tta", "sahi"}) else "unknown"

        for rf in sorted(run_dir.glob("img_*/results.json")):
            stem = rf.parent.name[4:] if rf.parent.name.startswith("img_") else rf.parent.name
            try:
                data = json.loads(rf.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"[WARN] Failed to read {rf}: {e}")
                continue

            sev = parse_severity(f"{stem}/{rf}")
            dets_raw = data.get("detections") or []

            img_rows.append({
                "run": run_name,
                "variant": variant,
                "model_reported": data.get("model"),
                "stem": stem,
                "severity": sev,
                "score": data.get("score"),
                "time_s": data.get("time"),
                "tta_applied": data.get("tta_applied"),
                "sahi_applied": data.get("sahi_applied"),
                "n_dets_raw": len(dets_raw),
            })

            for d in dets_raw:
                bb = d.get("bbox") or []
                if len(bb) != 4:
                    continue
                cx, cy, bw, bh = map(float, bb)
                cname = str(d.get("class") or default_class).lower()
                det_rows.append({
                    "run": run_name,
                    "variant": variant,
                    "stem": stem,
                    "severity": sev,
                    "class": cname,
                    "conf": float(d.get("confidence", 0.0)),
                    "box": [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
                })

    return pd.DataFrame(img_rows), pd.DataFrame(det_rows)


def filter_v3_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only runs belonging to v3 models."""
    if df.empty or "run" not in df.columns:
        return df
    return df[df["run"].astype(str).str.lower().str.startswith("v3")].copy()


def get_v4_gt_boxes(default_gt_boxes: dict, v4_images: Path, v4_labels: Path) -> dict:
    """Load V4 GT mapped through MERGE_MAP -> V4_ID_TO_CLASS, or fall back to default_gt_boxes."""
    if v4_images.exists() and v4_labels.exists():
        v4_gt_boxes, _ = load_gt(
            v4_images,
            v4_labels,
            id_to_class=V4_ID_TO_CLASS,
            merge_map=MERGE_MAP,
        )
        if v4_gt_boxes:
            return v4_gt_boxes
    return default_gt_boxes


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_ap_voc_style(tps: np.ndarray, fps: np.ndarray, n_gt: int) -> float:
    """Standard all-point interpolated AP across detections sorted descending by confidence."""
    if n_gt <= 0 or len(tps) == 0:
        return 0.0
    ctp = np.cumsum(tps)
    cfp = np.cumsum(fps)
    rec = ctp / float(n_gt)
    prec = ctp / np.maximum(ctp + cfp, 1e-12)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def match_predictions_global(
    df_preds: pd.DataFrame,
    gt_boxes_by_img: dict[str, list[list[float]]],
    iou_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match all predictions (sorted by conf descending) globally against GT boxes."""
    if df_preds.empty:
        return np.array([], dtype=int), np.array([], dtype=int)

    preds_sorted = df_preds.sort_values("conf", ascending=False)
    matched = {stem: [False] * len(boxes) for stem, boxes in gt_boxes_by_img.items()}

    tps, fps = [], []
    for row in preds_sorted.itertuples(index=False):
        stem = row.stem
        gt_list = gt_boxes_by_img.get(stem, [])
        if not gt_list:
            tps.append(0)
            fps.append(1)
            continue

        best_iou = 0.0
        best_idx = -1
        for j, gb in enumerate(gt_list):
            if matched[stem][j]:
                continue
            val = iou_xyxy(row.box, gb)
            if val > best_iou:
                best_iou = val
                best_idx = j

        if best_idx >= 0 and best_iou >= iou_thr:
            matched[stem][best_idx] = True
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)

    return np.array(tps, dtype=int), np.array(fps, dtype=int)


def compute_map_scores(
    df_preds: pd.DataFrame,
    gt_by_img: dict[str, list[list[float]]],
    n_gt_total: int,
    iou_5095: list[float],
) -> tuple[float, float]:
    """Shared helper computing (AP50, AP50_95)."""
    ap50_tps, ap50_fps = match_predictions_global(df_preds, gt_by_img, FIXED_IOU)
    ap50_val = compute_ap_voc_style(ap50_tps, ap50_fps, n_gt_total)

    ap_grid = []
    for thr in iou_5095:
        t_arr, f_arr = match_predictions_global(df_preds, gt_by_img, float(thr))
        ap_grid.append(compute_ap_voc_style(t_arr, f_arr, n_gt_total))
    ap5095_val = float(np.mean(ap_grid)) if ap_grid else 0.0
    return ap50_val, ap5095_val


def compute_prf_metrics(
    df_preds: pd.DataFrame,
    gt_by_img: dict[str, list[list[float]]],
    n_gt_total: int,
    conf_thr: float,
    iou_thr: float,
) -> dict:
    """Shared helper computing TP, FP, FN, Precision, Recall, F1, and prediction count."""
    sub_c = df_preds[df_preds["conf"] >= conf_thr] if not df_preds.empty else df_preds
    t_arr, f_arr = match_predictions_global(sub_c, gt_by_img, float(iou_thr))
    tp = int(t_arr.sum())
    fp = int(f_arr.sum())
    fn = max(0, n_gt_total - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / n_gt_total if n_gt_total > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_gt": n_gt_total,
        "n_pred": len(sub_c),
    }


def eval_detection_metrics(
    gt_boxes: dict,
    df_det: pd.DataFrame,
    conf_list: list[float],
    iou_list: list[float],
    iou_5095: list[float],
    target_class: str = TARGET_CLASS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute single-class (acne) mAP50, mAP50_95, and Precision/Recall/F1 across conf x IoU."""
    gt_acne = {
        stem: [box for cname, box in items if cname == target_class]
        for stem, items in gt_boxes.items()
    }
    n_gt_total = sum(len(v) for v in gt_acne.values())

    all_runs = sorted(df_det["run"].unique()) if not df_det.empty else []
    map_rows = []
    prf_rows = []

    for run_name in all_runs:
        g_run = df_det[df_det["run"] == run_name]
        variant = g_run["variant"].iloc[0]
        g_cls = g_run[g_run["class"] == target_class]

        map50_val, map5095_val = compute_map_scores(g_cls, gt_acne, n_gt_total, iou_5095)
        map_rows.append({
            "run": run_name,
            "variant": variant,
            "class": target_class,
            "n_gt": n_gt_total,
            "n_pred_all": len(g_cls),
            "mAP50": round(map50_val, 4),
            "mAP50_95": round(map5095_val, 4),
        })

        for conf_thr in conf_list:
            for iou_thr in iou_list:
                prf = compute_prf_metrics(g_cls, gt_acne, n_gt_total, conf_thr, iou_thr)
                prf_rows.append({
                    "run": run_name,
                    "variant": variant,
                    "conf_thr": conf_thr,
                    "iou_thr": iou_thr,
                    **prf,
                })

    df_map = pd.DataFrame(
        map_rows,
        columns=["run", "variant", "class", "n_gt", "n_pred_all", "mAP50", "mAP50_95"],
    )
    df_prf = pd.DataFrame(
        prf_rows,
        columns=["run", "variant", "conf_thr", "iou_thr", "precision", "recall", "f1", "tp", "fp", "fn", "n_gt", "n_pred"],
    )
    return df_map, df_prf


def build_combined_map_prf_iou05(
    gt_boxes: dict,
    df_det: pd.DataFrame,
    conf_list: list[float],
    iou_5095: list[float],
    target_class: str = TARGET_CLASS,
) -> pd.DataFrame:
    """Combined mAP50, mAP50_95 and Precision/Recall/F1 at fixed IoU = 0.50 across confidence thresholds."""
    gt_cls_map = {
        stem: [box for cname, box in items if cname == target_class]
        for stem, items in gt_boxes.items()
    }
    n_gt_total = sum(len(v) for v in gt_cls_map.values())
    all_runs = sorted(df_det["run"].unique()) if not df_det.empty else []
    rows = []

    for run_name in all_runs:
        g_run = df_det[df_det["run"] == run_name]
        variant = g_run["variant"].iloc[0]
        g_cls = g_run[g_run["class"] == target_class]

        map50_val, map5095_val = compute_map_scores(g_cls, gt_cls_map, n_gt_total, iou_5095)
        for conf_thr in conf_list:
            prf = compute_prf_metrics(g_cls, gt_cls_map, n_gt_total, conf_thr, FIXED_IOU)
            rows.append({
                "run": run_name,
                "variant": variant,
                "class": target_class,
                "conf_thr": conf_thr,
                "mAP50": round(map50_val, 4),
                "mAP50_95": round(map5095_val, 4),
                **prf,
            })

    return pd.DataFrame(
        rows,
        columns=["run", "variant", "class", "conf_thr", "mAP50", "mAP50_95", "precision", "recall", "f1", "tp", "fp", "fn", "n_gt", "n_pred"],
    )


def eval_v4_per_class(
    df_det: pd.DataFrame,
    conf_list: list[float],
    iou_5095: list[float],
    v4_gt_boxes: dict,
) -> pd.DataFrame:
    """Per-class mAP50, mAP50_95, and Precision/Recall/F1 (at IoU = 0.50) for v4* runs."""
    if df_det.empty:
        return pd.DataFrame()

    v4_runs = sorted(r for r in df_det["run"].unique() if r.lower().startswith("v4"))
    if not v4_runs:
        return pd.DataFrame()

    g_v4_all = df_det[df_det["run"].isin(v4_runs)]
    classes = sorted(
        {cname for items in v4_gt_boxes.values() for cname, _ in items}
        | set(V4_ID_TO_CLASS.values())
        | set(g_v4_all["class"].dropna().unique())
    )
    classes = [c.lower() for c in classes if c]

    rows = []
    for run_name in v4_runs:
        g_run = df_det[df_det["run"] == run_name]
        variant = g_run["variant"].iloc[0]

        for cname in classes:
            gt_c = {
                stem: [box for cls_i, box in items if cls_i == cname]
                for stem, items in v4_gt_boxes.items()
            }
            n_gt_c = sum(len(v) for v in gt_c.values())
            pred_c = g_run[g_run["class"] == cname]

            map50_val, map5095_val = compute_map_scores(pred_c, gt_c, n_gt_c, iou_5095)
            for conf_thr in conf_list:
                prf = compute_prf_metrics(pred_c, gt_c, n_gt_c, conf_thr, FIXED_IOU)
                rows.append({
                    "run": run_name,
                    "variant": variant,
                    "class": cname,
                    "conf_thr": conf_thr,
                    "AP50": round(map50_val, 4),
                    "AP50_95": round(map5095_val, 4),
                    **prf,
                })

    return pd.DataFrame(
        rows,
        columns=["run", "variant", "class", "conf_thr", "AP50", "AP50_95", "precision", "recall", "f1", "tp", "fp", "fn", "n_gt", "n_pred"],
    )


def eval_timing_stats(df_img: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Processing time stats per run and per (run, variant, severity)."""
    if df_img.empty:
        return pd.DataFrame(), pd.DataFrame()

    d = df_img.dropna(subset=["time_s"]).copy()
    d["time_s"] = d["time_s"].astype(float)

    by_run = (
        d.groupby(["run", "variant"], dropna=False)["time_s"]
        .agg(
            n_images="count",
            total_s="sum",
            mean_s="mean",
            median_s="median",
            std_s="std",
            min_s="min",
            max_s="max",
        )
        .reset_index()
        .round(4)
    )

    by_sev = (
        d.groupby(["run", "variant", "severity"], dropna=False)["time_s"]
        .agg(
            n_images="count",
            total_s="sum",
            mean_s="mean",
            median_s="median",
            min_s="min",
            max_s="max",
        )
        .reset_index()
        .round(4)
    )
    return by_run, by_sev


def eval_score_by_severity(df_img: pd.DataFrame, gt_meta: dict) -> pd.DataFrame:
    """Compute acne score min, max, median, mean per run, variant, and levle0..levle3."""
    if df_img.empty:
        return pd.DataFrame()

    meta_df = pd.DataFrame(gt_meta.values())[["stem", "n_gt", "severity"]]
    m = df_img.merge(meta_df, on="stem", how="left", suffixes=("", "_gt"))
    m["severity"] = np.where(
        m["severity"].isin(SEVERITY_ORDER),
        m["severity"],
        m["severity_gt"],
    )
    m["score_num"] = pd.to_numeric(m["score"], errors="coerce")
    valid = m.dropna(subset=["score_num"]).copy()
    if valid.empty:
        return pd.DataFrame()

    sev_rank = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    valid["sev_order"] = valid["severity"].map(lambda x: sev_rank.get(x, 999))

    df_score = (
        valid.groupby(["run", "variant", "severity", "sev_order"], dropna=False)
        .agg(
            n_images=("score_num", "count"),
            min=("score_num", "min"),
            max=("score_num", "max"),
            median=("score_num", "median"),
            mean=("score_num", "mean"),
            gt_lesions_mean=("n_gt", "mean"),
            pred_dets_mean=("n_dets_raw", "mean"),
        )
        .reset_index()
        .sort_values(["run", "sev_order", "severity"])
        .drop(columns=["sev_order"])
        .round(4)
    )
    return df_score[["run", "variant", "severity", "n_images", "min", "max", "median", "mean", "gt_lesions_mean", "pred_dets_mean"]]


def build_comparative_table_no_other_lesions(
    gt_boxes: dict,
    v4_gt_boxes: dict,
    df_det: pd.DataFrame,
    df_time_run: pd.DataFrame,
    df_img: pd.DataFrame,
    conf_list: list[float],
    iou_5095: list[float],
    target_class: str = TARGET_CLASS,
) -> pd.DataFrame:
    """Overall comparison across runs (excluding other_lesion), no per-class breakdown."""
    if df_det.empty:
        return pd.DataFrame()

    score_summary = pd.DataFrame()
    if not df_img.empty:
        tmp = df_img.copy()
        tmp["score_num"] = pd.to_numeric(tmp["score"], errors="coerce")
        score_summary = (
            tmp.groupby(["run", "variant"], dropna=False)["score_num"]
            .agg(score_mean="mean", score_median="median")
            .reset_index()
        )

    time_cols = (
        df_time_run[["run", "variant", "mean_s"]]
        if not df_time_run.empty
        else pd.DataFrame(columns=["run", "variant", "mean_s"])
    )

    rows = []
    for run_name in sorted(df_det["run"].unique()):
        g_run = df_det[df_det["run"] == run_name]
        variant = g_run["variant"].iloc[0]
        is_v4 = run_name.lower().startswith("v4")

        if is_v4:
            gt_sub = {
                stem: [box for cname, box in items if cname not in EXCLUDED_COMP_CLASSES]
                for stem, items in v4_gt_boxes.items()
            }
            pred_sub = g_run[~g_run["class"].isin(EXCLUDED_COMP_CLASSES)]
            scope_label = "v4_classes_lesions_only"
        else:
            gt_sub = {
                stem: [box for cname, box in items if cname == target_class]
                for stem, items in gt_boxes.items()
            }
            pred_sub = g_run[g_run["class"] == target_class]
            scope_label = "v3_acne_only"

        n_gt_total = sum(len(v) for v in gt_sub.values())
        map50_val, map5095_val = compute_map_scores(pred_sub, gt_sub, n_gt_total, iou_5095)

        for conf_thr in conf_list:
            prf = compute_prf_metrics(pred_sub, gt_sub, n_gt_total, conf_thr, FIXED_IOU)
            rows.append({
                "scope": scope_label,
                "run": run_name,
                "variant": variant,
                "conf_thr": conf_thr,
                "mAP50": round(map50_val, 4),
                "mAP50_95": round(map5095_val, 4),
                **prf,
            })

    comp = pd.DataFrame(rows)
    if comp.empty:
        return comp
    comp = comp.merge(time_cols, on=["run", "variant"], how="left")
    if not score_summary.empty:
        comp = comp.merge(score_summary, on=["run", "variant"], how="left")
    cols = [
        "scope", "run", "variant", "conf_thr",
        "mAP50", "mAP50_95", "precision", "recall", "f1",
        "tp", "fp", "fn", "n_gt", "n_pred", "mean_s", "score_mean", "score_median",
    ]
    return comp[cols].round(4)



# 5. FORMATTING AND PLOT HELPERS

def format_class_label(cname: str) -> str:
    key = str(cname).lower()
    idx = CLASS_INDEX_ORDER.get(key)
    return f"{idx}: {key}" if idx is not None else key


def autoscale_y(ax, values, pad_ratio: float = 0.10) -> None:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    if np.isclose(vmin, vmax):
        span = max(abs(vmin) * 0.1, 0.05)
        ax.set_ylim(vmin - span, vmax + span)
    else:
        span = vmax - vmin
        ax.set_ylim(vmin - span * pad_ratio, vmax + span * (pad_ratio + 0.04))


def plot_f1_vs_conf(df_combined: pd.DataFrame, exclude_variant: str = "sahi") -> None:
    if df_combined.empty:
        return
    sub = df_combined[df_combined["variant"] != exclude_variant].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 4.6))
    sns.lineplot(
        data=sub.sort_values("conf_thr"),
        x="conf_thr",
        y="f1",
        hue="run",
        marker="o",
        ax=ax,
    )
    for _, g in sub.groupby("run"):
        for row in g.sort_values("conf_thr").itertuples(index=False):
            ax.annotate(
                f"{row.f1:.2f}",
                (row.conf_thr, row.f1),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=8,
            )
    ax.set_title("Zmiana miary F1 w funkcji progu ufności (dla IoU = 0.50)")
    ax.set_xlabel("Próg ufności detekcji")
    ax.set_ylabel("Wartość miary F1")
    ax.legend(title="Tryb detekcji")
    autoscale_y(ax, sub["f1"])
    plt.tight_layout()
    plt.show()


def plot_precision_recall_vs_conf(
    df_combined: pd.DataFrame,
    variants: list[str] | None = None,
) -> None:
    if df_combined.empty:
        return
    target_variants = variants or ["standard"]
    sub_pr = (
        df_combined[df_combined["variant"].isin(target_variants)]
        .sort_values("conf_thr")
        .copy()
    )
    if sub_pr.empty:
        return

    groups = list(sub_pr.groupby(["run", "variant"]))
    alphas = np.linspace(1.0, 0.45, len(groups)) if len(groups) > 1 else [1.0]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for ((run_name, var_name), g), alpha in zip(groups, alphas):
        suffix = f" ({var_name})" if len(target_variants) > 1 else ""
        ax.plot(
            g["conf_thr"],
            g["precision"],
            marker="o",
            linewidth=2,
            alpha=float(alpha),
            color=METRIC_PALETTE["precision"],
            linestyle="-",
            label=f"{run_name}{suffix} - precyzja",
        )
        ax.plot(
            g["conf_thr"],
            g["recall"],
            marker="o",
            linewidth=2,
            alpha=float(alpha),
            color=METRIC_PALETTE["recall"],
            linestyle="-",
            label=f"{run_name}{suffix} - czułość",
        )

    var_label = ", ".join(target_variants)
    ax.set_title(f"Porównanie precyzji i czułości w funkcji progu ufności ({var_label}, IoU = 0.50)")
    ax.set_xlabel("Próg ufności detekcji")
    ax.set_ylabel("Wartość metryki")
    ax.legend(title="Metryka", bbox_to_anchor=(1.02, 1), loc="upper left")
    autoscale_y(ax, np.concatenate([sub_pr["precision"].values, sub_pr["recall"].values]))
    plt.tight_layout()
    plt.show()


def plot_f1_and_delta(df_test: pd.DataFrame, df_diff: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(
        df_test["iou_thr"], df_test["v3_F1"],
        marker="o", linestyle="--", color=MODEL_PALETTE["v3.2 (acne)"], label="v3.2",
    )
    plt.plot(
        df_test["iou_thr"], df_test["v4_F1"],
        marker="s", linestyle="--", color=MODEL_PALETTE["v4.1 (bez other_lesion)"], label="v4.1 (bez other_lesion)",
    )
    plt.plot(
        df_test["iou_thr"], df_test["merged_F1"],
        marker="^", linewidth=2, color=MODEL_PALETTE["merged (prod)"], label="merged (prod)",
    )
    plt.xlabel("IoU Threshold")
    plt.ylabel("Global F1")
    plt.title("F1 Score: v3.2 vs v4.1 vs merged")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    df_long = df_diff.melt(
        id_vars="iou_thr",
        value_vars=["delta_P", "delta_R", "delta_F1"],
        var_name="metric",
        value_name="delta_vs_v3",
    )
    sns.lineplot(
        data=df_long, x="iou_thr", y="delta_vs_v3",
        hue="metric", marker="o", palette=METRIC_PALETTE,
    )
    plt.axhline(0.0, linestyle=":", color="black", linewidth=1)
    plt.xlabel("IoU Threshold")
    plt.ylabel("Delta (merged - v3.2)")
    plt.title("Merge Delta vs v3.2")
    plt.tight_layout()
    plt.show()


def plot_class_distribution(dataset_items: list[dict], title_extra: str = "") -> pd.DataFrame:
    class_counts = defaultdict(int)
    gt_counts = defaultdict(int)
    conf_sums = defaultdict(list)

    for item in dataset_items:
        for p in item["merged_preds"]:
            class_counts[p["class_name"]] += 1
            conf_sums[p["class_name"]].append(p["conf"])
        for g in item["gts"]:
            gt_counts[g["class_name"]] += 1

    df_cls = (
        pd.DataFrame({
            "class": list(class_counts.keys()),
            "count": list(class_counts.values()),
        })
        .assign(
            pct=lambda d: (d["count"] / d["count"].sum() * 100).round(1),
            mean_conf=lambda d: d["class"].map(
                lambda c: round(float(np.mean(conf_sums[c])), 3) if conf_sums[c] else np.nan
            ),
        )
        .assign(gt_count=lambda d: d["class"].map(lambda c: gt_counts.get(c, 0)))
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )

    total_dets = int(df_cls["count"].sum())
    total_gts = int(sum(gt_counts.values()))
    print(f"[KLASY] detekcje merged: {total_dets} | GT acne: {total_gts} | obrazy: {len(dataset_items)}")

    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(data=df_cls, x="class", y="count", color=BAR_COLOR_PRIMARY)
    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[
                f"{int(v.get_height())}\n({v.get_height() / total_dets * 100:.1f}%)"
                for v in container
            ],
            padding=3,
            fontsize=9,
        )
    ax.margins(y=0.18)
    plt.xticks(rotation=30)
    plt.xlabel("Klasa")
    plt.ylabel("Liczba detekcji")
    title = "Rozkład klas w detekcjach połączonych" + (f"\n{title_extra}" if title_extra else "")
    plt.title(title)
    plt.tight_layout()
    plt.show()
    return df_cls


def plot_ap50_pr_comparison(df_main: pd.DataFrame, title: str | None = None) -> None:
    plot_metrics = df_main.melt(
        id_vars="model",
        value_vars=["AP50", "Precision@0.5", "Recall@0.5"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(8.5, 4.2))
    ax = sns.barplot(
        data=plot_metrics,
        x="metric",
        y="value",
        hue="model",
        palette=MODEL_PALETTE,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    ax.set_ylim(0, 1.22)
    ax.legend(loc="upper left")
    plt.xlabel("Metric (IoU = 0.50)")
    plt.ylabel("Score")
    plt.title(title or "Acne Detection Comparison (IoU = 0.50): v3.2, merged, and v4.1")
    plt.tight_layout()
    plt.show()


def plot_metrics_by_metric_color(df_main: pd.DataFrame, title: str | None = None) -> None:
    plot_metrics = df_main.melt(
        id_vars="model",
        value_vars=["AP50", "Precision@0.5", "Recall@0.5"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(8.5, 4.2))
    ax = sns.barplot(
        data=plot_metrics,
        x="model",
        y="value",
        hue="metric",
        palette=METRIC_PALETTE,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    ax.set_ylim(0, 1.22)
    ax.legend(loc="upper left")
    plt.xlabel("Model")
    plt.ylabel("Score (IoU = 0.50)")
    plt.title(title or "AP50, Precision, and Recall by Model (IoU = 0.50)")
    plt.tight_layout()
    plt.show()