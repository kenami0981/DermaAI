from pathlib import Path
import cv2
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np


CLASS_NAME_TO_ID = {
    "acne": 0,
    "closed_comedo": 1,
    "nodule": 2,
    "open_comedo": 3,
    "papule": 4,
    "pustule": 5,
}

ID_TO_CLASS_NAME = {v: k for k, v in CLASS_NAME_TO_ID.items()}

# BGR colors per lesion class ID
CLASS_COLORS_BGR = {
    0: (30, 190, 30),    # acne
    1: (255, 190, 0),    # closed_comedo
    2: (0, 0, 220),      # nodule
    3: (240, 110, 0),    # open_comedo
    4: (215, 75, 175),   # papule
    5: (0, 210, 210),    # pustule
}

CLASS_WEIGHTS = {
    0: 1.0,   # generic acne class
    1: 0.4,   # closed_comedo
    2: 2.5,   # nodule
    3: 0.6,   # open_comedo
    4: 1.3,   # papule
    5: 1.8,   # pustule
}


def _resolve_class_info(det: dict) -> tuple[int, str]:
    cname_raw = str(det.get("class_name") or det.get("class") or "").strip().lower()
    cid_raw = det.get("class_id")

    if cid_raw is not None:
        try:
            cid = int(cid_raw)
        except (ValueError, TypeError):
            cid = CLASS_NAME_TO_ID.get(cname_raw, -1)
    else:
        cid = CLASS_NAME_TO_ID.get(cname_raw, -1)

    if cname_raw == "acne" or cid == 99:
        cid = 0

    label = cname_raw or ID_TO_CLASS_NAME.get(cid) or (str(cid) if cid >= 0 else "unknown")
    return cid, label


def save_class_legend_tmp(
    detections: list[dict] | None = None,
    tmp_dir: Path | None = None,
    only_present: bool = False,
) -> Path:
    """Render class color legend with per-class detection counts to a temporary PNG file."""
    target_dir = Path(tmp_dir) if tmp_dir is not None else Path.cwd() / "tmp"
    target_dir.mkdir(parents=True, exist_ok=True)

    counts_by_cid: dict[int, int] = {}
    if detections:
        for det in detections:
            bbox = det.get("bbox") or []
            if len(bbox) < 4:
                continue
            cid, _ = _resolve_class_info(det)
            if cid >= 0:
                counts_by_cid[cid] = counts_by_cid.get(cid, 0) + 1

    if only_present:
        present_ids = sorted(cid for cid, cnt in counts_by_cid.items() if cnt > 0 and cid in CLASS_COLORS_BGR)
        class_ids = present_ids if present_ids else sorted(CLASS_COLORS_BGR.keys())
    else:
        class_ids = sorted(CLASS_COLORS_BGR.keys())

    handles = []
    for cid in class_ids:
        b, g, r = CLASS_COLORS_BGR[cid]
        rgb = (r / 255.0, g / 255.0, b / 255.0)
        cname = ID_TO_CLASS_NAME.get(cid, str(cid))
        cnt = counts_by_cid.get(cid, 0)
        handles.append(Patch(facecolor=rgb, edgecolor=rgb, label=f"{cid}: {cname} ({cnt})"))

    fig, ax = plt.subplots(figsize=(4.2, max(1.6, 0.42 * len(handles) + 0.6)))
    ax.axis("off")
    ax.legend(
        handles=handles,
        loc="center left",
        frameon=True,
        title="Klasy zmian skórnych",
    )
    plt.tight_layout()

    legend_path = target_dir / "nasi_class_legend.png"
    fig.savefig(legend_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return legend_path


def draw_detections(
    image: np.ndarray,
    detections: list[dict],
    bbox_format: str = "xywh",
    show_conf: bool = False,
    legend: bool = False,
    legend_tmp_dir: Path | None = None,
    legend_only_present: bool = False,
) -> np.ndarray | tuple[np.ndarray, Path]:
    """Draw colored bounding boxes and compact class ID labels onto an image."""
    canvas = image.copy()
    h_img, w_img = canvas.shape[:2]

    base_dim = max(h_img, w_img)
    thickness = max(round(base_dim / 600), 1)
    font_scale = max(min(base_dim / 2200.0, 0.9), 0.35)
    text_thickness = max(round(thickness * 0.75), 1)

    for det in detections:
        bbox = det.get("bbox") or []
        if len(bbox) < 4:
            continue

        if bbox_format == "xywh":
            cx, cy, w, h = [float(v) for v in bbox[:4]]
            x1, y1 = cx - w / 2.0, cy - h / 2.0
            x2, y2 = cx + w / 2.0, cy + h / 2.0
        else:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]

        pt1 = (int(round(x1)), int(round(y1)))
        pt2 = (int(round(x2)), int(round(y2)))

        cid, class_label = _resolve_class_info(det)
        color = CLASS_COLORS_BGR.get(cid, (0, 200, 0))

        cv2.rectangle(canvas, pt1, pt2, color, thickness)

        id_text = str(cid) if cid >= 0 else class_label
        if show_conf:
            conf = float(det.get("confidence", det.get("conf", 0.0)) or 0.0)
            label = f"{id_text} {conf:.2f}"
        else:
            label = id_text

        (_, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
        text_x = max(min(pt1[0], w_img - 4), 0)
        min_y = th + baseline + 3
        text_y = pt1[1] - 4 if pt1[1] - 4 >= min_y else min(pt2[1] + th + 4, h_img - 2)
        text_y = max(text_y, min_y)

        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            text_thickness,
            cv2.LINE_AA,
        )

    if legend:
        legend_path = save_class_legend_tmp(
            detections=detections,
            tmp_dir=legend_tmp_dir,
            only_present=legend_only_present,
        )
        return canvas, legend_path

    return canvas


def save_drawn_detections(
    image_path: Path,
    output_path: Path,
    detections: list[dict],
    bbox_format: str = "xywh",
    show_conf: bool = False,
    legend: bool = False,
    legend_tmp_dir: Path | None = None,
    legend_only_present: bool = False,
) -> Path | tuple[Path, Path]:
    """Load an original image, draw detections, and save to output_path."""
    img_org = cv2.imread(str(image_path))
    if img_org is None:
        raise FileNotFoundError(f"Could not read image for drawing: {image_path}")

    drawn = draw_detections(
        img_org,
        detections,
        bbox_format=bbox_format,
        show_conf=show_conf,
        legend=legend,
        legend_tmp_dir=legend_tmp_dir,
        legend_only_present=legend_only_present,
    )
    if legend:
        rendered, legend_path = drawn
    else:
        rendered, legend_path = drawn, None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), rendered)

    if legend and legend_path is not None:
        return output_path, legend_path

    return output_path


def calculate_score(
    detections: list[dict],
    image_shape: tuple[int, int] | tuple[int, int, int] | None = None,
    face_area: float | None = None,
    max_count: int = 60,
    bbox_format: str = "xywh",
) -> float:
    """
    Calculate Normalized Acne Severity Index (NASI) in [0, 1].
    """
    if not detections:
        return 0.0

    # Resolve reference surface area from image_shape add face_area in the future 
    if face_area is None:
        if image_shape is None or len(image_shape) < 2:
            raise ValueError("Provide either image_shape or face_area to calculate_score.")
        h_img, w_img = image_shape[:2]
        face_area = float(h_img * w_img)

    if face_area <= 0:
        return 0.0

    conf_weights = []
    areas = []
    weighted_counts = 0.0
    weighted_areas = []

    for det in detections:
        cid, _ = _resolve_class_info(det)
        weight = CLASS_WEIGHTS.get(cid, 0.0)
        if weight == 0.0:
            continue

        bbox = det.get("bbox") or []
        if len(bbox) < 4:
            continue

        if bbox_format == "xywh":
            _, _, w, h = [float(v) for v in bbox[:4]]
            area = max(0.0, w) * max(0.0, h)
        else:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

        # Weight lesion contribution by sqrt(confidence) and relative area
        conf = float(np.clip(det.get("confidence", det.get("conf", 0.0)) or 0.0, 0.0, 1.0))
        conf_w = float(np.sqrt(conf))
        rel_area = area / face_area

        conf_weights.append(conf_w)
        areas.append(rel_area)
        weighted_counts += weight * conf_w
        weighted_areas.append(rel_area * conf_w)

    if not conf_weights:
        return 0.0

    conf_w_arr = np.asarray(conf_weights, dtype=np.float64)
    area_arr = np.asarray(areas, dtype=np.float64)
    w_area_arr = np.asarray(weighted_areas, dtype=np.float64)

    # Logarithmic count component normalized against max_count
    count_score = np.log1p(weighted_counts) / np.log1p(max_count)

    # Area-share and confidence-weighted lesion size component
    size_root = area_arr ** 0.5
    area_sum = float(np.sum(area_arr))
    if area_sum > 0.0:
        size_weights = (area_arr / area_sum) * conf_w_arr
        if float(np.sum(size_weights)) > 0.0:
            mean_size = float(np.average(size_root, weights=size_weights))
        else:
            mean_size = float(np.average(size_root, weights=area_arr / area_sum))
    else:
        mean_size = 0.0
    size_score = np.clip(mean_size * 15.0, 0.0, 1.0)

    # Confidence-weighted total coverage component saturated at 0.06
    density_score = np.clip(w_area_arr.sum() / 0.06, 0.0, 1.0)

    # Combine the three main components without a standalone confidence term
    nasi = (0.50 * count_score + 0.20 * size_score + 0.30 * density_score)

    return round(float(np.clip(nasi, 0.0, 1.0)), 3)