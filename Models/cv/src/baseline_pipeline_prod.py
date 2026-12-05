"""
Classical computer-vision pipeline for facial acne lesion detection and redness analysis:

1. Face detection and cropping via MediaPipe Face Landmarker.
2. Skin segmentation combining HSV and YCrCb color masks with face landmarks.
3. Optional detail enhancement via bilateral filtering and CLAHE on CIELAB `L` 
   and `a` channels.
4. Canonical redness map (`0-255`, uint8) from bilateral-filtered CIELAB `a` 
   above median skin tone, clipped and normalized.
5. Base candidate mask using percentile or fixed thresholding, Sobel edge-gated 
   weak pixels, and area bounds.
6. Candidate scoring (intensity, circularity, size) and watershed splitting into 
   boxes (`x, y, w, h`) or redness zones.

Save if save_outputs=True
<ROOT>/Models/cv/runs/run_<YYYYMMDD_HHMMSS>
"""


import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# 1. PATHS
def find_project_root() -> Path:
    """Locate the project root containing Models or images directories."""
    try:
        here = Path(__file__).resolve()
    except NameError:                       # notebook / REPL
        return Path.cwd()
    for parent in here.parents:
        if (parent / "Models").is_dir() or (parent / "images").is_dir():
            return parent
    return here.parents[3] if len(here.parents) > 3 else Path.cwd()


ROOT = find_project_root()
print(f"[init] Project root: {ROOT}")

DEFAULT_IMAGE = ROOT / "images" / "levle1_271.jpg"
RUN_DIR = (ROOT / "Models" / "cv" / "runs"
           / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
RUN_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path: Path):
    """Load a BGR image from disk or raise FileNotFoundError with candidates."""
    if not path.is_file():
        candidates = [
            DEFAULT_IMAGE,
            ROOT / "images" / path.name,
            Path.cwd() / path.name,
        ]
        msg = [f"Image not found: {path}\nCandidates:"]
        for c in candidates:
            msg.append(f"  [{'OK ' if c.is_file() else '-- '}] {c}")
        raise FileNotFoundError("\n".join(msg))
    return cv2.imread(str(path))



# 2. CONFIGURATION
@dataclass
class PipelineConfig:
    """Hyperparameters and runtime flags for the acne detection pipeline."""

    # input / models 
    image_path: Path = DEFAULT_IMAGE
    model_path: Path = ROOT / "face_landmarker.task"

    # fixed working size 
    working_diagonal: float = 1414.0
    resize_tolerance: float = 0.05 

    # face cropping (MediaPipe)
    top_head_expansion: float = 0.30
    chin_padding: float = 0.10
    side_padding: float = 0.08
    target_aspect_ratio: float = 0.75

    # skin segmentation (HSV + YCrCb)
    skin_h_min: int = 0
    skin_h_max: int = 30
    skin_s_min: int = 15
    skin_cr_min: int = 130
    skin_cr_max: int = 190
    skin_cb_min: int = 70
    skin_cb_max: int = 140
    largest_skin_component_only: bool = True

    #skin segmentation
    use_face_polygon: bool = True 
    face_polygon_dilate_px: int = 15
    min_skin_pixels: int = 5000

    # redness map 
    outlier_percentile: float = 98.0 # outlier clipping percentile

    # base mask 
    base_mask_mode: str = "percentile" # "percentile" | "fixed"
    base_mask_percentile: float = 90.0
    base_threshold_floor: float = 90.0
    fixed_red_threshold: int = 170
    yellow_relative_threshold: float = 0.70
    sobel_contrast_threshold: int = 35
    close_kernel_frac: float = 0.001 
    close_iterations: int = 1

    # size limits
    max_area_frac: float = 0.005
    min_area_frac: float = 0.000001

    # scoring
    ideal_radius_frac: float = 0.0035
    strong_red_intensity: float = 0.65
    strong_red_min_conf: float = 0.85
    w_intensity: float = 0.70
    w_circularity: float = 0.20
    w_size: float = 0.10

    # bounding boxes 
    core_intensity_frac: float = 0.75 
    core_min_area_px: int = 25 
    max_box_side_frac: float = 0.30 
    peak_min_radius: float = 3.0 
    box_pad_px: int = 4 
    min_confidence_draw: float = 0.25

    # zones 
    red_zone_threshold: int = 170
    orange_zone_threshold: int = 145
    yellow_zone_threshold: int = 95
    yellow_dominance_limit: float = 50.0
    orange_dominance_limit: float = 40.0

    # modes
    annotation_mode: str = "zones" # "boxes" | "contours" | "zones"
    use_enhancement: bool = True
    clahe_clip_l: float = 1.2
    clahe_clip_a: float = 1.1
    clahe_grid: tuple = (8, 8)
    show_intermediate: bool = True
    verbose: bool = True
    save_outputs: bool = True

    color_zone_margin_px: int = 30 
    color_coverage_limit: float = 0.85 

# 3. UTILS
def image_diagonal(img):
    """Return the pixel diagonal length of an image."""
    h, w = img.shape[:2]
    return float(np.hypot(h, w))

def oddify(v):
    """Return the nearest odd integer greater than or equal to 3."""
    return max(3, int(v) | 1)

def show_image(img, title="Image", mask=None):
    """Display a grayscale or BGR image optionally masked with matplotlib."""
    if img is None:
        return
    if mask is not None:
        img = cv2.bitwise_and(img, img, mask=mask)
    plt.figure(figsize=(3.5, 3.5), dpi=300)
    if img.ndim == 2:
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=9, fontweight="light")
    plt.axis("off")
    plt.show()

def resize_to_working(image, cfg):
    """Scale crop so its diagonal equals working_diagonal.
    Returns (resized_image, scale); original coords = working / scale."""
    diag = image_diagonal(image)
    if abs(diag - cfg.working_diagonal) / cfg.working_diagonal < cfg.resize_tolerance:
        return image, 1.0
    s = cfg.working_diagonal / diag
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (int(round(w * s)), int(round(h * s))),
                      interpolation=interp), s


def keep_largest_component(mask):
    """Keep the largest connected component and fill interior holes."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 2:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.where(labels == largest, 255, 0).astype(np.uint8)
    ff = out.copy()
    flood = np.zeros((out.shape[0] + 2, out.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, flood, (0, 0), 255)
    return cv2.bitwise_or(out, cv2.bitwise_not(ff))


def heatmap_visualization(redness_map):
    """Apply JET colormap strictly for preview or saving."""
    return cv2.applyColorMap(redness_map, cv2.COLORMAP_JET)



# 4. FACE CROPPING (MediaPipe)
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

LIPS = [61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,
        14,87,178,88,95,185,40,39,37,0,267,269,270,409,415,310,311,
        312,13,82,81,42,183,78]
LEFT_EYE  = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
RIGHT_EYE = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]


def crop_face_with_mediapipe(image, model_path, cfg):
    """Detect face landmarks with MediaPipe and return cropped face, viz, and landmarks."""
    h, w, _ = image.shape
    if not model_path.exists():
        print(f"[crop] WARNING: brak modelu {model_path} - cały obraz.")
        return image, image.copy(), None

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(
        image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        print("[crop] Brak twarzy - cały obraz.")
        return image, image.copy(), None

    landmarks = result.face_landmarks[0]

    # Draw face oval overlay for visual inspection
    viz = image.copy()
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    n = len(FACE_OVAL_INDICES)
    for i in range(n):
        cv2.line(viz, pts[FACE_OVAL_INDICES[i]],
                 pts[FACE_OVAL_INDICES[(i + 1) % n]], (0, 255, 255), 2)

    # Expand bounding box with asymmetric vertical padding
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    face_w, face_h = max(xs) - min(xs), max(ys) - min(ys)

    cx1 = min(xs) - face_w * cfg.side_padding
    cx2 = max(xs) + face_w * cfg.side_padding
    cy1 = min(ys) - face_h * cfg.top_head_expansion
    cy2 = max(ys) + face_h * cfg.chin_padding

    cw, ch = cx2 - cx1, cy2 - cy1
    if cw / ch < cfg.target_aspect_ratio:
        diff = ch * cfg.target_aspect_ratio - cw
        cx1 -= diff / 2; cx2 += diff / 2
    else:
        diff = cw / cfg.target_aspect_ratio - ch
        cy1 -= diff * 0.7; cy2 += diff * 0.3

    x1, y1 = int(max(0, cx1)), int(max(0, cy1))
    x2, y2 = int(min(w, cx2)), int(min(h, cy2))
    return image[y1:y2, x1:x2], viz, landmarks 



# 5. SKIN MASK
def create_face_region(shape, landmarks, cfg):
    """Build dilated convex hull of all landmarks minus eyes and mouth."""
    h, w = shape[:2]
    if landmarks is None:
        return None

    pts = np.array([(int(lm.x * w), int(lm.y * h)) for lm in landmarks],
                   dtype=np.int32)

    hull = cv2.convexHull(pts)

    region = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(region, [hull], 255)

    k = oddify(cfg.face_polygon_dilate_px)
    region = cv2.dilate(region, np.ones((k, k), np.uint8))

    # Cut out mouth and eyes after dilation
    for hole_idx in (LIPS, LEFT_EYE, RIGHT_EYE):
        cv2.fillPoly(region, [cv2.convexHull(pts[hole_idx])], 0)
    return region

def create_holes_mask(shape, landmarks):
    """Build a binary mask of eyes and mouth (255 = exclude)."""
    h, w = shape[:2]
    if landmarks is None:
        return None
    pts = np.array([(int(lm.x * w), int(lm.y * h)) for lm in landmarks],
                   dtype=np.int32)
    holes = np.zeros((h, w), dtype=np.uint8)
    for hole_idx in (LIPS, LEFT_EYE, RIGHT_EYE):
        cv2.fillPoly(holes, [cv2.convexHull(pts[hole_idx])], 255)
    return holes

def create_color_skin_mask(image, cfg):
    """Raw color-based skin mask (HSV union YCrCb + morphology)
    without face polygon, hole removal, or largest-component filtering."""
    diag = image_diagonal(image)
    k_close = oddify(diag * 0.003)
    k_open = oddify(diag * 0.0015)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(
        hsv,
        np.array([cfg.skin_h_min, cfg.skin_s_min, 40]),
        np.array([cfg.skin_h_max, 255, 255]))

    _, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))
    ycrcb_mask = cv2.bitwise_and(
        cv2.inRange(cr, cfg.skin_cr_min, cfg.skin_cr_max),
        cv2.inRange(cb, cfg.skin_cb_min, cfg.skin_cb_max))

    skin = cv2.bitwise_or(hsv_mask, ycrcb_mask)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE,
                            np.ones((k_close, k_close), np.uint8), iterations=2)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN,
                            np.ones((k_open, k_open), np.uint8), iterations=1)
    return skin

def create_skin_mask(image, cfg, face_region=None, holes_mask=None):
    """Combine color skin mask and face region via OR, then remove eyes and mouth."""
    skin = create_color_skin_mask(image, cfg)

    # Combine color mask and face region using logical OR.
    if face_region is not None:
        mask = cv2.bitwise_or(skin, face_region)
    else:
        mask = skin

    # Not working - to be fixed in the future 
    # if holes_mask is not None:
    #     mask[holes_mask > 0] = 0

    return mask


def filter_components_by_region(mask, face_region, min_overlap=0.3):
    """Keep skin mask components whose overlap with face_region meets min_overlap."""
    if face_region is None:
        return mask
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        comp = (labels == i)
        overlap = np.sum(comp & (face_region > 0))
        if overlap / max(1, np.sum(comp)) >= min_overlap:
            out[comp] = 255
    return out

# 6. REDNESS MAP 
def create_acne_heatmap(image, skin_mask, cfg):
    """Return a single-channel 0-255 uint8 redness map, zero outside skin.
    JET is applied separately for visualization only."""
    diag = image_diagonal(image)
    scale = diag / cfg.working_diagonal

    _, a_ch, _ = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    a_dn = cv2.bilateralFilter(a_ch, d=oddify(9 * scale),
                               sigmaColor=75, sigmaSpace=75)

    skin_px = a_dn[skin_mask > 0]
    if len(skin_px) == 0:
        print("[heatmap] Pusta maska skóry.")
        return np.zeros(image.shape[:2], dtype=np.uint8)

    diff = np.maximum(0, a_dn.astype(np.float32) - np.median(skin_px))
    diff[skin_mask == 0] = 0

    nz = diff[diff > 0]
    if len(nz) == 0:
        return np.zeros(image.shape[:2], dtype=np.uint8)

    diff = np.clip(diff, 0, np.percentile(nz, cfg.outlier_percentile))
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    norm = cv2.GaussianBlur(norm, (oddify(15 * scale), oddify(15 * scale)), 0)
    norm[skin_mask == 0] = 0
    return norm



# 7. ENHANCMENT (CLAHE)
def enhance_details(img, cfg):
    """Denoise with bilateral filter and apply CLAHE to LAB luminance and a-channel."""
    den = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    l, a, b = cv2.split(cv2.cvtColor(den, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(cfg.clahe_clip_l, cfg.clahe_grid).apply(l)
    a = cv2.medianBlur(cv2.createCLAHE(cfg.clahe_clip_a,
                                       cfg.clahe_grid).apply(a), 5)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

# 8. BASE MASK
def create_base_mask(redness_map, skin_mask, cfg):
    """Threshold redness and edge gradients within skin_mask, filtered by area."""
    gray = redness_map
    skin_px = gray[skin_mask > 0]
    if len(skin_px) == 0:
        return np.zeros_like(gray)

    if cfg.base_mask_mode == "percentile":
        thr = float(np.percentile(skin_px, cfg.base_mask_percentile))
        thr = max(thr, cfg.base_threshold_floor)     # enforce threshold floor
    else:
        thr = float(cfg.fixed_red_threshold)

    _, strong = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)

    # Small closing kernel to merge nearby foci without over-connecting
    k = oddify(image_diagonal(gray) * cfg.close_kernel_frac)
    strong = cv2.morphologyEx(strong, cv2.MORPH_CLOSE,
                              np.ones((k, k), np.uint8),
                              iterations=cfg.close_iterations)

    # Include weaker candidates only where Sobel gradient indicates sharp edges
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.normalize(cv2.magnitude(sx, sy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edges = cv2.threshold(grad, cfg.sobel_contrast_threshold, 255, cv2.THRESH_BINARY)
    _, weak = cv2.threshold(gray, thr * cfg.yellow_relative_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(cv2.bitwise_or(strong, cv2.bitwise_and(weak, edges)), skin_mask)

    # Apply area bounds to ALL contours, including strongly red regions
    h, w = mask.shape
    min_a = max(2, int(h * w * cfg.min_area_frac))
    max_a = h * w * cfg.max_area_frac

    out = np.zeros_like(mask)
    for cnt, _ in [(c, 0) for c in cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]:
        a = cv2.contourArea(cnt)
        if min_a <= a <= max_a:
            cv2.drawContours(out, [cnt], -1, 255, -1)
    return out

# 9. OBJECTS + SCORING

def extract_and_score_objects(mask, redness_map, cfg):
    """Extract lesion contours from mask and compute confidence scores."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    total = h * w
    ideal_r = image_diagonal(mask) * cfg.ideal_radius_frac

    objects = []
    for obj_id, cnt in enumerate(contours, start=1):
        area = cv2.contourArea(cnt)
        perim = cv2.arcLength(cnt, True)
        if area <= 0 or perim == 0:
            continue

        probe = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(probe, [cnt], -1, 255, -1)
        px = redness_map[probe > 0]
        if len(px) == 0:
            continue

        intensity = float(np.max(px)) / 255.0
        circ = min(1.0, max(0.0, 4 * np.pi * area / perim ** 2))
        (_, _), radius = cv2.minEnclosingCircle(cnt)
        size_fit = max(0.0, 1.0 - abs(radius - ideal_r) / (ideal_r * 2.0))

        conf = (cfg.w_intensity * intensity ** 2
                + cfg.w_circularity * circ + cfg.w_size * size_fit)
        if intensity >= cfg.strong_red_intensity:
            conf = max(cfg.strong_red_min_conf, conf)

        x, y, bw, bh = cv2.boundingRect(cnt)
        objects.append({
            "id": obj_id,
            "contour": cnt,
            "confidence": float(conf),
            "raw_intensity": float(min(1.0, intensity)),
            "circularity_score": float(circ),
            "size_score": float(size_fit),
            "box": (x, y, bw, bh),# full contour box (for metrics)
        })
    return objects


def print_debug_table(objects, title, verbose=True):
    """Print a formatted summary table of scored candidate objects."""
    if not verbose:
        return
    if not objects:
        print(f"\n{title} -\nBrak detekcji.")
        return
    df = pd.DataFrame([{
        "ID": o["id"],
        "Confidence": round(o["confidence"], 3),
        "Raw Intensity": round(o["raw_intensity"], 3),
        "Circularity": round(o["circularity_score"], 3),
        "Size Score": round(o["size_score"], 3),
    } for o in objects])
    print(f"\n{title} -\n{df.to_string(index=False)}")

# 10. BOUNDING BOXES 

def split_core_blob(core, redness_map, cfg):
    """Split a merged core blob spanning multiple lesions into sub-masks.
    Uses distance-transform local maxima as markers and watershed on the
    redness map. Small blobs pass through unsplit."""
    diag = image_diagonal(core)
    xs, ys = np.where(core > 0)
    if len(xs) == 0 or max(xs.max() - xs.min(),
                           ys.max() - ys.min()) <= diag * cfg.max_box_side_frac:
        return [core]

    dist = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    k = oddify(cfg.peak_min_radius * 2)
    peaks = ((dist >= cv2.dilate(dist, np.ones((k, k), np.uint8)) - 0.5)
             & (dist >= cfg.peak_min_radius)).astype(np.uint8)
    num, markers = cv2.connectedComponents(peaks)
    if num <= 2:
        return [core]

    bgr = cv2.cvtColor(redness_map, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(bgr, markers.copy())
    return [(markers == i).astype(np.uint8) * 255 for i in range(1, num)
            if cv2.countNonZero(markers == i) > 0]


def draw_scored_boxes(image, objects, redness_map, cfg):
    """Draw tight bounding boxes around each lesion core and return count."""
    result = image.copy()
    h, w = image.shape[:2]
    th = max(1, int(image_diagonal(image) * 0.0008))
    count = 0

    for obj in objects:
        if obj["confidence"] < cfg.min_confidence_draw:
            continue
        conf = obj["confidence"]

        # Core = contour pixels close to the object's peak intensity
        core_level = cfg.core_intensity_frac * obj["raw_intensity"] * 255.0
        probe = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(probe, [obj["contour"]], -1, 255, -1)
        core = ((probe > 0) & (redness_map >= core_level)).astype(np.uint8) * 255

        for sub in split_core_blob(core, redness_map, cfg):
            num, _, stats, _ = cv2.connectedComponentsWithStats(sub, 8)
            for i in range(1, num):
                if stats[i, cv2.CC_STAT_AREA] < cfg.core_min_area_px:
                    continue
                x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
                bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                x1, y1 = max(0, x - cfg.box_pad_px), max(0, y - cfg.box_pad_px)
                x2, y2 = min(w, x + bw + cfg.box_pad_px), \
                         min(h, y + bh + cfg.box_pad_px)

                color = (0, int(255 * (1 - conf)), int(255 * conf))
                cv2.rectangle(result, (x1, y1), (x2, y2), color, th, cv2.LINE_AA)
                cv2.putText(result, f"{obj['id']} ({conf:.2f})",
                            (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
                count += 1
    return result, count


def draw_lesion_contours(image, objects, cfg):
    """Draw scored lesion contours onto image and return drawn count."""
    result = image.copy()
    th = max(1, int(image_diagonal(image) * 0.001))
    n = 0
    for obj in objects:
        if obj["confidence"] < cfg.min_confidence_draw:
            continue
        conf = obj["confidence"]
        cv2.drawContours(result, [obj["contour"]], -1, 
                         (0, int(255 * (1 - conf)), int(255 * conf)), th, cv2.LINE_AA)
        n += 1
    return result, n

# 11. ZONES
def show_zone_colorbar(cfg):
    """Plot the 0-255 redness colorbar annotated with zone thresholds."""
    grad = np.linspace(0, 255, 500, dtype=np.uint8).reshape(1, -1)
    jet = cv2.cvtColor(cv2.applyColorMap(grad, cv2.COLORMAP_JET),
                       cv2.COLOR_BGR2RGB)
    r, o, y = (cfg.red_zone_threshold, cfg.orange_zone_threshold,
               cfg.yellow_zone_threshold)
    fig, ax = plt.subplots(figsize=(8, 2.5), dpi=300)
    ax.imshow(jet, aspect="auto", extent=[0, 255, 0, 1])
    ax.set_title("Strefy intensywności (prawdziwa skala 0-255)",
                 fontsize=10, fontweight="bold")
    ax.set_yticks([])
    ax.set_xlabel("Czerwoność względna (0 = ton skóry, 255 = maksimum)",
                  fontsize=9)
    for xpos, ypos, label, tc, bc in [
        (r, 0.8, f"Czerwona (>= {r})", "white", "darkred"),
        (o, 0.5, f"Pomarańczowa ({o}-{r})", "black", "orange"),
        (y, 0.2, f"Żółta ({y}-{o})", "black", "yellow"),
    ]:
        ax.axvline(x=xpos, color="white", ls="--", lw=1.5)
        ax.text(xpos + 2, ypos, label, color=tc, fontsize=7,
                fontweight="bold", bbox=dict(facecolor=bc, alpha=0.7))
    plt.tight_layout()
    plt.show()

def analyze_zones_and_draw(image, redness_map, skin_mask, cfg):
    """Compute redness zone percentages, suppress dominant lower zones, and draw contours."""
    gray = redness_map
    skin_px = gray[skin_mask > 0]
    total = len(skin_px)
    if total == 0:
        return image.copy(), {}
    pct = lambda n: n / total * 100.0  # noqa: E731

    zones = {
        "Czerwona (Zapalna)": dict(
            mask=cv2.bitwise_and(
                (gray >= cfg.red_zone_threshold).astype(np.uint8) * 255,
                skin_mask),
            color=(0, 0, 255), conf=0.95,
            pct=pct(np.sum(skin_px >= cfg.red_zone_threshold)), active=True),
        "Pomarańczowa": dict(
            mask=cv2.bitwise_and(((gray >= cfg.orange_zone_threshold)
                                  & (gray < cfg.red_zone_threshold))
                                 .astype(np.uint8) * 255, skin_mask),
            color=(0, 165, 255), conf=0.70,
            pct=pct(np.sum((skin_px >= cfg.orange_zone_threshold)
                           & (skin_px < cfg.red_zone_threshold))),
            active=None),   # evaluated below via dominance limit
        "Żółta": dict(
            mask=cv2.bitwise_and(((gray >= cfg.yellow_zone_threshold)
                                  & (gray < cfg.orange_zone_threshold))
                                 .astype(np.uint8) * 255, skin_mask),
            color=(0, 255, 255), conf=0.35,
            pct=pct(np.sum((skin_px >= cfg.yellow_zone_threshold)
                           & (skin_px < cfg.orange_zone_threshold))),
            active=None),
    }
    zones["Pomarańczowa"]["active"] = (
        zones["Pomarańczowa"]["pct"] < cfg.orange_dominance_limit)
    zones["Żółta"]["active"] = (
        zones["Żółta"]["pct"] < cfg.yellow_dominance_limit)
    if not zones["Żółta"]["active"]:
        zones["Żółta"]["conf"] = 0.0

    result = image.copy()
    th = max(1, int(image_diagonal(image) * 0.0008))
    for data in zones.values():
        if not data["active"] or data["conf"] == 0.0:
            continue
        cnts, _ = cv2.findContours(data["mask"], cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) > 2:
                cv2.drawContours(result, [c], -1, data["color"], th,
                                 cv2.LINE_AA)
    return result, zones


def print_zone_report(zones, verbose=True):
    """Print zone coverage percentages, confidence values, and active states."""
    if not verbose or not zones:
        return
    print("\n--- RAPORT STREF ---")
    for name, d in zones.items():
        status = ("aktywna" if d["active"] and d["conf"] > 0
                  else "wytłumiona / neutralna")
        print(f"{name:<24} | {d['pct']:5.2f}% | conf {d['conf']:<4} | {status}")

# 12. PIPELINE

def run_pipeline(cfg):
    """Run the end-to-end acne detection workflow and return outputs dict."""
    image = load_image(cfg.image_path)

    # 1. face cropping + working size normalization
    cropped, viz, landmarks = crop_face_with_mediapipe(image, cfg.model_path, cfg)
    cropped, scale = resize_to_working(cropped, cfg)
    print(f"[resize] scale={scale:.3f}, diag={image_diagonal(cropped):.0f}px")
    if cfg.show_intermediate:
        show_image(viz, "MediaPipe")
        show_image(cropped, "Crop (rozmiar roboczy)")

    # 2. skin mask
    skin_mask = create_skin_mask(cropped, cfg, face_region=
                                 create_face_region(cropped.shape, landmarks, cfg))
    if cfg.show_intermediate:
        show_image(skin_mask, "Maska skóry")

    # 3. optional CLAHE enhancement
    if cfg.use_enhancement:
        src = enhance_details(cropped, cfg)
        skin = create_skin_mask(src, cfg)
        if cfg.show_intermediate:
            show_image(src, "Enhanced")
    else:
        src, skin = cropped, skin_mask

    # 4. redness map
    redness = create_acne_heatmap(src, skin, cfg)
    if cfg.show_intermediate:
        show_image(heatmap_visualization(redness), "Heatmapa (JET - podgląd)")
        show_image(redness, "Mapa czerwoności (0-255)")

    # 5. base mask
    base = create_base_mask(redness, skin, cfg)
    if cfg.show_intermediate:
        show_image(base, "Maska bazowa", mask=skin)

    # 6. objects + scoring
    objects = extract_and_score_objects(base, redness, cfg)
    print_debug_table(objects, f"Detekcje ({cfg.base_mask_mode})",
                      cfg.verbose)

    # 7. annotations
    zones = None
    if cfg.annotation_mode == "boxes":
        final, count = draw_scored_boxes(cropped, objects, redness, cfg)
        print(f"Ramki: {count}")
        show_image(final, "Wynik (boxes)")
    elif cfg.annotation_mode == "contours":
        final, count = draw_lesion_contours(cropped, objects, cfg)
        print(f"Kontury: {count}")
        show_image(final, "Wynik (contours)")
    elif cfg.annotation_mode == "zones":
        show_zone_colorbar(cfg)
        final, zones = analyze_zones_and_draw(cropped, redness, skin, cfg)
        show_image(final, "Overlay stref")
        print_zone_report(zones, cfg.verbose)
    else:
        raise ValueError(f"Nieznany annotation_mode: {cfg.annotation_mode}")

    # 8. save outputs
    if cfg.save_outputs:
        cv2.imwrite(str(RUN_DIR / "result.jpg"), final)
        cv2.imwrite(str(RUN_DIR / "mask.jpg"), base)
        cv2.imwrite(str(RUN_DIR / "heatmap.jpg"),
                    heatmap_visualization(redness))
        if cfg.use_enhancement:
            cv2.imwrite(str(RUN_DIR / "enhanced.jpg"), src)
        print(f"[save] {RUN_DIR}")

    return {"objects": objects, "zones": zones, "redness_map": redness,
            "base_mask": base, "working_scale": scale}


# 13. ENTRYPOINT
if __name__ == "__main__":
    image_arg = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_IMAGE)
    cfg = PipelineConfig(
        image_path=Path(image_arg),
        base_mask_mode="percentile",
        use_enhancement=True,
        annotation_mode="zones",       # "boxes" | "contours" | "zones"
    )
    run_pipeline(cfg)
