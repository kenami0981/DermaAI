"""
Regiony twarzy z MediaPipe Face Landmarker (478 punktów) do analizy trądziku.

Model: models/face_landmarker.task (pobierany automatycznie, jeśli go brakuje).

Użycie:
    python face_regions.py zdjecie1.jpg zdjecie2.jpg --out wyniki/
"""
import argparse
import shutil
import tempfile
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------- indeksy ---
# "Lewy"/"prawy" = strona NA OBRAZIE (lewa połowa zdjęcia = prawa strona osoby).
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
        379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109]

BROW_L = [70, 63, 105, 66, 107]
BROW_R = [336, 296, 334, 293, 300]
BETWEEN_BROWS = [9]

FOREHEAD_TOP = [21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251]
# Waga przesunięcia w górę dla każdego punktu z FOREHEAD_TOP:
# środek czoła unosi się w pełni, a skrajne punkty zostają na obrysie twarzy,
# dzięki czemu górna krawędź czoła łączy się z policzkami bez uskoków.
FOREHEAD_TOP_WEIGHTS = [0.0, 0.35, 0.70, 0.90, 1.0, 1.0, 1.0, 0.90, 0.70, 0.35, 0.0]
FOREHEAD = FOREHEAD_TOP + BROW_R[::-1] + BETWEEN_BROWS + BROW_L[::-1]

NOSE_PTS = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 129, 358,
            49, 279, 48, 278, 64, 294, 102, 331, 203, 423, 209, 429, 217, 437,
            114, 343, 122, 351]

CHIN_PTS = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397,
            287, 18, 57]

CHEEK_L = [234, 116, 117, 118, 119, 100, 36, 203, 206, 57, 172, 132, 93]
CHEEK_R = [454, 345, 346, 347, 348, 329, 266, 423, 426, 287, 397, 361, 323]

EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160,
         161, 246]
EYE_R = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386,
         385, 384, 398]

NOSTRIL_L = [49, 102, 64, 98, 97, 2, 4]
NOSTRIL_R = [279, 358, 294, 327, 326, 2, 4]
# Skala pary nozdrzy względem ich wspólnego środka:
# w pionie 0.4 (≈ połowa dawnej wysokości), w poziomie 0.66 (szerszy obszar).
NOSTRIL_SHRINK = 0.4
NOSTRIL_SHRINK_X = 0.66

REGIONS_FRONT = ["forehead", "nose", "chin", "cheek_l", "cheek_r"]
COLORS = {
    "forehead": (255, 160, 0), "nose": (0, 200, 255), "chin": (0, 200, 0),
    "cheek_l": (200, 0, 255), "cheek_r": (60, 60, 255),
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def _ascii_safe_path(path: Path) -> Path:
    try:
        str(path).encode("ascii")
        return path
    except UnicodeEncodeError:
        pass
    cache_dir = Path(tempfile.gettempdir()) / "derma_face_landmarker"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / path.name
    if not target.is_file() or target.stat().st_size != path.stat().st_size:
        shutil.copy2(path, target)
    return target


def ensure_model(model_path=None, download=True) -> Path:
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Face Landmarker model not found: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, path)
    return _ascii_safe_path(path)


class FaceRegions:
    def __init__(
        self,
        model_path=None,
        forehead_extend=0.15,
        exclude_margin=0.012,
        min_detection_confidence=0.5,
        min_presence_confidence=0.5,
    ):
        self.model_path = ensure_model(model_path)
        self.forehead_extend = forehead_extend
        self.exclude_margin = exclude_margin
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def landmarks(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        return np.array([[p.x * w, p.y * h, p.z * w] for p in lm], dtype=np.float32)

    def _forehead_polygon(self, xy):
        face_h = np.linalg.norm(xy[10] - xy[152])
        up = (xy[10] - xy[152]) / (face_h + 1e-9)
        forehead = xy[FOREHEAD].copy()
        n_top = len(FOREHEAD_TOP)
        weights = np.asarray(FOREHEAD_TOP_WEIGHTS[:n_top], dtype=np.float32)[:, None]
        forehead[:n_top] += up * face_h * self.forehead_extend * weights
        return forehead

    def _face_polygons(self, pts):
        xy = pts[:, :2]
        return [xy[OVAL].astype(np.float32), self._forehead_polygon(xy).astype(np.float32)]

    def polygons(self, pts):
        xy = pts[:, :2]
        forehead = self._forehead_polygon(xy)

        hull = lambda idx: cv2.convexHull(xy[idx].astype(np.float32))[:, 0, :]
        return {
            "forehead": forehead,
            "nose": hull(NOSE_PTS),
            "chin": self._chin(xy),
            "cheek_l": xy[CHEEK_L],
            "cheek_r": xy[CHEEK_R],
        }

    def _chin(self, xy):
        pts = xy[CHIN_PTS].copy()
        y_top = xy[18][1]
        pts[:, 1] = np.where(np.isin(CHIN_PTS, [287, 57]), y_top, pts[:, 1])
        return cv2.convexHull(pts.astype(np.float32))[:, 0, :]

    def exclusion_polygons(self, pts, include_eyes=True, include_nostrils=True):
        xy = pts[:, :2]
        out = {}
        if include_eyes:
            out["eye_l"] = cv2.convexHull(xy[EYE_L].astype(np.float32))[:, 0, :]
            out["eye_r"] = cv2.convexHull(xy[EYE_R].astype(np.float32))[:, 0, :]
        if include_nostrils:
            hulls = {
                name: cv2.convexHull(xy[idx].astype(np.float32))[:, 0, :]
                for name, idx in (("nostril_l", NOSTRIL_L), ("nostril_r", NOSTRIL_R))
            }
            center = np.vstack(list(hulls.values())).mean(axis=0)
            scale = np.array([NOSTRIL_SHRINK_X, NOSTRIL_SHRINK], dtype=np.float32)
            for name, poly in hulls.items():
                out[name] = (center + (poly - center) * scale).astype(np.float32)
        return out

    def masks(self, pts, shape, include_eyes=True, include_nostrils=True):
        h, w = shape[:2]
        face = np.zeros((h, w), np.uint8)
        for poly in self._face_polygons(pts):
            cv2.fillPoly(face, [poly.astype(np.int32)], 1)

        exclude = np.zeros((h, w), np.uint8)
        for poly in self.exclusion_polygons(pts, include_eyes, include_nostrils).values():
            cv2.fillPoly(exclude, [poly.astype(np.int32)], 1)

        k = max(3, int(w * self.exclude_margin) | 1)
        exclude = cv2.dilate(exclude, np.ones((k, k), np.uint8))
        keep = ((face > 0) & (exclude == 0)).astype(np.uint8)
        return {"face": face, "exclude": exclude, "keep": keep}

    def crop_bbox(self, pts, shape, margin=0.15):
        h, w = shape[:2]
        all_pts = np.vstack(self._face_polygons(pts))
        x1, y1 = all_pts.min(0)
        x2, y2 = all_pts.max(0)
        fw = x2 - x1
        fh = y2 - y1
        mx = fw * margin
        my = fh * margin
        return (
            max(0, int(x1 - mx)),
            max(0, int(y1 - my)),
            min(w, int(x2 + mx)),
            min(h, int(y2 + my)),
        )

    def pose(self, pts):
        a, b = pts[234], pts[454]
        return float(np.degrees(np.arctan2(b[2] - a[2], b[0] - a[0] + 1e-9)))

    def usable(self, yaw, front_max=20.0, side_min=25.0):
        if abs(yaw) <= front_max:
            return ["forehead", "nose", "chin"]
        if abs(yaw) >= side_min:
            return ["cheek_l"] if yaw > 0 else ["cheek_r"]
        return []


def offset_detections(detections, dx, dy):
    out = []
    for det in detections:
        item = dict(det)
        bbox = list(item.get("bbox") or [])
        if len(bbox) == 4:
            bbox[0] = float(bbox[0]) + dx
            bbox[1] = float(bbox[1]) + dy
        item["bbox"] = bbox
        out.append(item)
    return out


def filter_detections_by_mask(detections, mask, bbox_format="xywh", min_inside=0.30):
    if not detections:
        return []
    h, w = mask.shape[:2]
    kept = []
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, bw, bh = map(float, bbox)
        if bbox_format == "xyxy":
            x1, y1, x2, y2 = x, y, bw, bh
        else:
            x1, y1 = x - bw / 2.0, y - bh / 2.0
            x2, y2 = x + bw / 2.0, y + bh / 2.0

        x1i = max(0, int(np.floor(x1)))
        y1i = max(0, int(np.floor(y1)))
        x2i = min(w, int(np.ceil(x2)))
        y2i = min(h, int(np.ceil(y2)))
        if x2i <= x1i or y2i <= y1i:
            continue

        cx = int(round((x1 + x2) / 2.0))
        cy = int(round((y1 + y2) / 2.0))
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        if mask[cy, cx] == 0:
            continue

        roi = mask[y1i:y2i, x1i:x2i]
        if roi.size == 0 or float(roi.mean()) < min_inside:
            continue
        kept.append(det)
    return kept


def masks_from_polygons(polys, shape):
    h, w = shape[:2]
    out = {}
    for name, poly in polys.items():
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly.astype(np.int32)], 1)
        out[name] = m
    return out


def draw(bgr, polys, alpha=0.35):
    over = bgr.copy()
    for name, poly in polys.items():
        cv2.fillPoly(over, [poly.astype(np.int32)], COLORS[name])
    img = cv2.addWeighted(over, alpha, bgr, 1 - alpha, 0)
    for name, poly in polys.items():
        cv2.polylines(img, [poly.astype(np.int32)], True, COLORS[name], 2)
        cx, cy = poly.mean(0).astype(int)
        cv2.putText(img, name, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, bgr.shape[1] / 1400), (255, 255, 255), 2)
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    with FaceRegions() as fr:
        for p in a.images:
            bgr = cv2.imread(p)
            pts = fr.landmarks(bgr)
            if pts is None:
                print(f"{p}: brak twarzy")
                continue
            polys = fr.polygons(pts)
            y = fr.pose(pts)
            print(f"{p}: yaw~{y:.0f} st., regiony: {fr.usable(y)}")
            cv2.imwrite(str(Path(a.out) / (Path(p).stem + "_regions.jpg")),
                        draw(bgr, polys))
