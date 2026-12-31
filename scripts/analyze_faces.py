#!/usr/bin/env python3
"""Ujęcie twarzy (przód / profil lewy / profil prawy) + heatmapy zmian trądzikowych.

Generuje:
  - face_orientation.csv           - ujęcie twarzy dla każdej analizy (cache)
  - face_heatmap_front.png         - nałożone zdjęcia przodem + czerwone zmiany
  - face_heatmap_left.png          - to samo dla profilu lewego
  - face_heatmap_right.png         - to samo dla profilu prawego
  - face_orientation_summary.txt   - liczby zdjęć i średnie wg ujęcia

Heatmapa: każde zdjęcie w danej grupie ujęć jest wyrównywane do wspólnego
szablonu twarzy (MediaPipe + dopasowanie podobieństwa). Tło to uśrednione,
półprzezroczyste nałożone na siebie zdjęcia. Każda wykryta zmiana trądzikowa
dodaje lekki czerwony ślad; powtarzanie się zmiany w tym samym miejscu na 
wielu zdjęciach daje ciemniejszy czerwony.

Przykłady:
  .\\.venv\\Scripts\\python.exe scripts/analyze_faces.py --email zuza.z@example.com
  .\\.venv\\Scripts\\python.exe scripts/analyze_faces.py --email zuza.z@example.com --recompute
  .\\.venv\\Scripts\\python.exe scripts/analyze_faces.py --email zuza.z@example.com --from 2025-12-01 --to 2025-12-31
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DB = PROJECT_ROOT / "Backend" / "DermaAPI" / "derma.db"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "Backend" / "DermaAPI" / "Outputs"
MODELS_PROD_DIR = PROJECT_ROOT / "Models" / "prod"

if str(MODELS_PROD_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_PROD_DIR))

import face_regions 

plt.rcParams["font.family"] = "DejaVu Sans"

LEFT_THRESHOLD = 0.30
RIGHT_THRESHOLD = 0.70

ORIENTATION_ORDER = ["front", "left", "right", "unclassified"]
ORIENTATION_LABELS = {
    "front": "Przód",
    "left": "Profil lewy",
    "right": "Profil prawy",
    "unclassified": "Nierozpoznane",
}
ORIENTATION_DESCRIPTIONS = {
    "front": "twarz skierowana przodem do kamery",
    "left": "widoczny lewy policzek pacjenta",
    "right": "widoczny prawy policzek pacjenta",
    "unclassified": "nie udało się rozpoznać ujęcia",
}

# Klasy zmian trądzikowych (bez blizn, piegów, znamion itp.).
ACNE_CLASSES = {
    "acne",
    "papule",
    "pustule",
    "nodule",
    "closed_comedo",
    "open_comedo",
}

ORIENTATION_CSV = "face_orientation.csv"
SUMMARY_TXT = "face_orientation_summary.txt"

CANVAS_W = 640
CANVAS_H = 800
HEAT_SIGMA = 18.0
BASE_OPACITY = 0.62  # przezroczystość nałożonych zdjęć (reszta to biel)
MAX_RED_ALPHA = 0.84
HEAT_GAMMA = 0.72

CSV_FIELDS = [
    "analysis_id",
    "result_id",
    "upload_date",
    "image_url",
    "orientation",
    "orientation_label",
    "nose_ratio",
    "yaw_deg",
    "score",
    "count",
]


def parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        parsed = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(text[:19], fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed


def resolve_user_id(connection: sqlite3.Connection, email: str) -> str:
    row = connection.execute(
        "SELECT Id FROM AspNetUsers WHERE lower(Email) = lower(?)", (email.strip(),)
    ).fetchone()
    if row is None:
        raise SystemExit(f"Nie znaleziono użytkownika o e-mailu: {email}")
    return str(row[0])


def _ascii_safe_temp(path: Path) -> Path:
    """Kopia pliku w ścieżce ASCII (Windows/OpenCV czasem nie czyta polskich znaków)."""
    try:
        str(path).encode("ascii")
        return path
    except UnicodeEncodeError:
        import tempfile

        cache_dir = Path(tempfile.gettempdir()) / "derma_face_inputs"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / path.name
        if not target.is_file() or target.stat().st_size != path.stat().st_size:
            target.write_bytes(path.read_bytes())
        return target


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resolve_output_path(
    outputs_dir: Path, image_url: str | None, output_image_url: str | None
) -> Path | None:
    candidates: list[Path] = []
    for raw in (output_image_url, image_url):
        if not raw:
            continue
        text = str(raw).strip()
        if not text:
            continue
        candidate = Path(text)
        candidates.append(candidate)
        candidates.append(outputs_dir / text)
        candidates.append(outputs_dir / Path(text).name)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def load_analyses(
    db_path: Path, email: str | None, user_id: str | None
) -> tuple[list[dict[str, Any]], str]:
    if not db_path.is_file():
        raise SystemExit(f"Nie znaleziono bazy danych: {db_path}")

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        resolved_user_id = user_id
        if email:
            resolved_user_id = resolve_user_id(connection, email)
        label = email.strip() if email else (resolved_user_id or "wszyscy pacjenci")

        query = """
            SELECT r.Id, s.Id, s.uploadDate, s.imageUrl, r.outputImageUrl,
                   r.acneScore, r.acneCount
            FROM SkinAnalysis s
            JOIN AnalysisResult r ON r.skinAnalysisId = s.Id
            WHERE s.Status = 2
              AND r.acneScore IS NOT NULL
              AND r.acneCount IS NOT NULL
        """
        params: list[Any] = []
        if resolved_user_id:
            query += " AND lower(s.userId) = lower(?)"
            params.append(resolved_user_id)
        query += " ORDER BY s.uploadDate, r.Id"

        analyses: list[dict[str, Any]] = []
        for (
            result_id,
            analysis_id,
            upload_date,
            image_url,
            output_image_url,
            score,
            count,
        ) in connection.execute(query, params):
            parsed = parse_datetime(upload_date)
            if parsed is None:
                continue
            analyses.append(
                {
                    "result_id": str(result_id),
                    "analysis_id": str(analysis_id),
                    "upload_date": upload_date,
                    "day": parsed.date(),
                    "image_url": str(image_url or ""),
                    "output_image_url": str(output_image_url or ""),
                    "score": float(score),
                    "count": float(count),
                }
            )
        return analyses, label
    finally:
        connection.close()


def load_acne_detections(
    db_path: Path, result_ids: list[str]
) -> dict[str, list[tuple[float, float]]]:
    """Zwraca środki (cx, cy) zmian trądzikowych w układzie zdjęcia Outputs."""
    if not result_ids:
        return {}
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in result_ids)
        rows = connection.execute(
            f"SELECT AnalysisResultId, className, bbox FROM Detection "
            f"WHERE AnalysisResultId IN ({placeholders})",
            result_ids,
        ).fetchall()
    finally:
        connection.close()

    result: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for result_id, class_name, bbox in rows:
        if str(class_name or "").strip().lower() not in ACNE_CLASSES:
            continue
        bx, by, bw, bh = parse_bbox(bbox)
        if bx is None:
            continue
        result[str(result_id).lower()].append((bx, by))
    return result


def parse_bbox(raw: Any) -> tuple[float | None, float | None, float, float]:
    if raw is None:
        return None, None, 0.0, 0.0
    try:
        values = json.loads(raw) if isinstance(raw, str) else raw
        values = [float(v) for v in values]
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, None, 0.0, 0.0
    if len(values) == 4:
        cx, cy, bw, bh = values
        return cx, cy, bw, bh
    if len(values) == 2:
        x, y = values
        return x, y, 0.0, 0.0
    return None, None, 0.0, 0.0


def classify_orientation(pts: np.ndarray | None) -> tuple[str, float | None]:
    if pts is None or len(pts) <= 454:
        return "unclassified", None
    left_x = float(pts[234, 0])
    right_x = float(pts[454, 0])
    face_width = right_x - left_x
    if abs(face_width) < 1.0:
        return "unclassified", None
    ratio = (float(pts[1, 0]) - left_x) / face_width
    if ratio < LEFT_THRESHOLD:
        return "left", ratio
    if ratio > RIGHT_THRESHOLD:
        return "right", ratio
    return "front", ratio


def _row_to_csv(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "analysis_id": row["analysis_id"],
        "result_id": row["result_id"],
        "upload_date": row["upload_date"],
        "image_url": row["image_url"],
        "orientation": row["orientation"],
        "orientation_label": row["orientation_label"],
        "nose_ratio": "" if row["nose_ratio"] is None else f"{row['nose_ratio']:.4f}",
        "yaw_deg": "" if row["yaw_deg"] is None else f"{row['yaw_deg']:.2f}",
        "score": f"{row['score']:.6f}",
        "count": f"{row['count']:.4f}",
    }


def load_cached_records(csv_path: Path) -> list[dict[str, Any]] | None:
    if not csv_path.is_file():
        return None
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return None
    if not rows:
        return None
    parsed: list[dict[str, Any]] = []
    for row in rows:
        try:
            parsed.append(
                {
                    "analysis_id": row["analysis_id"],
                    "result_id": row["result_id"],
                    "upload_date": row["upload_date"],
                    "day": parse_datetime(row["upload_date"]).date(),
                    "image_url": row["image_url"],
                    "orientation": row["orientation"],
                    "orientation_label": row.get("orientation_label")
                    or ORIENTATION_LABELS.get(row["orientation"], row["orientation"]),
                    "nose_ratio": float(row["nose_ratio"])
                    if row.get("nose_ratio")
                    else None,
                    "yaw_deg": float(row["yaw_deg"]) if row.get("yaw_deg") else None,
                    "score": float(row["score"]),
                    "count": float(row["count"]),
                }
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
    return parsed


def save_records(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(_row_to_csv(row))


def collect_records(
    db_path: Path,
    email: str | None,
    user_id: str | None,
    output_dir: Path,
    recompute: bool = False,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Klasyfikuje ujęcie twarzy dla każdej analizy (z cache CSV w output_dir)."""
    analyses, label = load_analyses(db_path, email, user_id)
    if not analyses:
        raise SystemExit("Brak ukończonych analiz z wynikiem dla wybranego użytkownika.")

    csv_path = output_dir / ORIENTATION_CSV
    cached = None if recompute else load_cached_records(csv_path)
    if cached is not None:
        cached_ids = {(r["analysis_id"], r["result_id"]) for r in cached}
        current_ids = {(a["analysis_id"], a["result_id"]) for a in analyses}
        if cached_ids == current_ids:
            if verbose:
                print(f"Użyto zapisanych ujęć twarzy: {csv_path}")
            return cached, label

    rows: list[dict[str, Any]] = []
    with face_regions.FaceRegions() as engine:
        for analysis in analyses:
            path = resolve_output_path(
                outputs_dir, analysis.get("image_url"), analysis.get("output_image_url")
            )
            orientation = "unclassified"
            ratio: float | None = None
            yaw: float | None = None
            if path is not None:
                bgr = imread_unicode(path)
                if bgr is not None:
                    pts = engine.landmarks(bgr)
                    if pts is not None:
                        orientation, ratio = classify_orientation(pts)
                        yaw = float(engine.pose(pts))
            rows.append(
                {
                    "analysis_id": analysis["analysis_id"],
                    "result_id": analysis["result_id"],
                    "upload_date": analysis["upload_date"],
                    "day": analysis["day"],
                    "image_url": analysis["image_url"],
                    "orientation": orientation,
                    "orientation_label": ORIENTATION_LABELS[orientation],
                    "nose_ratio": ratio,
                    "yaw_deg": yaw,
                    "score": analysis["score"],
                    "count": analysis["count"],
                }
            )

    save_records(rows, csv_path)
    if verbose:
        counts = Counter(row["orientation"] for row in rows)
        print(
            f"Zapisano ujęcia twarzy: {csv_path} (analiz: {len(rows)}, "
            + ", ".join(
                f"{ORIENTATION_LABELS[key]}: {counts.get(key, 0)}"
                for key in ORIENTATION_ORDER
            )
            + ")"
        )
    return rows, label


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_orientation_stats(
    rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for key in ORIENTATION_ORDER:
        subset = [row for row in rows if row["orientation"] == key]
        stats[key] = {
            "n_photos": len(subset),
            "n_days": len({row["day"] for row in subset}),
            "mean_score": mean_or_none([row["score"] for row in subset]),
            "mean_count": mean_or_none([row["count"] for row in subset]),
        }
    return stats


def orientation_p_value(rows: list[dict[str, Any]]) -> float | None:
    groups = [
        [row["score"] for row in rows if row["orientation"] == key]
        for key in ("front", "left", "right")
    ]
    groups = [group for group in groups if len(group) >= 2]
    if len(groups) < 2:
        return None
    try:
        from scipy import stats as scipy_stats

        p_value = float(scipy_stats.kruskal(*groups).pvalue)
    except Exception:
        return None
    if math.isnan(p_value) or math.isinf(p_value):
        return None
    return p_value


def _format_probability(p: float | None) -> str:
    if p is None:
        return "brak porównania"
    if p < 0.001:
        return "p < 0,001"
    return f"p = {p:.3f}".replace(".", ",")


def build_summary_lines(rows: list[dict[str, Any]], label: str) -> list[str]:
    stats = build_orientation_stats(rows)
    p_value = orientation_p_value(rows)
    lines = [
        "Ujęcie twarzy na zdjęciach (bez zmian w backendzie)",
        f"Dane: {label}",
        f"Liczba analiz: {len(rows)}",
        "",
        f"{'Ujęcie':<18} {'zdjęcia':>8} {'dni':>5} {'śr. nasilenie':>14} {'śr. liczba zmian':>17}",
    ]
    for key in ORIENTATION_ORDER:
        item = stats[key]
        mean_score = (
            "—" if item["mean_score"] is None else f"{item['mean_score']:.2f}"
        )
        mean_count = (
            "—" if item["mean_count"] is None else f"{item['mean_count']:.1f}"
        )
        lines.append(
            f"{ORIENTATION_LABELS[key]:<18} {item['n_photos']:>8} {item['n_days']:>5} "
            f"{mean_score:>14} {mean_count:>17}"
        )
    lines.extend(
        [
            "",
            "Różnica nasilenia między ujęciami (przód / lewy / prawy, test Kruskala-Wallisa): "
            + _format_probability(p_value),
            "Uwaga: poszczególne ujęcia pokazują różne części twarzy, więc różnice między ujęciami",
            "mogą częściowo wynikać z geometrii zdjęcia, a nie z rzeczywistego nasilenia trądziku.",
            "",
            "Legenda:",
            "  Przód — twarz skierowana przodem do kamery.",
            "  Profil lewy / prawy — strona twarzy pacjenta widoczna na zdjęciu.",
            "  p < 0,05 uznajemy za wynik istotny.",
        ]
    )
    return lines


def write_summary(rows: list[dict[str, Any]], label: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(build_summary_lines(rows, label)) + "\n", encoding="utf-8"
    )


def canvas_destination(ref_pts: np.ndarray) -> np.ndarray:
    oval = ref_pts[face_regions.OVAL][:, :2]
    x1, y1 = oval.min(axis=0)
    x2, y2 = oval.max(axis=0)
    face_width = max(float(x2 - x1), 1.0)
    face_height = max(float(y2 - y1), 1.0)
    scale = min(CANVAS_W * 0.78 / face_width, CANVAS_H * 0.68 / face_height)
    center_x = (float(x1) + float(x2)) / 2.0
    center_y = (float(y1) + float(y2)) / 2.0
    dst = ref_pts[:, :2].copy().astype(np.float64) * scale
    dst[:, 0] += CANVAS_W / 2.0 - center_x * scale
    dst[:, 1] += CANVAS_H / 2.0 - center_y * scale
    return dst.astype(np.float32)


def suppress_green_annotations(bgr: np.ndarray) -> np.ndarray:
    """Neutralizuje zielone ramki/etykiety z Outputs, żeby nie barwiły tła."""
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    mask = (g > 90) & (g > r + 30) & (g > b + 30)
    if not mask.any():
        return bgr
    out = bgr.copy()
    gray = ((b + g + r) // 3).astype(np.uint8)
    for channel in range(3):
        out[:, :, channel][mask] = gray[mask]
    return out


def add_gaussian(heat: np.ndarray, x: float, y: float, sigma: float) -> None:
    height, width = heat.shape
    radius = int(sigma * 3)
    x0 = max(0, int(x - radius))
    x1 = min(width, int(x + radius + 1))
    y0 = max(0, int(y - radius))
    y1 = min(height, int(y + radius + 1))
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32) + 0.5 - x
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5 - y
    gx = np.exp(-0.5 * (xs / sigma) ** 2)
    gy = np.exp(-0.5 * (ys / sigma) ** 2)
    heat[y0:y1, x0:x1] += np.outer(gy, gx)


def render_heatmap(
    base_rgb: np.ndarray,
    valid_mask: np.ndarray,
    heat_mean: np.ndarray,
    output_path: Path,
    orientation: str,
    n_group: int,
    n_with_lesions: int,
    n_lesions: int,
) -> None:
    frac = np.clip(heat_mean, 0.0, 1.0)
    vmax = max(0.05, math.ceil(float(frac.max()) * 100.0) / 100.0)
    vmax = min(1.0, vmax)
    scaled = np.clip(frac / vmax, 0.0, 1.0)
    alpha = (scaled**HEAT_GAMMA) * MAX_RED_ALPHA

    red = np.array([0.78, 0.08, 0.08], dtype=np.float32)
    base = base_rgb.astype(np.float32) / 255.0
    base = np.where(valid_mask[..., None], base, 1.0)
    base_faded = base * BASE_OPACITY + 1.0 * (1.0 - BASE_OPACITY)
    image = base_faded * (1.0 - alpha[..., None]) + red * alpha[..., None]
    image = np.clip(image, 0.0, 1.0)

    colors = []
    for value in np.linspace(0.0, 1.0, 256):
        a = (value**HEAT_GAMMA) * MAX_RED_ALPHA
        colors.append((1.0 - a) * np.array([1.0, 1.0, 1.0]) + a * red)
    cmap = LinearSegmentedColormap.from_list("acne_red", colors)

    fig, ax = plt.subplots(figsize=(7.6, 10.2))
    ax.imshow(image)
    ax.set_axis_off()

    norm = plt.Normalize(0.0, vmax * 100.0)
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    colorbar = fig.colorbar(
        mappable,
        ax=ax,
        orientation="horizontal",
        fraction=0.045,
        pad=0.02,
        aspect=32,
    )
    ticks = np.linspace(0.0, vmax * 100.0, 5)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(
        [f"{tick:.0f}%" if abs(tick - round(tick)) < 0.05 else f"{tick:.1f}%".replace(".", ",") for tick in ticks]
    )
    colorbar.set_label(
        "Odsetek zdjęć z wykrytą zmianą trądzikową w tym miejscu",
        fontsize=9.5,
    )
    colorbar.ax.tick_params(labelsize=8.5)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.985, bottom=0.04)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Zapisano heatmapę: {output_path} "
        f"(zdjęcia: {n_group}, ze zmianami: {n_with_lesions}, zmiany: {n_lesions})"
    )


def generate_heatmaps(
    db_path: Path,
    email: str | None,
    user_id: str | None,
    output_dir: Path,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> list[Path]:
    analyses, _label = load_analyses(db_path, email, user_id)
    if not analyses:
        raise SystemExit("Brak ukończonych analiz z wynikiem dla wybranego użytkownika.")
    detections = load_acne_detections(
        db_path, [analysis["result_id"] for analysis in analyses]
    )

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with face_regions.FaceRegions() as engine:
        for analysis in analyses:
            path = resolve_output_path(
                outputs_dir, analysis.get("image_url"), analysis.get("output_image_url")
            )
            if path is None:
                continue
            bgr = imread_unicode(path)
            if bgr is None:
                continue
            pts = engine.landmarks(bgr)
            if pts is None:
                continue
            orientation, _ratio = classify_orientation(pts)
            if orientation == "unclassified":
                continue
            groups[orientation].append(
                {
                    "path": path,
                    "pts": pts,
                    "detections": detections.get(analysis["result_id"].lower(), []),
                }
            )

    saved: list[Path] = []
    for orientation in ("front", "left", "right"):
        items = groups.get(orientation, [])
        if not items:
            print(f"[WARN] Brak zdjęć dla ujęcia: {ORIENTATION_LABELS[orientation]} – pomijam.")
            continue

        # Referencja: zdjęcie o typowej wielkości i typowym ujęciu w grupie.
        median_height = float(
            np.median([np.linalg.norm(item["pts"][10, :2] - item["pts"][152, :2]) for item in items])
        )
        ratios = np.array([classify_orientation(item["pts"])[1] or 0.5 for item in items])
        median_ratio = float(np.median(ratios))
        ref_item = min(
            items,
            key=lambda item: abs(
                float(np.linalg.norm(item["pts"][10, :2] - item["pts"][152, :2]))
                - median_height
            )
            + abs((classify_orientation(item["pts"])[1] or 0.5) - median_ratio) * median_height,
        )
        dst_pts = canvas_destination(ref_item["pts"])

        rgb_sum = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float64)
        valid_sum = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float64)
        heat_sum = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float64)
        aligned = 0
        with_lesions = 0
        lesion_count = 0

        for item in items:
            src_pts = item["pts"][:, :2].astype(np.float32)
            matrix, _inliers = cv2.estimateAffinePartial2D(
                src_pts,
                dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=8.0,
                maxIters=3000,
                confidence=0.995,
                refineIters=20,
            )
            if matrix is None:
                continue
            bgr = imread_unicode(item["path"])
            if bgr is None:
                continue
            bgr = suppress_green_annotations(bgr)
            height, width = bgr.shape[:2]
            warped = cv2.warpAffine(
                bgr,
                matrix,
                (CANVAS_W, CANVAS_H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            mask = cv2.warpAffine(
                np.full((height, width), 255, dtype=np.uint8),
                matrix,
                (CANVAS_W, CANVAS_H),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(np.float64) / 255.0
            rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB).astype(np.float64)
            rgb_sum += rgb * mask[..., None]
            valid_sum += mask
            aligned += 1

            image_detections = item["detections"]
            if image_detections:
                with_lesions += 1
            for cx, cy in image_detections:
                mapped = matrix @ np.array([cx, cy, 1.0], dtype=np.float64)
                mx, my = float(mapped[0]), float(mapped[1])
                if 0 <= mx < CANVAS_W and 0 <= my < CANVAS_H:
                    add_gaussian(heat_sum, mx, my, HEAT_SIGMA)
                    lesion_count += 1

        if aligned == 0:
            print(f"[WARN] Nie udało się wyrównać zdjęć dla: {ORIENTATION_LABELS[orientation]}")
            continue

        safe_valid = valid_sum > 0
        base_rgb = np.zeros_like(rgb_sum)
        base_rgb[safe_valid] = rgb_sum[safe_valid] / valid_sum[safe_valid, None]
        base_rgb = np.clip(base_rgb, 0.0, 255.0).astype(np.uint8)
        heat_mean = heat_sum / float(aligned)

        output_path = output_dir / f"face_heatmap_{orientation}.png"
        render_heatmap(
            base_rgb=base_rgb,
            valid_mask=safe_valid,
            heat_mean=heat_mean,
            output_path=output_path,
            orientation=orientation,
            n_group=aligned,
            n_with_lesions=with_lesions,
            n_lesions=lesion_count,
        )
        saved.append(output_path)
    return saved


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Klasyfikacja ujęcia twarzy (przód/profil) i heatmapy zmian trądzikowych."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Ścieżka do pliku SQLite derma.db.")
    parser.add_argument("--email", default=None, help="E-mail użytkownika (np. zuza.z@example.com).")
    parser.add_argument("--user-id", default=None, help="GUID użytkownika (alternatywa dla --email).")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Katalog na heatmapy, CSV i podsumowanie.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ponownie policz ujęcia twarzy (ignoruj cache face_orientation.csv).",
    )
    parser.add_argument(
        "--skip-heatmaps",
        action="store_true",
        help="Tylko klasyfikacja ujęć (CSV + podsumowanie), bez heatmap.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db)

    rows, label = collect_records(
        db_path, args.email, args.user_id, output_dir, recompute=args.recompute
    )
    summary_path = output_dir / SUMMARY_TXT
    write_summary(rows, label, summary_path)
    print(f"Zapisano opis:    {summary_path}")

    if not args.skip_heatmaps:
        generate_heatmaps(db_path, args.email, args.user_id, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
