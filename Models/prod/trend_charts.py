"""Proste wykresy trendu trądziku na podstawie danych z DermaAPI.

Użycie:
    python Models/prod/trend_charts.py
    python Models/prod/trend_charts.py --user-id <guid>
    python Models/prod/trend_charts.py --from 2026-01-01 --to 2026-12-31
    python Models/prod/trend_charts.py --window-days 4
    python Models/prod/trend_charts.py --insecure

Skrypt pobiera listę analiz z GET /api/SkinAnalysis, zostawia tylko
zakończone analizy z wynikiem, uśrednia wyniki w kolejnych oknach
(domyślnie 4-dniowych) i zapisuje:
    reports/acne_trends.png  - wykres średniego acneScore + acneCount
    reports/acne_trends.csv  - dane użyte do wykresu
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import prod_config
except Exception as exc:
    print(f"Nie można załadować prod_config: {exc}", file=sys.stderr)
    raise


def parse_datetime(value: object) -> datetime | None:
    """Zamienia datę z API (ISO 8601) na datetime bez strefy czasowej."""
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed


def parse_cli_date(value: str | None, flag: str, parser: argparse.ArgumentParser) -> date | None:
    if not value:
        return None
    parsed = parse_datetime(value)
    if parsed is None:
        parser.error(f"Nieprawidłowa data {flag} (oczekiwano YYYY-MM-DD).")
    return parsed.date()


def is_completed(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == 2
    return str(value).strip().lower() in {"2", "completed", "zakończona"}


def fetch_analyses(base_url: str, api_key: str, verify: bool = True, timeout: int = 30) -> list[dict]:
    url = f"{base_url.rstrip('/')}/api/SkinAnalysis"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    response = requests.get(url, headers=headers, timeout=timeout, verify=verify)
    response.raise_for_status()

    data = response.json()
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def extract_points(
    items: list[dict],
    user_id: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    notes_contains: str | None = None,
    exclude_notes_contains: str | None = None,
) -> list[dict]:
    points: list[dict] = []
    wanted_user = (user_id or "").strip().lower()
    wanted_notes = (notes_contains or "").strip().lower()
    excluded_notes = (exclude_notes_contains or "").strip().lower()

    for item in items:
        if not is_completed(item.get("status", item.get("Status"))):
            continue

        item_user = str(item.get("userId") or item.get("UserId") or "").strip()
        if wanted_user and item_user.lower() != wanted_user:
            continue
        item_notes = str(item.get("notes") or item.get("Notes") or "").lower()
        if wanted_notes and wanted_notes not in item_notes:
            continue
        if excluded_notes and excluded_notes in item_notes:
            continue

        result = item.get("result") or item.get("Result") or {}
        score = result.get("acneScore", result.get("AcneScore"))
        count = result.get("acneCount", result.get("AcneCount"))
        if score is None and count is None:
            continue

        uploaded = parse_datetime(item.get("uploadDate") or item.get("UploadDate"))
        if uploaded is None:
            continue
        if date_from and uploaded.date() < date_from:
            continue
        if date_to and uploaded.date() > date_to:
            continue

        points.append(
            {
                "date": uploaded,
                "score": float(score or 0.0),
                "count": int(count or 0),
                "analysis_id": item.get("id") or item.get("Id"),
                "user_id": item_user,
            }
        )

    points.sort(key=lambda point: point["date"])
    return points


def daily_points(points: list[dict]) -> list[dict]:
    by_day: dict[date, list[dict]] = {}
    for point in points:
        by_day.setdefault(point["date"].date(), []).append(point)

    daily: list[dict] = []
    for day in sorted(by_day):
        group = by_day[day]
        daily.append(
            {
                "date": datetime.combine(day, datetime.min.time()),
                "date_day": day,
                "score": sum(point["score"] for point in group) / len(group),
                "count": sum(point["count"] for point in group) / len(group),
                "samples": len(group),
                "analysis_ids": [point["analysis_id"] for point in group],
                "user_id": group[0].get("user_id", ""),
            }
        )
    return daily


def aggregate_points(points: list[dict], window_days: int = 4) -> list[dict]:
    daily = daily_points(points)
    if not daily:
        return []

    if window_days <= 1:
        for point in daily:
            point["window_start"] = point["date_day"]
            point["window_end"] = point["date_day"]
            point["days_with_data"] = 1
        return daily

    start_day = daily[0]["date_day"]
    bins: dict[int, list[dict]] = {}
    for point in daily:
        index = (point["date_day"] - start_day).days // window_days
        bins.setdefault(index, []).append(point)

    aggregated: list[dict] = []
    for index in sorted(bins):
        group = bins[index]
        window_start = start_day + timedelta(days=index * window_days)
        window_end = window_start + timedelta(days=window_days - 1)
        mean_ordinal = sum(point["date"].toordinal() for point in group) / len(group)
        aggregated.append(
            {
                "date": datetime.fromordinal(int(round(mean_ordinal))),
                "window_start": window_start,
                "window_end": window_end,
                "score": sum(point["score"] for point in group) / len(group),
                "count": sum(point["count"] for point in group) / len(group),
                "days_with_data": len(group),
                "samples": sum(point["samples"] for point in group),
                "analysis_ids": [
                    analysis_id
                    for point in group
                    for analysis_id in point["analysis_ids"]
                ],
                "user_id": group[0].get("user_id", ""),
            }
        )
    return aggregated


def date_range_text(points: list[dict]) -> str:
    if not points:
        return ""
    first = points[0]["date"].date().isoformat()
    last = points[-1]["date"].date().isoformat()
    return first if first == last else f"{first} – {last}"


def plot_trends(
    points: list[dict],
    output_path: Path,
    title_suffix: str = "",
    window_days: int = 4,
) -> None:
    dates = [point["date"] for point in points]
    scores = [point["score"] for point in points]
    counts = [point["count"] for point in points]

    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, (ax_score, ax_count) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    title = "Trend trądziku"
    if window_days > 1:
        title = f"{title} — średnia z {window_days} dni"
    if title_suffix:
        title = f"{title} — {title_suffix}"
    fig.suptitle(title, fontsize=15, fontweight="bold")

    ax_score.plot(dates, scores, color="#c0392b", marker="o", linewidth=2, label="acneScore")
    ax_score.fill_between(dates, scores, color="#c0392b", alpha=0.10)
    if scores:
        average_score = sum(scores) / len(scores)
        ax_score.axhline(
            average_score,
            color="#c0392b",
            linestyle="--",
            linewidth=1,
            alpha=0.6,
            label=f"średnia {average_score:.2f}",
        )
    ax_score.set_ylabel("acneScore")
    ax_score.set_ylim(0, max(1.0, max(scores) * 1.15) if scores else 1.0)
    ax_score.grid(True, alpha=0.3)
    ax_score.legend(loc="upper right")

    bar_width = max(0.8, window_days * 0.7)
    ax_count.bar(dates, counts, width=bar_width, color="#2c7fb8", alpha=0.85, label="acneCount")
    if counts:
        average_count = sum(counts) / len(counts)
        ax_count.axhline(
            average_count,
            color="#2c7fb8",
            linestyle="--",
            linewidth=1,
            alpha=0.6,
            label=f"średnia {average_count:.1f}",
        )
    ax_count.set_ylabel("acneCount")
    ax_count.set_xlabel(
        f"Data (środek okna {window_days}-dniowego)" if window_days > 1 else "Data analizy"
    )
    ax_count.set_ylim(0, max(1, max(counts) * 1.2) if counts else 1)
    ax_count.grid(True, axis="y", alpha=0.3)
    ax_count.legend(loc="upper right")

    ax_count.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_count.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_csv(points: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "windowStart",
                "windowEnd",
                "date",
                "acneScore",
                "acneCount",
                "daysWithData",
                "samples",
                "userId",
                "analysisIds",
            ]
        )
        for point in points:
            window_start = point.get("window_start")
            window_end = point.get("window_end")
            writer.writerow(
                [
                    window_start.isoformat() if window_start else "",
                    window_end.isoformat() if window_end else "",
                    point["date"].date().isoformat(),
                    round(float(point["score"]), 4),
                    round(float(point["count"]), 4),
                    point.get("days_with_data", 1),
                    point.get("samples", 1),
                    point.get("user_id", ""),
                    ";".join(str(item) for item in point.get("analysis_ids", []) if item),
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generuje proste wykresy trendu trądziku z DermaAPI.")
    parser.add_argument("--user-id", default=None, help="Filtruj po ID użytkownika (domyślnie wszyscy).")
    parser.add_argument("--notes-contains", default=None,
                        help="Filtruj analizy, których notatka zawiera podany tekst.")
    parser.add_argument("--exclude-notes-contains", default=None,
                        help="Pomiń analizy, których notatka zawiera podany tekst.")
    parser.add_argument("--from", dest="date_from", default=None, help="Data początkowa YYYY-MM-DD.")
    parser.add_argument("--to", dest="date_to", default=None, help="Data końcowa YYYY-MM-DD.")
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "reports"), help="Katalog na wykresy.")
    parser.add_argument("--insecure", action="store_true", help="Wyłącz weryfikację certyfikatu TLS.")
    parser.add_argument("--title", default="", help="Dodatkowy człon tytułu wykresu.")
    parser.add_argument(
        "--window-days",
        type=int,
        default=4,
        help="Liczba dni w oknie średniej (domyślnie 4).",
    )
    args = parser.parse_args()

    if args.window_days < 1:
        parser.error("--window-days musi być liczbą całkowitą >= 1.")

    date_from = parse_cli_date(args.date_from, "--from", parser)
    date_to = parse_cli_date(args.date_to, "--to", parser)
    if date_from and date_to and date_from > date_to:
        parser.error("Data --from nie może być późniejsza niż --to.")

    base_url = prod_config.BASE_URL or "https://localhost:7173"
    api_key = prod_config.API_KEY
    if not api_key:
        print("Brak DERMA_API_KEY w Models/.env — endpoint wymaga klucza API.", file=sys.stderr)
        return 1

    try:
        verify = False if args.insecure else prod_config.API_SSL_VERIFY
        items = fetch_analyses(base_url, api_key, verify=verify)
    except requests.RequestException as exc:
        print(f"Nie udało się pobrać analiz z {base_url}: {exc}", file=sys.stderr)
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            print("Spróbuj ponownie z flagą --insecure (lokalny certyfikat dev).", file=sys.stderr)
        return 1

    points = extract_points(
        items,
        user_id=args.user_id,
        date_from=date_from,
        date_to=date_to,
        notes_contains=args.notes_contains,
        exclude_notes_contains=args.exclude_notes_contains,
    )
    if not points:
        print("Brak ukończonych analiz z wynikiem w wybranym zakresie.", file=sys.stderr)
        return 1

    user_ids = sorted({str(point["user_id"]) for point in points if point["user_id"]})
    if not args.user_id and len(user_ids) > 1:
        print(f"Uwaga: wykres zawiera dane {len(user_ids)} użytkowników: {', '.join(user_ids)}", file=sys.stderr)
        print("Użyj --user-id, aby zawęzić do jednego użytkownika.", file=sys.stderr)

    aggregated = aggregate_points(points, window_days=args.window_days)
    if not aggregated:
        print("Nie udało się zagregować danych do wykresu.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    chart_path = output_dir / "acne_trends.png"
    csv_path = output_dir / "acne_trends.csv"

    plot_trends(
        aggregated,
        chart_path,
        title_suffix=args.title,
        window_days=args.window_days,
    )
    write_csv(aggregated, csv_path)

    print(f"Zapisano wykres: {chart_path.resolve()}")
    print(f"Zapisano dane:   {csv_path.resolve()}")
    print(
        f"Zakres: {date_range_text(aggregated)} | analiz: {len(points)} | "
        f"punktów wykresu: {len(aggregated)} | okno: {args.window_days} dni"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
