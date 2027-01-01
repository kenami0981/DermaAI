#!/usr/bin/env python3
"""Analiza wpływu czynników (tagów) i kosmetyków na nasilenie trądziku + wykresy PNG.

Skrypt czyta ukończone analizy oraz kosmetyki bezpośrednio z lokalnej bazy
SQLite DermaAI (Backend/DermaAPI/derma.db), łączy je z tagami i generuje:
  - factor_timeline.png      - nasilenie trądziku w czasie (uśrednienie 4-dniowe)
  - factor_lines.png         - linie: trend acneScore + spożycie/stosowanie
  - factor_lag_profile.png   - profil opóźnień: czynniki 1-5 dni, kosmetyki 7/14/30 dni
  - factor_stats.csv         - pełna tabela statystyk
  - factor_lag_stats.csv     - statystyki związków z opóźnieniem
  - factor_report_context.json - ustrukturyzowany kontekst dla raportu LLM
  - factor_summary.txt       - czytelne podsumowanie tekstowe

Raport z lokalnego modelu (Ollama): scripts/generate_ollama_report.py -> ollama_report.md

Dodatkowe wykresy (tylko z opcją --all-charts):
  - factor_impact.png        - porównanie średnich z czynnikiem / bez czynnika
  - factor_distributions.png - rozkłady (boxploty) dla każdego czynnika
  - face_orientation_timeline.png - nasilenie trądziku ogółem i wg ujęcia twarzy
                                     (przód / profil lewy / profil prawy; 4 linie)

Kosmetyki (tabela CosmeticUsage) są traktowane jako dodatkowe "czynniki":
dni, w których kosmetyk był aktywny (wg startDate/endDate/częstotliwość, tak
jak liczy to kalendarz w aplikacji), porównywane są z dniami bez niego.

Domyślnie wielokrotne analizy z tego samego dnia są uśredniane (jeden punkt
na dzień), żeby zdjęcia z jednego dnia nie zawyżały istotności statystycznej.

Przykłady:
  .\\.venv\\Scripts\\python.exe scripts\\analyze_factors.py
  .\\.venv\\Scripts\\python.exe scripts\\analyze_factors.py --email zuza.z@example.com
  .\\.venv\\Scripts\\python.exe scripts\\analyze_factors.py --email zuza.z@example.com --per-analysis
  .\\.venv\\Scripts\\python.exe scripts\\analyze_factors.py --user-id <guid> --output-dir reports\\zuza
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sqlite3
import sys
import textwrap
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DB = PROJECT_ROOT / "Backend" / "DermaAPI" / "derma.db"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports"

plt.rcParams["font.family"] = "DejaVu Sans"

TAG_NAMES = {
    0: "Początek cyklu",
    1: "Słone jedzenie",
    2: "Ostre jedzenie",
    3: "Fast food",
    4: "Alkohol",
}

# Baza zapisuje enum Tag jako tekst (np. "SloneJedzenie") lub liczbę.
TAG_BY_ENUM_NAME = {
    "poczateckcyklu": 0,
    "slonejedzenie": 1,
    "ostrejedzenie": 2,
    "fastfood": 3,
    "alkohol": 4,
}

# Częstotliwości z CosmeticUsageValidator -> co ile dni kosmetyk jest aktywny.
# Brak/nieznana częstotliwość = codziennie (tak jak w kalendarzu frontendu).
FREQ_INTERVAL_DAYS = {
    "daily": 1,
    "twicedaily": 1,
    "everyotherday": 2,
    "everythreedays": 3,
    "weekly": 7,
    "biweekly": 14,
}

METRICS = {
    "score": ("acneScore", "Nasilenie trądziku (wskaźnik 0-1)"),
    "count": ("acneCount", "Liczba zmian trądzikowych"),
}

COLOR_WITH = "#368b78"
COLOR_WITHOUT = "#b0bec5"
COLOR_HIGH = "#c0392b"

FACTOR_LAGS = (1, 2, 3, 4, 5)
COSMETIC_LAGS = (7, 14, 30)
MIN_LAG_GROUP_SIZE = 5

WITH_LABEL = "Z czynnikiem / stosowaniem"
WITHOUT_LABEL = "Bez czynnika / stosowania"
P_VALUE_NOTE = (
    "p - prawdopodobieństwo, że obserwowana różnica wynika tylko z przypadku "
    "(p < 0,05 uznajemy za wynik istotny)."
)


@dataclass
class Factor:
    key: str
    label: str
    kind: str  # "czynnik" (tag) albo "kosmetyk"
    tag_id: int | None = None
    cosmetic_key: str | None = None


@dataclass
class Record:
    day: date
    user_id: str
    score: float
    count: float
    tags: set[int] = field(default_factory=set)
    cosmetics: set[str] = field(default_factory=set)

    def value(self, metric: str) -> float:
        return self.score if metric == "score" else self.count


@dataclass
class FactorStats:
    key: str
    label: str
    kind: str
    tag_id: int | None
    cosmetic_key: str | None
    metric: str
    with_values: list[float]
    without_values: list[float]
    n_with: int
    n_without: int
    mean_with: float | None
    mean_without: float | None
    median_with: float | None
    median_without: float | None
    std_with: float | None
    std_without: float | None
    diff: float | None
    diff_percent: float | None
    cohens_d: float | None
    mannwhitney_p: float | None
    welch_p: float | None


@dataclass
class LagStats:
    key: str
    label: str
    kind: str
    tag_id: int | None
    cosmetic_key: str | None
    metric: str
    lag_days: int
    exposure: str
    with_values: list[float]
    without_values: list[float]
    n_with: int
    n_without: int
    mean_with: float | None
    mean_without: float | None
    diff: float | None
    diff_percent: float | None
    cohens_d: float | None
    p_raw: float | None
    p_adj: float | None
    significant: bool


def parse_tag(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        tag = int(value)
        return tag if tag in TAG_NAMES else None
    text = str(value).strip()
    if text.isdigit():
        tag = int(text)
        return tag if tag in TAG_NAMES else None
    return TAG_BY_ENUM_NAME.get(text.lower())


def parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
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


def load_cosmetics(
    connection: sqlite3.Connection, resolved_user_id: str | None
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Zwraca (kosmetyki per userId, mapa klucz->nazwa wyświetlana)."""
    query = (
        "SELECT Id, userId, productName, startDate, endDate, frequency "
        "FROM CosmeticUsage"
    )
    params: list[Any] = []
    if resolved_user_id:
        query += " WHERE lower(userId) = lower(?)"
        params.append(resolved_user_id)

    items_by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    names: dict[str, str] = {}
    for _row_id, user_id, product_name, start_date, end_date, frequency in connection.execute(
        query, params
    ):
        if product_name is None:
            continue
        display_name = str(product_name).strip()
        if not display_name:
            continue
        key = display_name.lower()
        names.setdefault(key, display_name)
        start_dt = parse_datetime(start_date)
        if start_dt is None:
            continue
        end_dt = parse_datetime(end_date)
        items_by_user[str(user_id).lower()].append(
            {
                "key": key,
                "start": start_dt.date(),
                "end": end_dt.date() if end_dt is not None else None,
                "frequency": frequency,
            }
        )
    return items_by_user, names


def cosmetic_active_on(item: dict[str, Any], day: date) -> bool:
    """Ta sama logika aktywności co kalendarz w Cosmetics.tsx."""
    start: date = item["start"]
    end: date | None = item["end"]
    if day < start:
        return False
    if end is not None and day > end:
        return False

    frequency = str(item.get("frequency") or "").strip().lower()
    if frequency == "asneeded":
        return day == start
    if frequency == "monthly":
        return day.day == start.day
    interval = FREQ_INTERVAL_DAYS.get(frequency)
    if interval is None or interval <= 1:
        return True
    return (day.toordinal() - start.toordinal()) % interval == 0


def active_cosmetics_on(
    items_by_user: dict[str, list[dict[str, Any]]], user_id: str, day: date
) -> set[str]:
    return {
        item["key"]
        for item in items_by_user.get(user_id.lower(), [])
        if cosmetic_active_on(item, day)
    }


def load_records(
    db_path: Path,
    email: str | None,
    user_id: str | None,
    per_day: bool = True,
) -> tuple[list[Record], str, dict[str, str]]:
    if not db_path.is_file():
        raise SystemExit(f"Nie znaleziono bazy danych: {db_path}")

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        resolved_user_id = user_id
        label_parts: list[str] = []
        if email:
            resolved_user_id = resolve_user_id(connection, email)
            label_parts.append(email.strip())
        elif resolved_user_id:
            label_parts.append(f"ID pacjenta: {resolved_user_id}")
        else:
            label_parts = ["wszyscy pacjenci"]

        query = """
            SELECT s.Id, s.userId, u.Email, s.uploadDate, r.acneScore, r.acneCount
            FROM SkinAnalysis s
            JOIN AnalysisResult r ON r.skinAnalysisId = s.Id
            LEFT JOIN AspNetUsers u ON u.Id = s.userId
            WHERE s.Status = 2
              AND r.acneScore IS NOT NULL
              AND r.acneCount IS NOT NULL
        """
        params: list[Any] = []
        if resolved_user_id:
            query += " AND lower(s.userId) = lower(?)"
            params.append(resolved_user_id)

        rows = connection.execute(query, params).fetchall()

        tags_by_analysis: dict[str, set[int]] = defaultdict(set)
        for analysis_id, raw_tag in connection.execute(
            "SELECT SkinAnalysisId, Tag FROM SkinAnalysisTag"
        ):
            parsed_tag = parse_tag(raw_tag)
            if parsed_tag is not None:
                tags_by_analysis[str(analysis_id).lower()].add(parsed_tag)

        items_by_user, cosmetic_names = load_cosmetics(connection, resolved_user_id)
    finally:
        connection.close()

    raw: list[tuple[date, str, float, float, set[int]]] = []
    for analysis_id, row_user_id, _row_email, upload_date, score, count in rows:
        parsed = parse_datetime(upload_date)
        if parsed is None:
            continue
        raw.append(
            (
                parsed.date(),
                str(row_user_id),
                float(score),
                float(count),
                set(tags_by_analysis.get(str(analysis_id).lower(), set())),
            )
        )

    if not raw:
        raise SystemExit(
            "Brak ukończonych analiz z wynikiem dla wybranego użytkownika. "
            "Sprawdź, czy analizy mają status Completed."
        )

    if not per_day:
        records = [
            Record(
                day=day,
                user_id=uid,
                score=score,
                count=count,
                tags=set(tags),
                cosmetics=active_cosmetics_on(items_by_user, uid, day),
            )
            for day, uid, score, count, tags in raw
        ]
        records.sort(key=lambda r: (r.day, r.user_id))
        return records, ", ".join(label_parts), cosmetic_names

    grouped: dict[tuple[str, date], list[tuple[float, float, set[int]]]] = defaultdict(list)
    for day, uid, score, count, tags in raw:
        grouped[(uid, day)].append((score, count, tags))

    records = []
    for (uid, day), items in grouped.items():
        merged_tags: set[int] = set()
        for _score, _count, tags in items:
            merged_tags |= tags
        records.append(
            Record(
                day=day,
                user_id=uid,
                score=sum(item[0] for item in items) / len(items),
                count=sum(item[1] for item in items) / len(items),
                tags=merged_tags,
                cosmetics=active_cosmetics_on(items_by_user, uid, day),
            )
        )
    records.sort(key=lambda r: (r.day, r.user_id))
    return records, ", ".join(label_parts), cosmetic_names


def build_factors(cosmetic_names: dict[str, str]) -> list[Factor]:
    factors = [
        Factor(key=f"tag:{tag}", label=TAG_NAMES[tag], kind="czynnik", tag_id=tag)
        for tag in sorted(TAG_NAMES)
    ]
    for key in sorted(cosmetic_names):
        factors.append(
            Factor(
                key=f"cosmetic:{key}",
                label=cosmetic_names[key],
                kind="kosmetyk",
                cosmetic_key=key,
            )
        )
    return factors


def has_factor(record: Record, factor: Factor | FactorStats) -> bool:
    if factor.kind == "kosmetyk":
        return factor.cosmetic_key in record.cosmetics
    return factor.tag_id in record.tags


def chart_label(item: FactorStats) -> str:
    return item.label


def wrap_label(text: str, width: int = 44) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False)) or text


_TRANSLITERATION = str.maketrans(
    {
        "ą": "a",
        "ć": "c",
        "ę": "e",
        "ł": "l",
        "ń": "n",
        "ó": "o",
        "ś": "s",
        "ź": "z",
        "ż": "z",
    }
)


def slugify_label(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text.lower().translate(_TRANSLITERATION))
    ascii_text = ascii_text.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")
    return slug[:48] or "pozycja"


def factor_line_chart_filename(label: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"factor_line_{slugify_label(label)}_{digest}.png"


def subject_label(dataset_label: str) -> str:
    return (
        f"Pacjent: {dataset_label}"
        if "@" in dataset_label
        else dataset_label
    )


def plain_probability(p: float | None) -> str:
    if p is None:
        return "brak porównania"
    if p < 0.001:
        return "p < 0,001"
    return f"p = {p:.3f}".replace(".", ",")


def probability_verdict(item: FactorStats) -> str:
    if item.n_with > 0 and item.n_without == 0:
        return "stosowany codziennie - brak porównania"
    if item.mannwhitney_p is None:
        return "brak porównania"
    if item.mannwhitney_p < 0.05:
        return f"{plain_probability(item.mannwhitney_p)} - różnica istotna"
    return f"{plain_probability(item.mannwhitney_p)} - brak istotności"


def summary_label(item: FactorStats) -> str:
    return f"{item.label} [K]" if item.kind == "kosmetyk" else item.label


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def std_or_none(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def safe_pvalue(func: Any) -> float | None:
    try:
        value = float(func())
    except Exception:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def compute_factor_stats(
    records: list[Record], metric: str, factors: list[Factor]
) -> list[FactorStats]:
    result: list[FactorStats] = []
    for factor in factors:
        with_values = [r.value(metric) for r in records if has_factor(r, factor)]
        without_values = [r.value(metric) for r in records if not has_factor(r, factor)]
        if not with_values and not without_values:
            continue

        mean_with = mean_or_none(with_values)
        mean_without = mean_or_none(without_values)
        diff = (
            mean_with - mean_without
            if mean_with is not None and mean_without is not None
            else None
        )
        diff_percent = (
            (diff / mean_without) * 100.0
            if diff is not None and mean_without not in (None, 0)
            else None
        )

        cohens_d = None
        std_with = std_or_none(with_values)
        std_without = std_or_none(without_values)
        if (
            mean_with is not None
            and mean_without is not None
            and len(with_values) > 0
            and len(without_values) > 0
        ):
            if std_with is not None and std_without is not None:
                pooled_var = (
                    (len(with_values) - 1) * std_with**2
                    + (len(without_values) - 1) * std_without**2
                ) / max(len(with_values) + len(without_values) - 2, 1)
                if pooled_var > 0:
                    cohens_d = (mean_with - mean_without) / math.sqrt(pooled_var)

        mannwhitney_p = None
        welch_p = None
        if with_values and without_values:
            mannwhitney_p = safe_pvalue(
                lambda: scipy_stats.mannwhitneyu(
                    with_values, without_values, alternative="two-sided"
                ).pvalue
            )
            welch_p = safe_pvalue(
                lambda: scipy_stats.ttest_ind(
                    with_values, without_values, equal_var=False
                ).pvalue
            )

        result.append(
            FactorStats(
                key=factor.key,
                label=factor.label,
                kind=factor.kind,
                tag_id=factor.tag_id,
                cosmetic_key=factor.cosmetic_key,
                metric=metric,
                with_values=with_values,
                without_values=without_values,
                n_with=len(with_values),
                n_without=len(without_values),
                mean_with=mean_with,
                mean_without=mean_without,
                median_with=median_or_none(with_values),
                median_without=median_or_none(without_values),
                std_with=std_with,
                std_without=std_without,
                diff=diff,
                diff_percent=diff_percent,
                cohens_d=cohens_d,
                mannwhitney_p=mannwhitney_p,
                welch_p=welch_p,
            )
        )
    return result


def cohens_d_value(with_values: list[float], without_values: list[float]) -> float | None:
    if len(with_values) < 2 or len(without_values) < 2:
        return None
    mean_with = mean_or_none(with_values)
    mean_without = mean_or_none(without_values)
    std_with = std_or_none(with_values)
    std_without = std_or_none(without_values)
    if (
        mean_with is None
        or mean_without is None
        or std_with is None
        or std_without is None
    ):
        return None
    pooled_var = (
        (len(with_values) - 1) * std_with**2
        + (len(without_values) - 1) * std_without**2
    ) / max(len(with_values) + len(without_values) - 2, 1)
    if pooled_var <= 0:
        return None
    return (mean_with - mean_without) / math.sqrt(pooled_var)


def benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    adjusted: list[float | None] = [None] * len(p_values)
    valid = [(index, value) for index, value in enumerate(p_values) if value is not None]
    if not valid:
        return adjusted
    ordered = sorted(valid, key=lambda pair: pair[1])
    total = len(ordered)
    previous = 1.0
    for rank_index in range(total - 1, -1, -1):
        index, p_value = ordered[rank_index]
        rank = rank_index + 1
        value = min(previous, p_value * total / rank)
        previous = value
        adjusted[index] = min(1.0, max(0.0, value))
    return adjusted


def lags_for_kind(kind: str) -> tuple[int, ...]:
    return COSMETIC_LAGS if kind == "kosmetyk" else FACTOR_LAGS


def lag_effect_label(diff: float | None) -> str:
    if diff is None:
        return "brak"
    if diff > 0:
        return "zły"
    if diff < 0:
        return "dobry"
    return "neutralny"


def compute_lag_stats(
    records: list[Record], factors: list[Factor], metric: str = "score"
) -> list[LagStats]:
    by_day: dict[date, list[Record]] = defaultdict(list)
    for record in records:
        by_day[record.day].append(record)
    if not by_day:
        return []

    days = sorted(by_day)
    day_values = {
        day: sum(record.value(metric) for record in day_records) / len(day_records)
        for day, day_records in by_day.items()
    }

    result: list[LagStats] = []
    for factor in factors:
        present_days = {
            day
            for day, day_records in by_day.items()
            if any(has_factor(record, factor) for record in day_records)
        }
        exposure = "cumulative_window" if factor.kind == "kosmetyk" else "exact_day"
        for lag_days in lags_for_kind(factor.kind):
            with_values: list[float] = []
            without_values: list[float] = []
            for outcome_day in days:
                if factor.kind == "kosmetyk":
                    window = [
                        outcome_day - timedelta(days=offset)
                        for offset in range(lag_days, 0, -1)
                    ]
                    available = [day for day in window if day in by_day]
                    if not available:
                        continue
                    active_days = sum(1 for day in available if day in present_days)
                    exposed = active_days * 2 >= len(available)
                else:
                    source_day = outcome_day - timedelta(days=lag_days)
                    if source_day not in by_day:
                        continue
                    exposed = source_day in present_days
                if exposed:
                    with_values.append(day_values[outcome_day])
                else:
                    without_values.append(day_values[outcome_day])

            if not with_values and not without_values:
                continue

            mean_with = mean_or_none(with_values)
            mean_without = mean_or_none(without_values)
            diff = (
                mean_with - mean_without
                if mean_with is not None and mean_without is not None
                else None
            )
            diff_percent = (
                (diff / mean_without) * 100.0
                if diff is not None and mean_without not in (None, 0)
                else None
            )
            p_raw = None
            if (
                len(with_values) >= MIN_LAG_GROUP_SIZE
                and len(without_values) >= MIN_LAG_GROUP_SIZE
            ):
                p_raw = safe_pvalue(
                    lambda: scipy_stats.mannwhitneyu(
                        with_values, without_values, alternative="two-sided"
                    ).pvalue
                )
            result.append(
                LagStats(
                    key=factor.key,
                    label=factor.label,
                    kind=factor.kind,
                    tag_id=factor.tag_id,
                    cosmetic_key=factor.cosmetic_key,
                    metric=metric,
                    lag_days=lag_days,
                    exposure=exposure,
                    with_values=with_values,
                    without_values=without_values,
                    n_with=len(with_values),
                    n_without=len(without_values),
                    mean_with=mean_with,
                    mean_without=mean_without,
                    diff=diff,
                    diff_percent=diff_percent,
                    cohens_d=cohens_d_value(with_values, without_values),
                    p_raw=p_raw,
                    p_adj=None,
                    significant=False,
                )
            )

    adjusted = benjamini_hochberg([item.p_raw for item in result])
    for item, p_adj in zip(result, adjusted):
        item.p_adj = p_adj
        item.significant = p_adj is not None and p_adj < 0.05
    return result


def format_p(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 0.001:
        return "< 0,001"
    return f"{value:.3f}".replace(".", ",")


def format_p_label(value: float | None) -> str:
    if value is None:
        return "p = —"
    if value < 0.001:
        return "p < 0,001"
    return f"p = {value:.3f}".replace(".", ",")


def significance_stars(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def sort_for_chart(items: list[FactorStats]) -> list[FactorStats]:
    return sorted(
        items,
        key=lambda item: (
            item.n_with == 0,
            -abs(item.diff) if item.diff is not None else 0.0,
        ),
    )


def plot_impact(
    stats_by_metric: dict[str, list[FactorStats]],
    output_path: Path,
    dataset_label: str,
    per_day: bool,
) -> None:
    from matplotlib.patches import Patch

    factor_lists = {
        metric: [s for s in sort_for_chart(stats) if s.n_with > 0]
        for metric, stats in stats_by_metric.items()
    }
    factor_count = max(len(items) for items in factor_lists.values())
    if factor_count == 0:
        print("[WARN] Brak czynników w danych - pomijam wykres wpływu.", file=sys.stderr)
        return

    fig, axes = plt.subplots(
        1, 2, figsize=(17, max(4.8, 1.05 * factor_count + 2.9))
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for ax, metric in zip(axes, ("score", "count")):
        _, metric_title = METRICS[metric]
        items = factor_lists[metric]
        labels = []
        for item in items:
            name = wrap_label(item.label, 42)
            if item.n_without > 0:
                counts = f"{item.n_with} dni z · {item.n_without} dni bez"
            else:
                counts = f"{item.n_with} dni (codziennie)"
            labels.append(f"{name}\n{counts}")

        y = np.arange(len(items))
        height = 0.36
        max_value = max(
            [0.0]
            + [
                value
                for item in items
                for value in (item.mean_with or 0.0, item.mean_without or 0.0)
            ]
        )
        axis_max = max_value * 1.9 if max_value > 0 else 1.0

        for index, item in enumerate(items):
            with_mean = item.mean_with or 0.0
            without_mean = item.mean_without or 0.0
            ax.barh(
                index - height / 2,
                with_mean,
                height=height,
                color=COLOR_WITH,
            )
            if item.n_without > 0:
                ax.barh(
                    index + height / 2,
                    without_mean,
                    height=height,
                    color=COLOR_WITHOUT,
                )
            ax.text(
                with_mean + axis_max * 0.012,
                index - height / 2,
                f"{with_mean:.2f}".replace(".", ",")
                if metric == "score"
                else f"{with_mean:.1f}".replace(".", ","),
                va="center",
                fontsize=9.5,
                color=COLOR_WITH,
                fontweight="bold",
            )
            if item.n_without > 0:
                ax.text(
                    without_mean + axis_max * 0.012,
                    index + height / 2,
                    f"{without_mean:.2f}".replace(".", ",")
                    if metric == "score"
                    else f"{without_mean:.1f}".replace(".", ","),
                    va="center",
                    fontsize=9.5,
                    color="#607d8b",
                )

            if item.n_without == 0:
                note = "codziennie\nbrak porównania"
                note_color = "#607d8b"
            elif item.diff is None or item.mannwhitney_p is None:
                note = "brak porównania"
                note_color = "#607d8b"
            else:
                delta = (
                    f"{item.diff:+.2f}" if metric == "score" else f"{item.diff:+.1f}"
                ).replace(".", ",")
                verdict = (
                    "różnica istotna"
                    if item.mannwhitney_p < 0.05
                    else "brak istotności"
                )
                note = f"{delta} · {plain_probability(item.mannwhitney_p)}\n{verdict}"
                if item.mannwhitney_p < 0.05:
                    note_color = COLOR_HIGH if item.diff > 0 else "#2e7d32"
                else:
                    note_color = "#607d8b"
            ax.text(
                axis_max * 0.99,
                index,
                note,
                va="center",
                ha="right",
                fontsize=9,
                color=note_color,
                linespacing=1.25,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, axis_max)
        ax.set_xlabel("Średnia wartość")
        ax.set_title(metric_title, fontsize=13, fontweight="bold", pad=12)
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_axisbelow(True)

    handles = [
        Patch(facecolor=COLOR_WITH, label=WITH_LABEL),
        Patch(facecolor=COLOR_WITHOUT, label=WITHOUT_LABEL),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
        fontsize=10.5,
    )
    sampling = "uśrednienie dzienne" if per_day else "pojedyncze analizy"
    fig.suptitle(
        "Porównanie wyników: dni z czynnikiem i bez niego\n"
        f"{subject_label(dataset_label)} · {sampling}",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.012,
        P_VALUE_NOTE,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#546e7a",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.89))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {output_path}")


def plot_distributions(
    stats_by_metric: dict[str, list[FactorStats]],
    output_path: Path,
    dataset_label: str,
) -> None:
    from matplotlib.lines import Line2D

    factor_lists = {
        metric: [s for s in sort_for_chart(stats) if s.n_with > 0]
        for metric, stats in stats_by_metric.items()
    }
    max_items = max((len(items) for items in factor_lists.values()), default=0)
    if max_items == 0:
        print("[WARN] Brak czynników w danych - pomijam wykres rozkładów.", file=sys.stderr)
        return

    fig, axes = plt.subplots(
        1, 2, figsize=(17, max(5.0, 1.25 * max_items + 3.0))
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    rng = np.random.default_rng(42)
    for ax, metric in zip(axes, ("score", "count")):
        _, metric_title = METRICS[metric]
        items = factor_lists[metric]
        if not items:
            ax.set_visible(False)
            continue

        for index, item in enumerate(items):
            if item.with_values:
                jitter = rng.uniform(-0.11, 0.11, len(item.with_values))
                ax.scatter(
                    item.with_values,
                    np.full(len(item.with_values), index - 0.17) + jitter,
                    s=13,
                    alpha=0.45,
                    color=COLOR_WITH,
                    zorder=2,
                )
            if item.without_values:
                jitter = rng.uniform(-0.11, 0.11, len(item.without_values))
                ax.scatter(
                    item.without_values,
                    np.full(len(item.without_values), index + 0.17) + jitter,
                    s=13,
                    alpha=0.40,
                    color="#90a4ae",
                    zorder=2,
                )
            if item.mean_with is not None:
                ax.scatter(
                    [item.mean_with],
                    [index - 0.17],
                    marker="D",
                    s=58,
                    color="#1e6f5c",
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=5,
                )
            if item.mean_without is not None:
                ax.scatter(
                    [item.mean_without],
                    [index + 0.17],
                    marker="D",
                    s=58,
                    color="#546e7a",
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=5,
                )
            if item.mean_with is not None and item.mean_without is not None:
                ax.plot(
                    [item.mean_with, item.mean_without],
                    [index - 0.17, index + 0.17],
                    color="#546e7a",
                    linewidth=0.9,
                    alpha=0.55,
                    zorder=1,
                )

        labels = [
            f"{wrap_label(item.label, 42)}\n{probability_verdict(item)}"
            for item in items
        ]
        ax.set_yticks(np.arange(len(items)))
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlabel("Wartość")
        ax.set_title(metric_title, fontsize=13, fontweight="bold", pad=12)
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_axisbelow(True)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_WITH,
            markersize=7,
            label="Pojedynczy dzień z czynnikiem / stosowaniem",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#90a4ae",
            markersize=7,
            label="Pojedynczy dzień bez czynnika / stosowania",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#37474f",
            markeredgecolor="white",
            markersize=7,
            label="Średnia",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(
        "Każdy punkt to jeden dzień - porównanie dni z czynnikiem i bez niego\n"
        f"{subject_label(dataset_label)}",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.012,
        P_VALUE_NOTE,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#546e7a",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {output_path}")


def plot_timeline(
    records: list[Record],
    output_path: Path,
    dataset_label: str,
) -> None:
    from matplotlib.lines import Line2D

    daily = build_daily_series(records)
    if not daily:
        return
    days = [entry["day"] for entry in daily]
    scores = [entry["score"] for entry in daily]

    fig, ax = plt.subplots(figsize=(14, 4.8))
    handles = []
    if days:
        rolling = _centered_rolling_mean(scores, window=4)
        ax.plot(
            days,
            rolling,
            color=COLOR_WITH,
            linewidth=2.8,
            label="Średnia krocząca 4 dni",
            zorder=3,
        )
        handles.append(
            Line2D([0], [0], color=COLOR_WITH, lw=2.8,
                   label="Średnia krocząca 4 dni")
        )
    ax.set_ylabel("Nasilenie trądziku (0-1)", fontsize=10)
    ax.set_xlabel("Data", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    max_score = max(scores) if scores else 0.1
    ax.set_ylim(-0.02, max(0.1, max_score * 1.25))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    ax.tick_params(axis="x", labelsize=9, rotation=30)
    if handles:
        ax.legend(
            handles=handles,
            loc="upper right",
            fontsize=9,
            framealpha=0.92,
        )
    fig.suptitle(
        "Nasilenie trądziku w czasie\n"
        f"{subject_label(dataset_label)}",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {output_path}")


def build_daily_series(records: list[Record]) -> list[dict[str, Any]]:
    """Grupuje obserwacje po dniu (średni score + rekordy dnia)."""
    by_day: dict[date, list[Record]] = defaultdict(list)
    for record in records:
        by_day[record.day].append(record)
    daily: list[dict[str, Any]] = []
    for day in sorted(by_day):
        items = by_day[day]
        daily.append(
            {
                "day": day,
                "score": sum(item.score for item in items) / len(items),
                "records": items,
            }
        )
    return daily


def bin_values_by_day(
    values_by_day: dict[date, float],
    start_day: date,
    window_days: int,
) -> list[tuple[date, float]]:
    """Uśrednia wartości w kolejnych oknach (jak aggregate_points w trend_charts)."""
    if window_days <= 1:
        return sorted((day, value) for day, value in values_by_day.items())

    bins: dict[int, list[tuple[date, float]]] = defaultdict(list)
    for day, value in values_by_day.items():
        index = (day - start_day).days // window_days
        bins[index].append((day, value))

    result: list[tuple[date, float]] = []
    for index in sorted(bins):
        items = bins[index]
        mean_ordinal = sum(day.toordinal() for day, _ in items) / len(items)
        mean_value = sum(value for _, value in items) / len(items)
        result.append((date.fromordinal(int(round(mean_ordinal))), mean_value))
    return result


def plot_factor_lines(
    records: list[Record],
    score_stats: list[FactorStats],
    output_path: Path,
    dataset_label: str,
    window_days: int = 4,
) -> None:
    """Wykres liniowy: nasilenie trądziku + udział dni z czynnikiem, panel na czynnik."""
    from matplotlib.lines import Line2D

    daily = build_daily_series(records)
    if not daily:
        return
    start_day = daily[0]["day"]
    items = [s for s in sort_for_chart(score_stats) if s.n_with > 0]
    if not items:
        print("[WARN] Brak czynników w danych - pomijam wykres liniowy.", file=sys.stderr)
        return

    score_values = {entry["day"]: entry["score"] for entry in daily}
    score_line = bin_values_by_day(score_values, start_day, window_days)

    fig, axes = plt.subplots(
        len(items), 1, figsize=(14, 2.75 * len(items) + 1.5), sharex=True, squeeze=False
    )
    axes_flat = axes.flatten()

    for ax, item in zip(axes_flat, items):
        intake_values = {
            entry["day"]: (
                1.0 if any(has_factor(record, item) for record in entry["records"]) else 0.0
            )
            for entry in daily
        }
        intake_line = bin_values_by_day(intake_values, start_day, window_days)

        ax.plot(
            [day for day, _ in score_line],
            [value for _, value in score_line],
            color=COLOR_WITH,
            linewidth=2.4,
            marker="o",
            markersize=3.8,
            label="Nasilenie trądziku (0-1)",
            zorder=3,
        )
        ax.fill_between(
            [day for day, _ in score_line],
            [value for _, value in score_line],
            color=COLOR_WITH,
            alpha=0.10,
        )
        ax.set_ylabel("Nasilenie trądziku (0-1)", color=COLOR_WITH)
        ax.tick_params(axis="y", labelcolor=COLOR_WITH)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

        ax_intake = ax.twinx()
        if item.kind == "kosmetyk":
            intake_label = "Udział dni ze stosowaniem"
            intake_ylabel = "Udział dni ze stosowaniem"
        else:
            intake_label = "Udział dni ze spożyciem"
            intake_ylabel = "Udział dni z czynnikiem"
        ax_intake.plot(
            [day for day, _ in intake_line],
            [value for _, value in intake_line],
            color="#e67e22",
            linewidth=2.1,
            marker="o",
            markersize=3.8,
            label=intake_label,
            zorder=4,
        )
        ax_intake.fill_between(
            [day for day, _ in intake_line],
            [value for _, value in intake_line],
            color="#e67e22",
            alpha=0.10,
        )
        ax_intake.set_ylim(-0.08, 1.12)
        ax_intake.set_yticks([0.0, 0.5, 1.0])
        ax_intake.set_yticklabels(["0%", "50%", "100%"])
        ax_intake.set_ylabel(intake_ylabel, color="#e67e22", fontsize=9.5)
        ax_intake.tick_params(axis="y", labelcolor="#e67e22", labelsize=9)

        ax.set_title(
            wrap_label(item.label, 90),
            fontsize=10.5,
            fontweight="bold",
            loc="left",
            pad=9,
        )

    axes_flat[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes_flat[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    for ax in axes_flat[:-1]:
        ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle(
        "Nasilenie trądziku a czynniki i kosmetyki\n"
        f"{subject_label(dataset_label)} · uśrednienie {window_days}-dniowe",
        fontsize=15,
        fontweight="bold",
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=COLOR_WITH,
            linewidth=2.4,
            marker="o",
            markersize=4,
            label="Nasilenie trądziku (0-1)",
        ),
        Line2D(
            [0],
            [0],
            color="#e67e22",
            linewidth=2.1,
            marker="o",
            markersize=4,
            label="Udział dni z czynnikiem / stosowaniem",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout(rect=(0, 0.01, 1, 0.90), h_pad=1.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {output_path}")


def plot_factor_lines_individual(
    records: list[Record],
    score_stats: list[FactorStats],
    output_dir: Path,
    dataset_label: str,
    window_days: int = 4,
) -> list[Path]:
    """Generuje osobny wykres liniowy dla każdego czynnika i kosmetyku."""
    from matplotlib.lines import Line2D

    daily = build_daily_series(records)
    if not daily:
        return []
    start_day = daily[0]["day"]
    items = [s for s in sort_for_chart(score_stats) if s.n_with > 0]
    score_values = {entry["day"]: entry["score"] for entry in daily}
    score_line = bin_values_by_day(score_values, start_day, window_days)
    saved: list[Path] = []

    for item in items:
        intake_values = {
            entry["day"]: (
                1.0 if any(has_factor(record, item) for record in entry["records"]) else 0.0
            )
            for entry in daily
        }
        intake_line = bin_values_by_day(intake_values, start_day, window_days)

        fig, ax = plt.subplots(figsize=(11, 3.8))
        ax.plot(
            [day for day, _ in score_line],
            [value for _, value in score_line],
            color=COLOR_WITH,
            linewidth=2.4,
            marker="o",
            markersize=3.8,
            label="Nasilenie trądziku (0-1)",
            zorder=3,
        )
        ax.fill_between(
            [day for day, _ in score_line],
            [value for _, value in score_line],
            color=COLOR_WITH,
            alpha=0.10,
        )
        ax.set_ylabel("Nasilenie trądziku (0-1)", color=COLOR_WITH)
        ax.tick_params(axis="y", labelcolor=COLOR_WITH)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

        ax_intake = ax.twinx()
        if item.kind == "kosmetyk":
            intake_label = "Udział dni ze stosowaniem"
        else:
            intake_label = "Udział dni ze spożyciem"
        ax_intake.plot(
            [day for day, _ in intake_line],
            [value for _, value in intake_line],
            color="#e67e22",
            linewidth=2.1,
            marker="o",
            markersize=3.8,
            label=intake_label,
            zorder=4,
        )
        ax_intake.fill_between(
            [day for day, _ in intake_line],
            [value for _, value in intake_line],
            color="#e67e22",
            alpha=0.10,
        )
        ax_intake.set_ylim(-0.08, 1.12)
        ax_intake.set_yticks([0.0, 0.5, 1.0])
        ax_intake.set_yticklabels(["0%", "50%", "100%"])
        ax_intake.set_ylabel(intake_label, color="#e67e22", fontsize=9.5)
        ax_intake.tick_params(axis="y", labelcolor="#e67e22", labelsize=9)

        ax.set_title(
            wrap_label(item.label, 90),
            fontsize=11.5,
            fontweight="bold",
            loc="left",
            pad=9,
        )
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
        ax.tick_params(axis="x", labelsize=9, rotation=30)

        fig.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color=COLOR_WITH,
                    linewidth=2.4,
                    marker="o",
                    markersize=4,
                    label="Nasilenie trądziku (0-1)",
                ),
                Line2D(
                    [0],
                    [0],
                    color="#e67e22",
                    linewidth=2.1,
                    marker="o",
                    markersize=4,
                    label=intake_label,
                ),
            ],
            loc="upper right",
            ncol=2,
            frameon=False,
            fontsize=9,
        )
        fig.suptitle(
            f"{subject_label(dataset_label)} · uśrednienie {window_days}-dniowe",
            fontsize=10,
            color="#455a64",
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        output_path = output_dir / factor_line_chart_filename(item.label, item.key)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(output_path)
        print(f"Zapisano wykres: {output_path}")
    return saved


def _centered_rolling_mean(values: list[float], window: int = 4) -> np.ndarray:
    """Średnia krocząca z dokładnie `window` punktów (centrowana, brzegi dopełniane)."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return arr
    if n < window:
        return np.asarray([arr.mean()] * n)
    means: list[float] = []
    for i in range(n):
        start = i - (window - 1) // 2
        if start < 0:
            start = 0
        if start + window > n:
            start = n - window
        means.append(float(arr[start:start + window].mean()))
    return np.asarray(means)


def plot_lag_profile(
    lag_stats: list[LagStats],
    output_path: Path,
    dataset_label: str,
) -> None:
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    if not lag_stats:
        print("[WARN] Brak danych do profilu opóźnień.", file=sys.stderr)
        return

    factor_info: dict[str, tuple[str, str]] = {}
    for item in lag_stats:
        factor_info.setdefault(item.key, (item.label, item.kind))
    kinds = [
        ("czynnik", "Czynniki (jedzenie, styl życia itp.)"),
        ("kosmetyk", "Kosmetyki"),
    ]
    by_kind: dict[str, list[str]] = defaultdict(list)
    for key, (_label, kind) in factor_info.items():
        by_kind[kind].append(key)

    def sort_key(key: str) -> tuple[int, float, str]:
        diffs = [
            abs(item.diff)
            for item in lag_stats
            if item.key == key and item.diff is not None
        ]
        return (0 if diffs else 1, -(max(diffs) if diffs else 0.0), key)

    for kind in by_kind:
        by_kind[kind].sort(key=sort_key)

    diffs_all = [abs(item.diff) for item in lag_stats if item.diff is not None]
    vmax = max(diffs_all + [0.05])
    cmap = LinearSegmentedColormap.from_list(
        "lag_effect", ["#2e7d32", "#ffffff", "#c62828"]
    )
    norm = Normalize(vmin=-vmax, vmax=vmax)

    max_rows = max((len(keys) for keys in by_kind.values()), default=1)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, max(4.2, max_rows * 0.78 + 2.8)),
        gridspec_kw={"width_ratios": [5, 3]},
    )
    axes_by_kind = {"czynnik": axes[0], "kosmetyk": axes[1]}
    lookup = {(item.key, item.lag_days): item for item in lag_stats}

    for kind, panel_title in kinds:
        ax = axes_by_kind[kind]
        keys = by_kind.get(kind, [])
        if not keys:
            ax.set_axis_off()
            continue
        lags = list(lags_for_kind(kind))
        ax.set_xlim(-0.5, len(lags) - 0.5)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_xticks(range(len(lags)))
        ax.set_xticklabels([str(lag) for lag in lags], fontsize=9.5)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels(
            [wrap_label(factor_info[key][0], 30) for key in keys],
            fontsize=8.5,
        )
        ax.set_title(panel_title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Opóźnienie [dni]", fontsize=9.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for row_idx, key in enumerate(keys):
            for col_idx, lag_days in enumerate(lags):
                item = lookup.get((key, lag_days))
                if item is None or item.diff is None:
                    ax.add_patch(
                        Rectangle(
                            (col_idx - 0.5, row_idx - 0.5),
                            1.0,
                            1.0,
                            facecolor="#eceff1",
                            edgecolor="#ffffff",
                            linewidth=1.5,
                        )
                    )
                    ax.text(
                        col_idx,
                        row_idx,
                        "-",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="#607d8b",
                    )
                    continue
                color = cmap(norm(item.diff))
                edge = "#212121" if item.significant else "#ffffff"
                linewidth = 1.9 if item.significant else 1.5
                ax.add_patch(
                    Rectangle(
                        (col_idx - 0.5, row_idx - 0.5),
                        1.0,
                        1.0,
                        facecolor=color,
                        edgecolor=edge,
                        linewidth=linewidth,
                    )
                )
                stars = significance_stars(item.p_adj)
                diff_text = f"{item.diff:+.2f}".replace(".", ",")
                label = f"{diff_text} {stars}".strip()
                text_color = (
                    "#ffffff"
                    if abs(item.diff) > vmax * 0.55
                    else "#212121"
                )
                ax.text(
                    col_idx,
                    row_idx,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    color=text_color,
                    fontweight="bold" if item.significant else "normal",
                )

    fig.suptitle(
        "Profil opóźnień: związek z nasileniem trądziku (acneScore)\n"
        f"{subject_label(dataset_label)}",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.89), w_pad=2.4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {output_path}")


def _round(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _num(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def write_lag_csv(lag_stats: list[LagStats], output_path: Path) -> None:
    fields = [
        "metric",
        "kind",
        "key",
        "label",
        "lag_days",
        "exposure",
        "n_with",
        "n_without",
        "mean_with",
        "mean_without",
        "diff",
        "diff_percent",
        "cohens_d",
        "p_raw",
        "p_adj",
        "significant",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in lag_stats:
            writer.writerow(
                {
                    "metric": item.metric,
                    "kind": item.kind,
                    "key": item.key,
                    "label": item.label,
                    "lag_days": item.lag_days,
                    "exposure": item.exposure,
                    "n_with": item.n_with,
                    "n_without": item.n_without,
                    "mean_with": _round(item.mean_with),
                    "mean_without": _round(item.mean_without),
                    "diff": _round(item.diff),
                    "diff_percent": _round(item.diff_percent),
                    "cohens_d": _round(item.cohens_d),
                    "p_raw": _round(item.p_raw, 6),
                    "p_adj": _round(item.p_adj, 6),
                    "significant": "true" if item.significant else "false",
                }
            )


def build_report_context(
    records: list[Record],
    score_stats: list[FactorStats],
    lag_stats: list[LagStats],
    dataset_label: str,
    per_day: bool,
    face_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    days = sorted({record.day for record in records})
    daily = build_daily_series(records)
    daily_scores = [entry["score"] for entry in daily]
    mean_score = mean_or_none(daily_scores)
    first_score = daily_scores[0] if daily_scores else None
    last_score = daily_scores[-1] if daily_scores else None
    change = (
        last_score - first_score
        if first_score is not None and last_score is not None
        else None
    )
    change_percent = (
        change / first_score * 100.0
        if change is not None and first_score not in (None, 0)
        else None
    )
    if change is None:
        trend = "brak danych"
    elif change > 0.02:
        trend = "wzrost"
    elif change < -0.02:
        trend = "spadek"
    else:
        trend = "brak wyraźnej zmiany"

    score_by_key = {item.key: item for item in score_stats if item.metric == "score"}
    lags_by_key: dict[str, list[LagStats]] = defaultdict(list)
    for item in lag_stats:
        lags_by_key[item.key].append(item)

    factors: list[dict[str, Any]] = []
    for key, base in score_by_key.items():
        lags = sorted(lags_by_key.get(key, []), key=lambda item: item.lag_days)
        factors.append(
            {
                "key": key,
                "label": base.label,
                "kind": base.kind,
                "line_chart": factor_line_chart_filename(base.label, key),
                "same_day": {
                    "n_with": base.n_with,
                    "n_without": base.n_without,
                    "mean_with": _num(base.mean_with),
                    "mean_without": _num(base.mean_without),
                    "diff": _num(base.diff),
                    "diff_percent": _num(base.diff_percent),
                    "cohens_d": _num(base.cohens_d),
                    "mannwhitney_p": _num(base.mannwhitney_p, 6),
                    "potential_effect": lag_effect_label(base.diff),
                },
                "lags": [
                    {
                        "lag_days": item.lag_days,
                        "exposure": item.exposure,
                        "n_with": item.n_with,
                        "n_without": item.n_without,
                        "mean_with": _num(item.mean_with),
                        "mean_without": _num(item.mean_without),
                        "diff": _num(item.diff),
                        "diff_percent": _num(item.diff_percent),
                        "cohens_d": _num(item.cohens_d),
                        "p_raw": _num(item.p_raw, 6),
                        "p_adj": _num(item.p_adj, 6),
                        "significant": item.significant,
                        "potential_effect": lag_effect_label(item.diff),
                    }
                    for item in lags
                ],
            }
        )

    orientation_rows: list[dict[str, Any]] = []
    if face_rows:
        by_orientation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in face_rows:
            by_orientation[row["orientation"]].append(row)
        for key in ("front", "left", "right", "unclassified"):
            subset = by_orientation.get(key, [])
            if not subset:
                continue
            orientation_rows.append(
                {
                    "orientation": key,
                    "label": analyze_faces_label(key),
                    "n_photos": len(subset),
                    "n_days": len({row["day"] for row in subset}),
                    "mean_score": _num(
                        mean_or_none([float(row["score"]) for row in subset])
                    ),
                    "mean_count": _num(
                        mean_or_none([float(row["count"]) for row in subset])
                    ),
                }
            )

    privacy_label = (
        "pacjent"
        if "@" in dataset_label or "ID pacjenta" in dataset_label
        else dataset_label
    )
    return {
        "schema_version": 1,
        "dataset": {
            "label": privacy_label,
            "n_observations": len(records),
            "n_days": len(days),
            "date_from": days[0].isoformat() if days else None,
            "date_to": days[-1].isoformat() if days else None,
            "unit": "średnia dzienna" if per_day else "pojedyncze analizy",
        },
        "overall": {
            "metric": "acneScore (0-1)",
            "mean_score": _num(mean_score),
            "first_score": _num(first_score),
            "last_score": _num(last_score),
            "min_score": _num(min(daily_scores) if daily_scores else None),
            "max_score": _num(max(daily_scores) if daily_scores else None),
            "change": _num(change),
            "change_percent": _num(change_percent),
            "trend": trend,
        },
        "factors": factors,
        "face_orientation": orientation_rows,
        "notes": [
            "Wyniki pokazują korelację, a nie przyczynowość.",
            "Czynniki: opóźnienia 1-5 dni po ekspozycji w dniu t.",
            "Kosmetyki: opóźnienia 7, 14 i 30 dni; ekspozycja skumulowana w oknie.",
            "p_adj to p po korekcie Benjamini-Hochberg; p_adj < 0,05 uznajemy za istotne.",
            "Brak porównania oznacza m.in. stosowanie codziennie w całym okresie.",
        ],
    }


def write_report_context(context: dict[str, Any], output_path: Path) -> None:
    import json

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(context, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_lag_summary_lines(lag_stats: list[LagStats]) -> list[str]:
    lines = [
        "=== Związek z opóźnieniem (acneScore) ===",
        "Czynniki: 1-5 dni po ekspozycji; kosmetyki: 7, 14, 30 dni (okno skumulowane).",
        "p_adj - p po korekcie Benjamini-Hochberg (wiele opóźnień i czynników).",
        "",
    ]
    significant = sorted(
        [item for item in lag_stats if item.significant],
        key=lambda item: (item.p_adj if item.p_adj is not None else 1.0, item.label),
    )
    if not significant:
        lines.append("Brak istotnych statystycznie związków po korekcie BH.")
        lines.append("")
        return lines
    lines.append(
        f"{'Czynnik / kosmetyk':<34} {'opóź.':>6} {'n z':>4} {'n bez':>5} "
        f"{'różnica':>9} {'d Cohena':>9} {'p_raw':>8} {'p_adj':>8}"
    )
    for item in significant:
        diff_text = "—" if item.diff is None else f"{item.diff:+.2f}"
        d_text = "—" if item.cohens_d is None else f"{item.cohens_d:+.2f}"
        lines.append(
            f"{summary_label_from_lag(item):<34} {item.lag_days:>5}d {item.n_with:>4} "
            f"{item.n_without:>5} {diff_text:>9} {d_text:>9} "
            f"{format_p(item.p_raw):>8} {format_p(item.p_adj):>8}"
        )
    lines.append("")
    return lines


def summary_label_from_lag(item: LagStats) -> str:
    return f"{item.label} [K]" if item.kind == "kosmetyk" else item.label


def write_csv(all_stats: list[FactorStats], output_path: Path) -> None:
    fields = [
        "metric",
        "kind",
        "key",
        "label",
        "n_with",
        "n_without",
        "mean_with",
        "mean_without",
        "median_with",
        "median_without",
        "std_with",
        "std_without",
        "diff",
        "diff_percent",
        "cohens_d",
        "mannwhitney_p",
        "welch_p",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in all_stats:
            writer.writerow(
                {
                    "metric": item.metric,
                    "kind": item.kind,
                    "key": item.key,
                    "label": item.label,
                    "n_with": item.n_with,
                    "n_without": item.n_without,
                    "mean_with": _round(item.mean_with),
                    "mean_without": _round(item.mean_without),
                    "median_with": _round(item.median_with),
                    "median_without": _round(item.median_without),
                    "std_with": _round(item.std_with),
                    "std_without": _round(item.std_without),
                    "diff": _round(item.diff),
                    "diff_percent": _round(item.diff_percent),
                    "cohens_d": _round(item.cohens_d),
                    "mannwhitney_p": _round(item.mannwhitney_p, 6),
                    "welch_p": _round(item.welch_p, 6),
                }
            )


def _face_orientation_rows(
    db_path: Path,
    email: str | None,
    user_id: str | None,
    output_dir: Path,
    recompute: bool = False,
) -> list[dict[str, Any]]:
    """Zwraca ujęcia twarzy z analiz (cache face_orientation.csv, liczony przez analyze_faces)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analyze_faces

    try:
        rows, _label = analyze_faces.collect_records(
            db_path,
            email,
            user_id,
            output_dir,
            recompute=recompute,
            verbose=True,
        )
    except Exception as exc:
        print(f"[WARN] Nie udało się wczytać ujęć twarzy: {exc}", file=sys.stderr)
        return []
    return rows


FACE_ORIENTATION_COLORS = {
    "all": "#263238",
    "front": "#368b78",
    "left": "#2a6fdb",
    "right": "#e67e22",
}


def plot_face_orientation_timeline(
    face_rows: list[dict[str, Any]],
    output_path: Path,
    dataset_label: str,
    window_days: int = 4,
    include_sides: bool = True,
) -> None:
    """Nasilenie trądziku w czasie: ogółem + osobno przód / profil lewy / profil prawy."""
    if not face_rows:
        print(
            "[WARN] Brak danych o ujęciu twarzy - pomijam wykres ujęć.",
            file=sys.stderr,
        )
        return

    from matplotlib.lines import Line2D

    days = sorted({row["day"] for row in face_rows})
    start_day = days[0]
    min_day, max_day = days[0], days[-1]

    overall_by_day: dict[date, list[float]] = defaultdict(list)
    for row in face_rows:
        overall_by_day[row["day"]].append(float(row["score"]))
    overall_values = {
        day: sum(values) / len(values) for day, values in overall_by_day.items()
    }
    overall_line = bin_values_by_day(overall_values, start_day, window_days)

    groups: list[tuple[str, list[dict[str, Any]]]] = [
        ("all", face_rows),
        ("front", [r for r in face_rows if r["orientation"] == "front"]),
        ("left", [r for r in face_rows if r["orientation"] == "left"]),
        ("right", [r for r in face_rows if r["orientation"] == "right"]),
    ]
    if not include_sides:
        groups = groups[:1]

    fig, ax = plt.subplots(figsize=(13.5, 5.4))

    max_value = max([value for _day, value in overall_line] + [0.1])
    for key, subset in groups:
        if key == "all":
            line = overall_line
            label = f"Ogółem (zdjęcia: {len(subset)})"
            color = FACE_ORIENTATION_COLORS["all"]
            width = 2.7
            marker_size = 4.2
            zorder = 5
            linestyle = "-"
        else:
            by_day: dict[date, list[float]] = defaultdict(list)
            for row in subset:
                by_day[row["day"]].append(float(row["score"]))
            if not by_day:
                continue
            values = {day: sum(items) / len(items) for day, items in by_day.items()}
            line = bin_values_by_day(values, start_day, window_days)
            mean_score = sum(float(r["score"]) for r in subset) / len(subset)
            label = (
                f"{analyze_faces_label(key)} (zdjęcia: {len(subset)}, "
                f"śr. {mean_score:.2f})".replace(".", ",")
            )
            max_value = max(max_value, max(value for _day, value in line))
            color = FACE_ORIENTATION_COLORS[key]
            width = 1.9
            marker_size = 3.4
            zorder = 3
            linestyle = "-"

        ax.plot(
            [day for day, _ in line],
            [value for _, value in line],
            color=color,
            linewidth=width,
            marker="o",
            markersize=marker_size,
            label=label,
            zorder=zorder,
            linestyle=linestyle,
            alpha=0.95,
        )

    ax.set_ylabel("Nasilenie trądziku (0-1)", fontsize=10.5)
    ax.set_ylim(0.0, min(1.0, max(0.55, max_value * 1.28)))
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    ax.set_xlim(min_day, max_day)
    ax.legend(loc="upper right", fontsize=9.2, framealpha=0.92)

    if include_sides:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import analyze_faces

        p_value = analyze_faces.orientation_p_value(face_rows)
        p_text = plain_probability(p_value)
        if p_value is not None and p_value < 0.05:
            p_text += " - różnica istotna"
        elif p_value is not None:
            p_text += " - brak istotności"
        title = (
            "Nasilenie trądziku w czasie - ogółem i wg ujęcia twarzy\n"
            f"{subject_label(dataset_label)} · uśrednienie {window_days}-dniowe"
        )
        side_note = (
            f"Różnica między ujęciami (przód / lewy / prawy, test Kruskala-Wallisa): {p_text}\n"
            "Uwaga: poszczególne ujęcia pokazują różne części twarzy, więc różnice między ujęciami "
            "mogą częściowo wynikać z geometrii zdjęcia, a nie z rzeczywistego nasilenia trądziku."
        )
    else:
        title = (
            "Nasilenie trądziku w czasie - ogółem\n"
            f"{subject_label(dataset_label)} · uśrednienie {window_days}-dniowe"
        )
        side_note = ""

    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12)
    fig.text(0.5, 0.012, P_VALUE_NOTE, ha="center", va="bottom", fontsize=8.8, color="#546e7a")
    if side_note:
        fig.text(
            0.5,
            0.085,
            side_note,
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#455a64",
            linespacing=1.35,
        )
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout(rect=(0, 0.16 if side_note else 0.06, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres: {output_path}")


def analyze_faces_label(key: str) -> str:
    return {
        "front": "Przód",
        "left": "Profil lewy",
        "right": "Profil prawy",
        "unclassified": "Nierozpoznane",
    }.get(key, key)


def build_face_summary_lines(face_rows: list[dict[str, Any]]) -> list[str]:
    if not face_rows:
        return []
    by_orientation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in face_rows:
        by_orientation[row["orientation"]].append(row)
    lines = ["=== Ujęcie twarzy (bez zmian w backendzie) ==="]
    lines.append(
        f"{'Ujęcie':<18} {'zdjęcia':>8} {'śr. nasilenie':>14} {'śr. liczba zmian':>17}"
    )
    for key in ("front", "left", "right", "unclassified"):
        subset = by_orientation.get(key, [])
        if not subset:
            continue
        mean_score = sum(r["score"] for r in subset) / len(subset)
        mean_count = sum(r["count"] for r in subset) / len(subset)
        lines.append(
            f"{analyze_faces_label(key):<18} {len(subset):>8} "
            f"{mean_score:>14.2f} {mean_count:>17.1f}"
        )
    p_value = None
    try:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import analyze_faces

        p_value = analyze_faces.orientation_p_value(face_rows)
    except Exception:
        pass
    lines.append(
        "Różnica nasilenia między ujęciami (Kruskal-Wallis): "
        + plain_probability(p_value)
    )
    lines.append(
        "Uwaga: poszczególne ujęcia pokazują różne części twarzy, więc porównanie ujęć może "
        "częściowo odzwierciedlać geometrię zdjęcia, a nie rzeczywiste nasilenie trądziku."
    )
    lines.append(
        "Profil lewy/prawy = strona twarzy pacjenta widoczna na zdjęciu."
    )
    lines.append("")
    return lines


def build_summary_lines(
    records: list[Record],
    all_stats: list[FactorStats],
    dataset_label: str,
    per_day: bool,
    face_rows: list[dict[str, Any]] | None = None,
    lag_stats: list[LagStats] | None = None,
) -> list[str]:
    days = sorted({r.day for r in records})
    sampling = (
        "średnia dzienna (wielokrotne analizy z dnia uśrednione)"
        if per_day
        else "pojedyncze analizy"
    )
    lines = [
        "Analiza wpływu czynników i kosmetyków na nasilenie trądziku",
        f"Dane: {dataset_label}",
        f"Próba: {len(records)} obserwacji, dni: {len(days)}, zakres: {days[0].isoformat()} - {days[-1].isoformat()}",
        f"Jednostka próby: {sampling}",
        "",
    ]

    for metric, (_, metric_title) in METRICS.items():
        lines.append(f"=== {metric_title} ===")
        items = [s for s in all_stats if s.metric == metric]
        items = sorted(
            items,
            key=lambda item: (
                item.n_with == 0,
                -abs(item.diff) if item.diff is not None else 0.0,
            ),
        )
        label_width = max(
            [28] + [len(summary_label(item)) for item in items]
        )
        lines.append(
            f"{'Czynnik / kosmetyk':<{label_width}} {'n z':>4} {'n bez':>5} {'śr. z':>8} {'śr. bez':>8} "
            f"{'różnica':>9} {'zmiana %':>9} {'d Cohena':>9} {'p (MW)':>9}"
        )
        absent: list[str] = []
        for item in items:
            if item.n_with == 0:
                absent.append(summary_label(item))
                continue
            diff_text = "—" if item.diff is None else f"{item.diff:+.2f}"
            percent_text = (
                "—" if item.diff_percent is None else f"{item.diff_percent:+.1f}%"
            )
            d_text = "—" if item.cohens_d is None else f"{item.cohens_d:+.2f}"
            mean_with_text = (
                "—" if item.mean_with is None else f"{item.mean_with:.2f}"
            )
            mean_without_text = (
                "—" if item.mean_without is None else f"{item.mean_without:.2f}"
            )
            p_text = (
                "—"
                if item.mannwhitney_p is None
                else (
                    format_p(item.mannwhitney_p)
                    + " "
                    + significance_stars(item.mannwhitney_p)
                ).strip()
            )
            lines.append(
                f"{summary_label(item):<{label_width}} {item.n_with:>4} {item.n_without:>5} "
                f"{mean_with_text:>8} {mean_without_text:>8} "
                f"{diff_text:>9} {percent_text:>9} {d_text:>9} {p_text:>9}"
            )
        if not any(item.n_with > 0 for item in items):
            lines.append("  (brak czynników w danych)")
        daily_only = [
            summary_label(item)
            for item in items
            if item.n_with > 0 and item.n_without == 0
        ]
        if daily_only:
            lines.append(
                "  Stosowane codziennie w całym okresie (brak dnia bez - brak porównania): "
                + ", ".join(daily_only)
            )
        if absent:
            lines.append("  Brak obserwacji: " + ", ".join(absent))
        lines.append("")

    lines.extend(
        [
            "Legenda:",
            "  [K] — kosmetyk (aktywne dni wg startDate/endDate/częstotliwość w kalendarzu aplikacji).",
            "  p (MW) — dwustronny test Manna-Whitneya różnicy rozkładów (nieparametryczny).",
            "  d Cohena — wielkość efektu (0.2 mały, 0.5 średni, 0.8 duży).",
            "  * p<0.05, ** p<0.01, *** p<0.001.",
            "",
            "Uwaga: wyniki pokazują korelację, a nie przyczynowość. Przy małej liczbie",
            "obserwacji i wielu porównywanych czynnikach część istotnych wyników może być przypadkowa.",
        ]
    )
    if lag_stats:
        lines.append("")
        lines.extend(build_lag_summary_lines(lag_stats))
    if face_rows:
        lines.append("")
        lines.extend(build_face_summary_lines(face_rows))
    return lines


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Analiza wpływu czynników (tagów) i kosmetyków na nasilenie trądziku + wykresy PNG."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Ścieżka do pliku SQLite derma.db.")
    parser.add_argument("--email", default=None, help="E-mail użytkownika (np. zuza.z@example.com).")
    parser.add_argument("--user-id", default=None, help="GUID użytkownika (alternatywa dla --email).")
    parser.add_argument(
        "--per-analysis",
        action="store_true",
        help="Licz pojedyncze analizy zamiast średniej dziennej.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Katalog na wykresy i pliki wynikowe.",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        default=4,
        help="Okno uśredniania dla wykresu liniowego (domyślnie 4 dni, jak w trend_charts).",
    )
    parser.add_argument(
        "--no-face-sides",
        action="store_true",
        help="Na wykresie ujęcia twarzy pokaż tylko linię ogólną (bez podziału na przód/lewy/prawy).",
    )
    parser.add_argument(
        "--recompute-faces",
        action="store_true",
        help="Ponownie wyznacz ujęcia twarzy dla analiz (ignoruj cache face_orientation.csv).",
    )
    parser.add_argument(
        "--all-charts",
        action="store_true",
        help="Generuj też dodatkowe wykresy: factor_impact, factor_distributions, face_orientation_timeline.",
    )
    args = parser.parse_args()

    if args.window_days < 1:
        parser.error("--window-days musi być liczbą całkowitą >= 1.")

    per_day = not args.per_analysis
    records, dataset_label, cosmetic_names = load_records(
        Path(args.db), args.email, args.user_id, per_day=per_day
    )
    factors = build_factors(cosmetic_names)
    if cosmetic_names:
        print(
            "Kosmetyki w analizie: " + ", ".join(sorted(cosmetic_names.values()))
        )
    else:
        print("Kosmetyki w analizie: brak (konto nie ma dodanych kosmetyków).")

    stats_by_metric: dict[str, list[FactorStats]] = {
        metric: compute_factor_stats(records, metric, factors) for metric in METRICS
    }
    all_stats = [item for metric in METRICS for item in stats_by_metric[metric]]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.all_charts:
        plot_impact(stats_by_metric, output_dir / "factor_impact.png", dataset_label, per_day)
        plot_distributions(
            stats_by_metric, output_dir / "factor_distributions.png", dataset_label
        )

    plot_timeline(
        records,
        output_dir / "factor_timeline.png",
        dataset_label,
    )
    plot_factor_lines(
        records,
        stats_by_metric["score"],
        output_dir / "factor_lines.png",
        dataset_label,
        window_days=args.window_days,
    )
    plot_factor_lines_individual(
        records,
        stats_by_metric["score"],
        output_dir,
        dataset_label,
        window_days=args.window_days,
    )
    lag_stats = compute_lag_stats(records, factors, metric="score")
    plot_lag_profile(
        lag_stats,
        output_dir / "factor_lag_profile.png",
        dataset_label,
    )

    face_rows = _face_orientation_rows(
        Path(args.db),
        args.email,
        args.user_id,
        output_dir,
        recompute=args.recompute_faces,
    )
    if args.all_charts:
        plot_face_orientation_timeline(
            face_rows,
            output_dir / "face_orientation_timeline.png",
            dataset_label,
            window_days=args.window_days,
            include_sides=not args.no_face_sides,
        )

    csv_path = output_dir / "factor_stats.csv"
    write_csv(all_stats, csv_path)
    print(f"Zapisano dane:   {csv_path}")

    lag_csv_path = output_dir / "factor_lag_stats.csv"
    write_lag_csv(lag_stats, lag_csv_path)
    print(f"Zapisano lagi:   {lag_csv_path}")

    context = build_report_context(
        records,
        stats_by_metric["score"],
        lag_stats,
        dataset_label,
        per_day,
        face_rows=face_rows,
    )
    context_path = output_dir / "factor_report_context.json"
    write_report_context(context, context_path)
    print(f"Zapisano kontekst: {context_path}")

    summary_lines = build_summary_lines(
        records,
        all_stats,
        dataset_label,
        per_day,
        face_rows=face_rows,
        lag_stats=lag_stats,
    )
    summary_text = "\n".join(summary_lines)
    summary_path = output_dir / "factor_summary.txt"
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    print(f"Zapisano opis:   {summary_path}")
    print()
    print(summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
