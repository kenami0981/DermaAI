#!/usr/bin/env python3
"""Wspólne funkcje raportu: szablon, walidacja, wykresy i interpretacje.

Korzysta z tego scripts/generate_ollama_report.py.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_CONTEXT = PROJECT_ROOT / "reports" / "factor_report_context.json"
DISCLAIMER = "To podsumowanie statystyczne, a nie diagnoza ani zalecenie leczenia."
REPORT_CHARTS = (
    ("factor_lag_profile.png", "Kiedy widać związek z nasileniem trądziku"),
    ("factor_timeline.png", "Jak zmieniało się nasilenie trądziku w czasie"),
    ("face_heatmap_front.png", "Zmiany na twarzy - przód"),
    ("face_heatmap_left.png", "Zmiany na twarzy - profil lewy"),
    ("face_heatmap_right.png", "Zmiany na twarzy - profil prawy"),
)
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
BANNED_PHRASES = (
    "powoduje trądzik",
    "wywołuje trądzik",
    "leczy trądzik",
    "diagnozuję",
    "przepisuję lek",
)

def load_context(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(
            f"Nie znaleziono kontekstu: {path}\n"
            "Najpierw uruchom scripts/analyze_factors.py."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(number) or math.isinf(number):
        return "—"
    return f"{number:.{digits}f}".replace(".", ",")


def _format_percent(value: Any, digits: int = 0) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(number) or math.isinf(number):
        return "—"
    return f"{number * 100:.{digits}f}%".replace(".", ",")


def _format_p(value: Any) -> str:
    if value is None:
        return "brak porównania"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "brak porównania"
    if number < 0.001:
        return "p_adj < 0,001"
    return f"p_adj = {number:.3f}".replace(".", ",")


def _trend_label(trend: Any) -> str:
    return {
        "spadek": "widać wyraźną poprawę",
        "wzrost": "widać lekkie pogorszenie",
        "brak wyraźnej zmiany": "nie widać większych zmian",
        "brak danych": "brak danych do porównania",
    }.get(str(trend), str(trend))


def _effect_phrase(diff: Any) -> str:
    try:
        number = float(diff)
    except (TypeError, ValueError):
        return "trudno jednoznacznie ocenić"
    if number > 0:
        return "może mieć zły wpływ"
    if number < 0:
        return "może mieć dobry wpływ"
    return "nie widać wyraźnego wpływu"


def _lag_phrase(lag_days: Any) -> str:
    if str(lag_days) == "1":
        return "już po 1 dniu"
    return f"po {lag_days} dniach"


def _change_phrase(diff: Any) -> str:
    try:
        number = float(diff)
    except (TypeError, ValueError):
        return "nieznacznie"
    amount = _format_percent(abs(number)).rstrip("%")
    points = int(round(abs(number) * 100))
    if points == 1:
        unit = "punkt procentowy"
    elif points % 10 in (2, 3, 4) and not 12 <= points % 100 <= 14:
        unit = "punkty procentowe"
    else:
        unit = "punktów procentowych"
    if number > 0:
        return f"o {amount} {unit} wyższe"
    if number < 0:
        return f"o {amount} {unit} niższe"
    return "takie samo"


def _date_pl(iso_date: Any) -> str:
    text = str(iso_date or "")
    parts = text.split("-")
    if len(parts) == 3:
        return f"{parts[2]}.{parts[1]}.{parts[0]}"
    return text or "—"


def _significant_lags(factor: dict[str, Any]) -> list[dict[str, Any]]:
    lags = [
        lag
        for lag in factor.get("lags", [])
        if lag.get("significant") is True and lag.get("p_adj") is not None
    ]
    return sorted(lags, key=lambda lag: float(lag["p_adj"]))


def build_template_report(context: dict[str, Any]) -> str:
    dataset = context.get("dataset", {})
    overall = context.get("overall", {})
    date_from = _date_pl(dataset.get("date_from"))
    date_to = _date_pl(dataset.get("date_to"))
    lines = ["# Twoje krótkie podsumowanie", ""]
    lines.append(
        f"Przeanalizowaliśmy {dataset.get('n_days', '—')} dni Twoich zdjęć i zapisków "
        f"z okresu od {date_from} do {date_to}. Nasilenie trądziku podajemy w procentach: "
        "0% oznacza skórę bez widocznych zmian, a 100% - bardzo duże zmiany."
    )
    lines.append("")
    lines.append(
        f"Średnio Twoje nasilenie wyniosło {_format_percent(overall.get('mean_score'))}. "
        f"Na początku było to {_format_percent(overall.get('first_score'))}, "
        f"a na końcu {_format_percent(overall.get('last_score'))} - "
        f"{_trend_label(overall.get('trend'))}."
    )
    lines.append("")
    lines.append("## Co mogło mieć zły lub dobry wpływ")
    lines.append("")

    factors = context.get("factors", [])
    report_lines: list[str] = []
    for factor in factors:
        significant = _significant_lags(factor)
        if not significant:
            continue
        best = significant[0]
        lag_days = best.get("lag_days")
        diff = best.get("diff")
        report_lines.append(
            f"- **{factor.get('label', 'czynnik')}** {_effect_phrase(diff)}. "
            f"{_lag_phrase(lag_days).capitalize()} od jego wystąpienia "
            f"nasilenie trądziku było średnio {_change_phrase(diff)} niż zwykle."
        )
    if report_lines:
        lines.extend(report_lines[:8])
        if len(report_lines) > 8:
            lines.append(
                f"- W danych widać jeszcze {len(report_lines) - 8} innych "
                "wyraźnych zależności - szczegóły znajdziesz w pełnych wynikach."
            )
    else:
        lines.append(
            "W Twoich danych nie znaleźliśmy niczego, co wyróżniałoby się na tyle "
            "mocno, żeby można było mówić o wyraźnym złym lub dobrym wpływie. "
            "To dobry znak - żaden z czynników ani kosmetyków nie odstawał wyraźnie "
            "od pozostałych."
        )

    no_comparison = []
    for factor in factors:
        lags = factor.get("lags", [])
        if lags and all(lag.get("n_without", 0) == 0 for lag in lags):
            no_comparison.append(str(factor.get("label", "")))
    if no_comparison:
        lines.append("")
        lines.append(
            "Niektóre kosmetyki były stosowane codziennie przez cały analizowany okres "
            "(" + ", ".join(no_comparison) + "). Nie mieliśmy więc z czym ich porównać "
            "i nie oceniamy ich wpływu."
        )

    faces = context.get("face_orientation", [])
    if faces:
        face_parts = [
            f"{str(item.get('label', item.get('orientation', ''))).lower()}: "
            f"{_format_percent(item.get('mean_score'))}"
            for item in faces
        ]
        if face_parts:
            lines.append("")
            lines.append(
                "Dla porównania, zdjęcia z różnych ujęć wypadły podobnie - "
                "średnie nasilenie wyniosło: " + ", ".join(face_parts) + "."
            )

    lines.extend(
        [
            "",
            "## Pamiętaj",
            "To podsumowanie pokazuje związki, a nie dowody. Wyniki mówią, co w Twoich "
            "danych występowało razem z większym lub mniejszym nasilieniem trądziku, "
            "ale nie przesądzają, że coś bezpośrednio powoduje poprawę lub pogorszenie.",
            "",
            DISCLAIMER,
        ]
    )
    return "\n".join(lines) + "\n"


def _is_factor_line_chart(filename: str) -> bool:
    return filename == "factor_lines.png" or filename.startswith("factor_line_")


def _chart_reading_help(filename: str) -> str:
    if filename == "factor_lag_profile.png":
        return (
            "Każdy wiersz to jeden czynnik lub kosmetyk, a kolumna to liczba dni "
            "opóźnienia. Czerwone pole oznacza wyższe nasilenie po kontakcie "
            "(może mieć zły wpływ), zielone - niższe (może mieć dobry wpływ). "
            "Gwiazdki oznaczają wyniki wyraźne statystycznie, a szare pola - brak "
            "porównania lub zbyt małą próbę. Wartość 0,10 na wykresie to 10 punktów "
            "procentowych."
        )
    if filename == "factor_timeline.png":
        return (
            "Zielona linia to średnia krocząca z 4 dni - wygładza krótkie wahania "
            "i pokazuje ogólny kierunek zmian. Opadająca linia oznacza poprawę, "
            "a rosnąca pogorszenie."
        )
    if _is_factor_line_chart(filename):
        return (
            "Każdy wykres dotyczy jednego czynnika lub kosmetyku. Zielona linia "
            "pokazuje nasilenie trądziku (oś lewa, 0-1, czyli 0-100%), a "
            "pomarańczowa - jak często dany czynnik występował lub kosmetyk był "
            "stosowany (oś prawa, 0-100%). Obie linie są uśrednione w 4-dniowych "
            "oknach. Warto patrzeć, czy po wzroście pomarańczowej linii zielona "
            "zmienia się chwilę później - ale pojedyncze punkty mogą być przypadkowe."
        )
    if filename.startswith("face_heatmap_"):
        return (
            "Na trzech obrazkach obok siebie widać od lewej: profil lewy, przód "
            "i profil prawy. Czerwone miejsca pokazują, jak często w danym punkcie "
            "twarzy wykrywano zmiany trądzikowe - im ciemniejszy czerwony, tym "
            "częściej. Pod kolorami widać delikatne zdjęcie twarzy, które pomaga "
            "zorientować się, w których miejscach pojawiały się zmiany. "
            "Porównanie trzech ujęć pokazuje, gdzie zmiany były najbardziej widoczne."
        )
    return ""


def _chart_data_summary(filename: str, context: dict[str, Any]) -> str:
    if filename == "factor_lag_profile.png":
        examples: list[str] = []
        for factor in context.get("factors", []):
            lags = [
                lag
                for lag in factor.get("lags", [])
                if lag.get("significant") is True and lag.get("diff") is not None
            ]
            if not lags:
                continue
            best = sorted(lags, key=lambda lag: float(lag.get("p_adj") or 1.0))[0]
            diff = best.get("diff")
            examples.append(
                f"**{factor.get('label', 'czynnik')}** {_effect_phrase(diff)} "
                f"({_lag_phrase(best.get('lag_days'))} nasilenie było "
                f"{_change_phrase(diff)})"
            )
        if examples:
            return "Widać m.in.: " + "; ".join(examples[:3]) + "."
        return (
            "W Twoich danych żaden czynnik ani kosmetyk nie wyróżnia się "
            "wyraźnie na tle pozostałych."
        )

    if filename == "factor_timeline.png":
        overall = context.get("overall", {})
        return (
            f"{_trend_label(overall.get('trend'))}, od "
            f"{_format_percent(overall.get('first_score'))} na początku do "
            f"{_format_percent(overall.get('last_score'))} na końcu "
            f"(średnio {_format_percent(overall.get('mean_score'))})."
        )

    if _is_factor_line_chart(filename):
        return ""

    if filename.startswith("face_heatmap_"):
        faces = [
            row
            for row in context.get("face_orientation", [])
            if row.get("mean_score") is not None
        ]
        if not faces:
            return ""
        top = max(faces, key=lambda row: float(row["mean_score"]))
        low = min(faces, key=lambda row: float(row["mean_score"]))
        return (
            f"Najwyższe średnie nasilenie widać na ujęciu: "
            f"{str(top.get('label', top.get('orientation', ''))).lower()} "
            f"({_format_percent(top.get('mean_score'))}), a najniższe: "
            f"{str(low.get('label', low.get('orientation', ''))).lower()} "
            f"({_format_percent(low.get('mean_score'))})."
        )

    return ""


def _factor_line_summary(factor: dict[str, Any]) -> str:
    same_day = factor.get("same_day") or {}
    try:
        n_with = int(same_day.get("n_with") or 0)
        n_without = int(same_day.get("n_without") or 0)
    except (TypeError, ValueError):
        return ""
    if n_with <= 0:
        return ""

    kind = factor.get("kind")
    if n_without <= 0:
        if kind == "kosmetyk":
            return (
                f"Kosmetyk był stosowany we wszystkich {n_with} dniach analizy. "
                "Nie było dnia bez niego, więc nie da się porównać i nie oceniamy wpływu."
            )
        return (
            f"Czynnik występował we wszystkich {n_with} dniach analizy. "
            "Nie było dnia bez niego, więc nie da się porównać i nie oceniamy wpływu."
        )

    mean_with = same_day.get("mean_with")
    mean_without = same_day.get("mean_without")
    diff = same_day.get("diff")
    if mean_with is None or mean_without is None or diff is None:
        return ""

    total = n_with + n_without
    if kind == "kosmetyk":
        occurrence = f"Kosmetyk był stosowany w {n_with} z {total} dni"
    else:
        occurrence = f"Czynnik występował w {n_with} z {total} dni"
    sentence = (
        f"{occurrence}. Średnie nasilenie w tych dniach wyniosło "
        f"{_format_percent(mean_with)}, a bez niego {_format_percent(mean_without)} "
        f"({_change_phrase(diff)})."
    )

    p_value = same_day.get("mannwhitney_p")
    try:
        p_number = float(p_value) if p_value is not None else None
    except (TypeError, ValueError):
        p_number = None

    if n_with < 5:
        sentence += " To bardzo mało dni, więc trudno wyciągać z tego wnioski."
    elif p_number is not None and p_number < 0.05:
        sentence += f" Wynik jest wyraźny statystycznie - {_effect_phrase(diff)}."
    elif p_number is not None:
        sentence += " Nie widać tu wyraźnego związku."
    return sentence


def _factor_sort_key(factor: dict[str, Any]) -> tuple[bool, float]:
    same_day = factor.get("same_day") or {}
    try:
        n_with = int(same_day.get("n_with") or 0)
    except (TypeError, ValueError):
        n_with = 0
    diff = same_day.get("diff")
    try:
        abs_diff = abs(float(diff)) if diff is not None else 0.0
    except (TypeError, ValueError):
        abs_diff = 0.0
    return (n_with == 0, -abs_diff)


def build_charts_section(
    charts_dir: Path, context: dict[str, Any] | None = None
) -> str:
    context = context or {}
    lines: list[str] = []
    face_charts: list[tuple[str, str]] = []

    for filename, caption in REPORT_CHARTS:
        if not (charts_dir / filename).is_file():
            continue
        if filename.startswith("face_heatmap_"):
            face_charts.append((filename, caption))
            continue

        lines.extend(["", f"### {caption}", "", f"![{caption}]({filename})"])

        reading = _chart_reading_help(filename)
        if reading:
            lines.extend(["", f"**Jak to czytać:** {reading}"])

        summary = _chart_data_summary(filename, context)
        if summary:
            lines.extend(["", f"**Co widać w Twoich danych:** {summary}"])

    factor_lines: list[str] = []
    for factor in sorted(context.get("factors", []), key=_factor_sort_key):
        filename = str(factor.get("line_chart") or "")
        if not filename or not (charts_dir / filename).is_file():
            continue
        summary = _factor_line_summary(factor)
        if not summary:
            continue
        label = str(factor.get("label") or "czynnik")
        factor_lines.extend(
            [
                "",
                f"#### {label}",
                "",
                f"![{label}]({filename})",
                "",
                f"**Co widać na wykresie:** {summary}",
            ]
        )

    if factor_lines:
        reading = _chart_reading_help("factor_lines.png")
        lines.extend(
            [
                "",
                "### Nasilenie trądziku a czynniki i kosmetyki",
                "",
                "Poniżej każdy czynnik i kosmetyk ma osobny wykres. Wyniki mówią "
                "o tym, co występowało razem, a nie o bezpośrednim wpływie.",
                "",
                f"**Jak to czytać:** {reading}",
                *factor_lines,
            ]
        )

    if face_charts:
        face_order = {
            "face_heatmap_left.png": 0,
            "face_heatmap_front.png": 1,
            "face_heatmap_right.png": 2,
        }
        face_charts.sort(key=lambda item: face_order.get(item[0], 99))

        lines.extend(["", "### Zmiany na twarzy", ""])
        reading = _chart_reading_help(face_charts[0][0])
        summary = _chart_data_summary(face_charts[0][0], context)
        if reading:
            lines.extend([f"**Jak to czytać:** {reading}", ""])
        if summary:
            lines.extend([f"**Co widać w Twoich danych:** {summary}", ""])

        images = " ".join(
            f'<img src="{filename}" width="32%" alt="{caption}">'
            for filename, caption in face_charts
        )
        lines.extend(
            [
                images,
                "",
                "*Od lewej: profil lewy, przód, profil prawy.*",
                "",
            ]
        )

    if not lines:
        return ""
    return "\n".join(["## Wykresy", *lines]).rstrip() + "\n"


def attach_date_range(text: str, context: dict[str, Any]) -> str:
    """Dodaje na początku raportu czytelny zakres dat analizy."""
    dataset = context.get("dataset", {})
    date_from = _date_pl(dataset.get("date_from"))
    date_to = _date_pl(dataset.get("date_to"))
    if date_from == "—" and date_to == "—":
        return text
    if "**Zakres analizy:**" in text:
        return text
    line = f"**Zakres analizy:** {date_from} - {date_to}"
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        rest = lines[1:]
        while rest and not rest[0].strip():
            rest.pop(0)
        return "\n".join([lines[0], "", line, ""] + rest).rstrip() + "\n"
    return (line + "\n\n" + text).lstrip("\n")


def attach_charts(
    text: str,
    charts_dir: Path,
    context: dict[str, Any] | None = None,
) -> str:
    """Wstawia sekcję z wykresami i ich opisem przed zastrzeżeniem."""
    section = build_charts_section(charts_dir, context)
    if not section:
        return text.rstrip() + "\n"
    marker = "\n## Pamiętaj"
    index = text.find(marker)
    if index != -1:
        return (
            text[:index].rstrip()
            + "\n\n"
            + section.rstrip()
            + "\n\n"
            + text[index:].lstrip("\n")
        ).rstrip() + "\n"
    return text.rstrip() + "\n\n" + section.rstrip() + "\n"


SHORT_LAG_MEDICATION_NOTE = (
    "**Ważna uwaga:** przy krótkich opóźnieniach (do 14 dni) dotyczy to zwłaszcza "
    "leków na receptę - niektóre leki na trądzik (np. retinoidy) mają początkową "
    "fazę pogorszenia, która jest oczekiwana — 14 dni to za krótko, żeby ocenić, "
    "czy lek działa. Jeśli pojawi się silne pieczenie twarzy lub inne niepokojące "
    "objawy, odstaw lek i zgłoś się do lekarza."
)


def has_short_lag_cosmetic(
    context: dict[str, Any], max_days: int = 14
) -> bool:
    for factor in context.get("factors", []):
        if factor.get("kind") != "kosmetyk":
            continue
        for lag in factor.get("lags", []):
            if lag.get("significant") is not True:
                continue
            lag_days = lag.get("lag_days")
            try:
                if int(lag_days) <= max_days:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def attach_medication_note(text: str, context: dict[str, Any]) -> str:
    """Dodaje ostrzeżenie o początkowej fazie pogorszenia przy lekach."""
    if not has_short_lag_cosmetic(context):
        return text
    if "początkową fazę pogorszenia" in text:
        return text
    note = SHORT_LAG_MEDICATION_NOTE
    for marker in ("\n## Wykresy", "\n## Pamiętaj", "\n## Zastrzeżenie"):
        index = text.find(marker)
        if index != -1:
            return (
                text[:index].rstrip()
                + "\n\n"
                + note
                + "\n\n"
                + text[index:].lstrip("\n")
            ).rstrip() + "\n"
    return text.rstrip() + "\n\n" + note + "\n"


def ensure_required_sections(text: str) -> str:
    """Upewnia się, że lista czynników ma swój nagłówek sekcji."""
    heading = "## Co mogło mieć zły lub dobry wpływ"
    if heading in text:
        return text
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.lstrip().startswith("- **"):
            lines[index:index] = [heading, ""]
            return "\n".join(lines).rstrip() + "\n"
    return text


def finalize_report(
    text: str,
    charts_dir: Path,
    context: dict[str, Any] | None = None,
) -> str:
    """Dodaje zakres dat, uwagę o lekach i wykresy z interpretacjami."""
    context = context or {}
    text = ensure_required_sections(text)
    text = attach_date_range(text, context)
    text = attach_medication_note(text, context)
    return attach_charts(text, charts_dir, context)

def _normalize_number(token: str) -> str:
    text = token.replace(",", ".").replace("%", "").strip()
    try:
        value = float(text)
    except ValueError:
        return text
    if value == int(value):
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _add_number_variants(target: set[str], value: float) -> None:
    if math.isnan(value) or math.isinf(value):
        return
    for digits in range(0, 5):
        text = f"{value:.{digits}f}"
        if digits > 0:
            text = text.rstrip("0").rstrip(".")
        target.add(_normalize_number(text))
    if 0 < abs(value) <= 1:
        _add_number_variants(target, value * 100.0)
    if value < 0:
        _add_number_variants(target, -value)


def _collect_allowed_numbers(value: Any, target: set[str] | None = None) -> set[str]:
    if target is None:
        target = set()
    if isinstance(value, bool) or value is None:
        return target
    if isinstance(value, (int, float)):
        _add_number_variants(target, float(value))
        return target
    if isinstance(value, str):
        for token in NUMBER_RE.findall(value):
            target.add(_normalize_number(token))
        for match in ISO_DATE_RE.finditer(value):
            year, month, day = match.groups()
            target.add(_normalize_number(day))
            target.add(_normalize_number(month))
            target.add(_normalize_number(year))
            target.add(_normalize_number(f"{day}.{month}"))
            target.add(_normalize_number(f"{day}.{month}.{year}"))
        return target
    if isinstance(value, dict):
        for item in value.values():
            _collect_allowed_numbers(item, target)
        return target
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_allowed_numbers(item, target)
    return target


def validate_report(text: str, context: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if not text or len(text.strip()) < 80:
        issues.append("Raport jest zbyt krótki lub pusty.")
    if len(text) > 3500:
        issues.append("Raport jest zbyt długi.")
    lower = text.lower()
    if DISCLAIMER.lower() not in lower:
        issues.append("Brak wymaganego zastrzeżenia.")
    if re.search(r"\{[A-Za-z_]+\}", text):
        issues.append("W raporcie pozostały nieuzupełnione placeholdery.")
    for phrase in BANNED_PHRASES:
        if phrase in lower:
            issues.append(f"Niedozwolona fraza: {phrase}")
    allowed = _collect_allowed_numbers(context)
    unknown: list[str] = []
    for token in NUMBER_RE.findall(text):
        normalized = _normalize_number(token)
        if normalized not in allowed:
            unknown.append(token)
            if len(unknown) >= 5:
                break
    if unknown:
        issues.append("Liczby spoza danych wejściowych: " + ", ".join(unknown))
    return issues
