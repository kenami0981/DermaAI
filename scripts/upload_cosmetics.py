#!/usr/bin/env python3
"""Masowy import kosmetyków z arkuszy 'rano' i 'wieczór' pliku tradzik_tabelka.xlsx.

Skrypt czyta dni z wartością PRAWDA i skleja je w okresy (startDate–endDate),
a następnie dodaje kosmetyki do konta w DermaAI przez API (POST /api/CosmeticUsage),
tak samo jak masowy upload zdjęć/czynników (logowanie e-mailem i hasłem).

Mapowanie produktów:
  - krem nawilżający (rano + wieczór) -> La Roche-Posay Cicaplast Baume B5+, Moisturizer, Daily
  - SPF (rano)                         -> Beauty of Joseon Relief Sun Rice + Probiotics SPF50+, Sunscreen, Daily
  - antybiotyk (wieczór)               -> Acnatac, Treatment, Daily
  - kolagen (wieczór)                  -> Your Kaya More COLLAGEN, Treatment, Daily

Okresy:
  - krem nawilżający i SPF: codziennie od 01.11 do ostatniej analizy użytkownika,
  - Acnatac: 01.11–28.11,
  - Your Kaya More COLLAGEN: dni PRAWDA z arkusza wieczór + cały luty codziennie (01.02–28.02).

Przykłady:
  # podgląd planu importu (nic nie wysyła, nie pyta o hasło)
  .\\.venv\\Scripts\\python.exe scripts\\upload_cosmetics.py --email "zuza.z@example.com" --dry-run

  # właściwy import (zapyta o hasło)
  .\\.venv\\Scripts\\python.exe scripts\\upload_cosmetics.py --email "zuza.z@example.com"
"""

from __future__ import annotations

import argparse
import calendar
import getpass
import os
import re
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import openpyxl
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DIR = r"C:\Users\admin\Desktop\praca_inż\zdjecia_zuza"
DEFAULT_EXCEL_NAME = "tradzik_tabelka.xlsx"
DEFAULT_DB = PROJECT_ROOT / "Backend" / "DermaAPI" / "derma.db"
DEFAULT_BASE_URL = "https://localhost:7173"
DEFAULT_EMAIL = "admin@example.com"

CATEGORY_NAMES = {
    0: "Cleanser",
    1: "Toner",
    2: "Moisturizer",
    3: "Serum",
    4: "Sunscreen",
    5: "Treatment",
    6: "Other",
}

# canonical product key -> (display name, category id)
PRODUCTS = {
    "moisturizer": ("La Roche-Posay Cicaplast Baume B5+", 2),                  # Moisturizer
    "spf": ("Beauty of Joseon Relief Sun Rice + Probiotics SPF50+", 4),       # Sunscreen
    "antibiotic": ("Acnatac", 5),                                              # Treatment
    "collagen": ("Your Kaya More COLLAGEN", 5),                                # Treatment
}

# znormalizowane nagłówki kolumn z arkuszy -> klucz produktu
HEADER_TO_PRODUCT = {
    "krem nawilzajacy": "moisturizer",
    "spf": "spf",
    "antybiotyk": "antibiotic",
    "kolagen": "collagen",
}


@dataclass
class CosmeticEntry:
    product_name: str
    category: int
    start_date: date
    end_date: date
    frequency: str
    notes: str
    source: str

    @property
    def days(self) -> int:
        return (self.end_date - self.start_date).days + 1


def normalize_text(value: Any) -> str:
    text = str(value).replace("ł", "l").replace("Ł", "L")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().lower()


def is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    return normalize_text(value) in {"prawda", "true", "tak", "yes", "1", "x"}


def parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
        return parsed.date()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def read_excel(excel_path: Path) -> tuple[dict[str, dict[str, dict[date, bool]]], set[date], list[str]]:
    """Zwraca: dane[arkusz][produkt][data] = bool, wszystkie daty arkuszy, ostrzeżenia."""
    if not excel_path.is_file():
        raise SystemExit(f"Nie znaleziono pliku Excel: {excel_path}")

    workbook = openpyxl.load_workbook(excel_path, data_only=True, read_only=True)
    data: dict[str, dict[str, dict[date, bool]]] = {}
    all_dates: set[date] = set()
    warnings: list[str] = []

    try:
        for sheet_name in ("rano", "wieczór"):
            if sheet_name not in workbook.sheetnames:
                raise SystemExit(
                    f"Brak arkusza '{sheet_name}' w pliku {excel_path}. "
                    f"Dostępne arkusze: {', '.join(workbook.sheetnames)}"
                )
            sheet = workbook[sheet_name]
            rows = sheet.iter_rows(values_only=True)
            try:
                header = next(rows)
            except StopIteration:
                raise SystemExit(f"Arkusz '{sheet_name}' jest pusty.")

            if not header or normalize_text(header[0]) != "data":
                raise SystemExit(
                    f"Arkusz '{sheet_name}': pierwsza kolumna musi mieć nagłówek 'data'."
                )

            column_products: dict[int, str] = {}
            for index, cell in enumerate(header):
                if index == 0 or cell is None:
                    continue
                normalized = normalize_text(cell)
                if not normalized:
                    continue
                product_key = HEADER_TO_PRODUCT.get(normalized)
                if product_key is None:
                    warnings.append(
                        f"Arkusz '{sheet_name}': pominięto nieznaną kolumnę '{str(cell).strip()}'."
                    )
                    continue
                if product_key in column_products.values():
                    warnings.append(
                        f"Arkusz '{sheet_name}': kolumna '{str(cell).strip()}' jest powtórzeniem "
                        f"produktu {product_key} - pominięto."
                    )
                    continue
                column_products[index] = product_key

            products: dict[str, dict[date, bool]] = {
                key: {} for key in PRODUCTS
            }
            for row in rows:
                if not row:
                    continue
                day = parse_date(row[0]) if len(row) > 0 else None
                if day is None:
                    continue
                all_dates.add(day)
                for index, product_key in column_products.items():
                    value = row[index] if index < len(row) else None
                    products[product_key][day] = is_true(value)
            data[sheet_name] = products
    finally:
        workbook.close()

    if not all_dates:
        raise SystemExit(f"Nie znaleziono żadnych dat w arkuszach 'rano'/'wieczór' pliku {excel_path}.")
    return data, all_dates, warnings


def resolve_observation_end(
    db_path: Path,
    email: str | None,
    until_override: date | None,
    fallback: date,
) -> date:
    if until_override is not None:
        return until_override
    if not db_path.is_file():
        print(
            f"[WARN] Brak bazy {db_path} - datę końca obserwacji przyjmuję z Excela: {fallback}",
            file=sys.stderr,
        )
        return fallback
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        if email:
            row = connection.execute(
                "SELECT Id FROM AspNetUsers WHERE lower(Email) = lower(?)", (email.strip(),)
            ).fetchone()
            if row is None:
                raise SystemExit(f"Nie znaleziono użytkownika o e-mailu: {email}")
            user_id = str(row[0])
        else:
            user_id = None

        query = "SELECT max(uploadDate) FROM SkinAnalysis"
        params: list[Any] = []
        if user_id:
            query += " WHERE lower(userId) = lower(?)"
            params.append(user_id)
        row = connection.execute(query, params).fetchone()
        parsed = parse_date(row[0]) if row and row[0] is not None else None
        if parsed is None:
            print(
                f"[WARN] Nie znaleziono analiz użytkownika - datę końca przyjmuję z Excela: {fallback}",
                file=sys.stderr,
            )
            return fallback
        return parsed
    finally:
        connection.close()


def true_days(data: dict[str, dict[str, dict[date, bool]]], sheet: str, product: str) -> set[date]:
    values = data.get(sheet, {}).get(product, {})
    return {day for day, used in values.items() if used}


def intervals_from_days(days: set[date]) -> list[tuple[date, date]]:
    ordered = sorted(days)
    if not ordered:
        return []
    intervals: list[list[date]] = [[ordered[0], ordered[0]]]
    for day in ordered[1:]:
        if day == intervals[-1][1] + timedelta(days=1):
            intervals[-1][1] = day
        else:
            intervals.append([day, day])
    return [(start, end) for start, end in intervals]


def merge_intervals(intervals: list[tuple[date, date]]) -> list[tuple[date, date]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[date]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + timedelta(days=1):
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def build_plan(
    data: dict[str, dict[str, dict[date, bool]]],
    sheet_dates: set[date],
    observation_end: date,
) -> tuple[list[CosmeticEntry], date, list[date]]:
    sheet_min = min(sheet_dates)
    sheet_max = max(sheet_dates)
    if observation_end < sheet_max:
        print(
            f"[WARN] Ostatnia analiza ({observation_end}) jest wcześniejsza niż koniec arkuszy "
            f"({sheet_max}) - nadmiarowe dni z Excela zostaną zignorowane.",
            file=sys.stderr,
        )
        observation_end = sheet_max

    missing_days: list[date] = []
    current = sheet_min
    while current <= observation_end:
        if current not in sheet_dates:
            missing_days.append(current)
        current += timedelta(days=1)

    entries: list[CosmeticEntry] = []

    def add(product_key: str, intervals: list[tuple[date, date]], notes: str, source: str) -> None:
        name, category = PRODUCTS[product_key]
        for start, end in intervals:
            entries.append(
                CosmeticEntry(
                    product_name=name,
                    category=category,
                    start_date=start,
                    end_date=end,
                    frequency="Daily",
                    notes=notes,
                    source=source,
                )
            )

    missing_note = (
        f"dni brakujące w Excelu ({missing_days[0].isoformat()}–{missing_days[-1].isoformat()})"
        if missing_days
        else ""
    )

    nov_start = date(sheet_min.year, 11, 1)
    nov_end = date(sheet_min.year, 11, 28)

    # Krem nawilżający i SPF: codziennie od początku listopada do końca obserwacji
    add(
        "moisturizer",
        [(nov_start, observation_end)],
        "codziennie od 01.11 do końca obserwacji",
        "codziennie",
    )
    add(
        "spf",
        [(nov_start, observation_end)],
        "codziennie od 01.11 do końca obserwacji",
        "codziennie",
    )

    # Antybiotyk (Acnatac): 01.11–28.11
    add(
        "antibiotic",
        [(nov_start, nov_end)],
        "01.11–28.11",
        "okres ustalony",
    )

    # Kolagen: dni PRAWDA z arkusza wieczór + cały luty codziennie
    add(
        "collagen",
        intervals_from_days(true_days(data, "wieczór", "collagen")),
        "wieczór (arkusz wieczór)",
        "excel: wieczór (PRAWDA)",
    )
    if observation_end.month >= 2 or (observation_end.year, observation_end.month) > (sheet_max.year, 2):
        february_year = observation_end.year if observation_end.month >= 2 else observation_end.year
        feb_start = date(february_year, 2, 1)
        feb_end = date(february_year, 2, calendar.monthrange(february_year, 2)[1])
        if feb_start <= observation_end:
            add(
                "collagen",
                [(feb_start, feb_end)],
                "luty – codziennie (dodane)",
                "luty: codziennie",
            )

    entries.sort(key=lambda item: (item.product_name.lower(), item.start_date))
    return entries, observation_end, missing_days


def print_plan(entries: list[CosmeticEntry], sheet_dates: set[date], missing_days: list[date]) -> None:
    print(
        f"Arkusze: {min(sheet_dates).isoformat()} – {max(sheet_dates).isoformat()} "
        f"({len(sheet_dates)} dni)"
    )
    if missing_days:
        print(
            f"Dni brakujące w Excelu (informacyjnie): {len(missing_days)} "
            f"({missing_days[0].isoformat()} – {missing_days[-1].isoformat()})"
        )
    else:
        print("Dni brakujące w Excelu: brak")
    print()
    print(
        f"{'Produkt':<56} {'Kategoria':<12} {'Okres':<25} {'Dni':>4}  {'Częst.':<6} {'Notatka'}"
    )
    print("-" * 140)
    for entry in entries:
        period = f"{entry.start_date.isoformat()} – {entry.end_date.isoformat()}"
        print(
            f"{entry.product_name:<56} {CATEGORY_NAMES[entry.category]:<12} {period:<25} "
            f"{entry.days:>4}  {entry.frequency:<6} {entry.notes}"
        )
    print()
    by_product: dict[str, int] = {}
    for entry in entries:
        by_product[entry.product_name] = by_product.get(entry.product_name, 0) + entry.days
    print("Razem dni (z możliwymi nakładaniami okresów tego samego produktu):")
    for name, days in sorted(by_product.items()):
        print(f"  {name}: {days}")
    print(f"Pozycji do dodania: {len(entries)}")


def login(session: requests.Session, base_url: str, email: str, password: str) -> None:
    response = session.post(
        f"{base_url}/api/Account/login",
        json={"email": email, "password": password},
        timeout=30,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Logowanie nie powiodło się ({response.status_code}): {response.text[:300]}"
        )
    payload = response.json()
    token = payload.get("token") or payload.get("Token")
    if not token:
        raise RuntimeError(f"Brak tokenu w odpowiedzi logowania: {payload}")
    session.headers.update({"Authorization": f"Bearer {token}"})


def entry_key(
    product_name: Any, start_date: Any, end_date: Any, frequency: Any
) -> tuple[str, str, str, str]:
    start = parse_date(start_date)
    end = parse_date(end_date)
    return (
        str(product_name or "").strip().lower(),
        start.isoformat() if start else "",
        end.isoformat() if end else "",
        str(frequency or "").strip().lower(),
    )


def fetch_existing(session: requests.Session, base_url: str) -> set[tuple[str, str, str, str]]:
    response = session.get(f"{base_url}/api/CosmeticUsage", timeout=30)
    if response.status_code != 200:
        raise RuntimeError(
            f"Nie udało się pobrać istniejących kosmetyków ({response.status_code}): "
            f"{response.text[:300]}"
        )
    items = response.json()
    if not isinstance(items, list):
        return set()
    return {
        entry_key(
            item.get("productName") or item.get("ProductName"),
            item.get("startDate") or item.get("StartDate"),
            item.get("endDate") or item.get("EndDate"),
            item.get("frequency") or item.get("Frequency"),
        )
        for item in items
        if isinstance(item, dict)
    }


def upload_entry(session: requests.Session, base_url: str, entry: CosmeticEntry) -> None:
    payload = {
        "productName": entry.product_name,
        "category": entry.category,
        "startDate": f"{entry.start_date.isoformat()}T00:00:00.000Z",
        "endDate": f"{entry.end_date.isoformat()}T00:00:00.000Z",
        "frequency": entry.frequency,
        "notes": entry.notes,
    }
    response = session.post(f"{base_url}/api/CosmeticUsage", json=payload, timeout=30)
    if response.status_code not in (200, 201, 204):
        raise RuntimeError(
            f"Nie udało się dodać '{entry.product_name}' ({entry.start_date}–{entry.end_date}) "
            f"({response.status_code}): {response.text[:400]}"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Masowy import kosmetyków z arkuszy rano/wieczór pliku tradzik_tabelka.xlsx."
    )
    parser.add_argument("--dir", default=DEFAULT_DIR, help="Katalog ze zdjęciami i plikiem xlsx.")
    parser.add_argument(
        "--excel",
        default=None,
        help="Ścieżka do pliku xlsx (domyślnie tradzik_tabelka.xlsx w --dir).",
    )
    parser.add_argument("--email", default=os.environ.get("DERMA_EMAIL", DEFAULT_EMAIL))
    parser.add_argument("--password", default=os.environ.get("DERMA_PASSWORD"))
    parser.add_argument("--base-url", default=os.environ.get("DERMA_API_URL", DEFAULT_BASE_URL))
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Baza SQLite (do ustalenia końca obserwacji).")
    parser.add_argument(
        "--until",
        default=None,
        help="Data końca obserwacji YYYY-MM-DD (domyślnie najpóźniejsza analiza użytkownika z bazy).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Tylko pokaż plan, nic nie wysyłaj.")
    args = parser.parse_args()

    folder = Path(args.dir)
    excel_path = Path(args.excel) if args.excel else folder / DEFAULT_EXCEL_NAME
    until_override = None
    if args.until:
        until_override = parse_date(args.until)
        if until_override is None:
            parser.error("--until musi mieć format YYYY-MM-DD.")

    data, sheet_dates, warnings = read_excel(excel_path)
    for warning in warnings:
        print(f"[WARN] {warning}", file=sys.stderr)

    observation_end = resolve_observation_end(
        Path(args.db), args.email, until_override, max(sheet_dates)
    )
    entries, observation_end, missing_days = build_plan(data, sheet_dates, observation_end)

    print(f"Punkt końca obserwacji: {observation_end.isoformat()}")
    print_plan(entries, sheet_dates, missing_days)

    if args.dry_run:
        print("\nDry run zakończony - nic nie wysłano.")
        return 0

    password = args.password
    if not password:
        password = getpass.getpass(f"Hasło dla {args.email}: ")
    if not password:
        print("[ERROR] Brak hasła.", file=sys.stderr)
        return 2

    base_url = args.base_url.rstrip("/")
    session = requests.Session()
    session.verify = False

    try:
        login(session, base_url, args.email, password)
        existing = fetch_existing(session, base_url)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(f"\nZalogowano jako {args.email} ({base_url}). Istniejące kosmetyki: {len(existing)}.\n")

    added = 0
    skipped = 0
    errors = 0
    for entry in entries:
        key = entry_key(entry.product_name, entry.start_date, entry.end_date, entry.frequency)
        label = f"{entry.product_name} | {entry.start_date.isoformat()} – {entry.end_date.isoformat()}"
        if key in existing:
            skipped += 1
            print(f"SKIP (już istnieje): {label}")
            continue
        try:
            upload_entry(session, base_url, entry)
            added += 1
            existing.add(key)
            print(f"OK:   {label} | {CATEGORY_NAMES[entry.category]} | {entry.frequency} | {entry.notes}")
        except Exception as exc:
            errors += 1
            print(f"BŁĄD: {label} -> {exc}", file=sys.stderr)

    print("\n=== PODSUMOWANIE ===")
    print(f"Dodano:      {added}")
    print(f"Pominięto:   {skipped}")
    print(f"Błędy:       {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
