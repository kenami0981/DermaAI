#!/usr/bin/env python3
"""
Masowy upload zdjęć testowych do DermaAI + automatyczne uruchomienie analizy modeli.

Skrypt:
  1. Czyta pierwszy arkusz pliku tradzik_tabelka.xlsx i mapuje zaznaczone (PRAWDA)
     substancje na tagi istniejące w aplikacji:
        - słodycze / cukier      -> SloneJedzenie (1)
        - ostre potrawy          -> OstreJedzenie (2)
        - fast food / gotowce    -> FastFood (3)
        - alkohol                -> Alkohol (4)
        - początek cyklu (jeśli kolumna istnieje) -> PoczatekCyklu (0)
     Pozostałe kolumny (stress, papierosy, produkty pszenne, mleko, woda, smażone,
     kremy, antybiotyk itd.) są pomijane.
  2. Dla każdego zdjęcia z katalogu (IMG_YYYYMMDD_HHMMSS...) wyciąga datę z nazwy,
     dokleja tagi z wiersza Excela dla tego dnia i wysyła POST /api/SkinAnalysis.
  3. Czeka aż analiza zakończy się statusem Completed (2) lub Failed (3), zanim
     wyśle kolejne zdjęcie (pipeline działa sekwencyjnie, bez przeciążania CPU/RAM).
  4. Zapisuje postęp w pliku .upload_state.json w katalogu ze zdjęciami, więc
     można uruchomić skrypt ponownie i pominąć już zrobione zdjęcia.

Przykład:
  .\\.venv\\Scripts\\python.exe scripts\\upload_test_dataset.py

  # Podgląd bez wysyłania (sprawdzenie mapowania dat i tagów):
  .\\.venv\\Scripts\\python.exe scripts\\upload_test_dataset.py --dry-run

  # Tylko pierwsze 5 zdjęć:
  .\\.venv\\Scripts\\python.exe scripts\\upload_test_dataset.py --limit 5
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any

import openpyxl
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_DIR = r"C:\Users\admin\Desktop\praca_inż\zdjecia_zuza"
DEFAULT_BASE_URL = "https://localhost:7173"
DEFAULT_EMAIL = "admin@example.com"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FILENAME_RE = re.compile(r"^IMG_(\d{8})_(\d{6})", re.IGNORECASE)

TAG_NAMES = {
    0: "PoczatekCyklu",
    1: "SloneJedzenie",
    2: "OstreJedzenie",
    3: "FastFood",
    4: "Alkohol",
}

# (tag, słowa kluczowe w nagłówku kolumny po normalizacji)
TAG_RULES = [
    (0, ("poczatek cyklu",)),
    (1, ("slodycz", "cukier", "cukru")),
    (2, ("ostre",)),
    (3, ("fast food", "gotowc")),
    (4, ("alkohol",)),
]

STATUS_NAMES = {
    0: "Pending",
    1: "Processing",
    2: "Completed",
    3: "Failed",
}
STATUS_BY_NAME = {v.lower(): k for k, v in STATUS_NAMES.items()}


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


def parse_excel_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_excel(xlsx_path: Path) -> tuple[dict[date, list[int]], list[str], list[str], str]:
    """Zwraca: (mapa data -> lista tagów, użyte kolumny, pominięte kolumny, nazwa arkusza)."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    ws = wb.worksheets[0]
    sheet_name = ws.title
    rows = ws.iter_rows(values_only=True)

    try:
        header = next(rows)
    except StopIteration:
        wb.close()
        raise RuntimeError(f"Arkusz '{sheet_name}' jest pusty: {xlsx_path}")

    header_norm = [normalize_text(h) if h is not None else "" for h in header]

    date_idx: int | None = None
    for i, h in enumerate(header_norm):
        if h == "data" or h.startswith("data"):
            date_idx = i
            break
    if date_idx is None:
        wb.close()
        raise RuntimeError("Nie znaleziono kolumny 'data' w pierwszym wierszu arkusza.")

    tag_columns: dict[int, int] = {}
    used_columns: list[str] = []
    skipped_columns: list[str] = []

    for i, h in enumerate(header_norm):
        if i == date_idx or not h:
            continue
        original = str(header[i]).strip()
        matched_tag: int | None = None
        for tag, keywords in TAG_RULES:
            if any(keyword in h for keyword in keywords):
                matched_tag = tag
                break
        if matched_tag is None or matched_tag in tag_columns.values():
            skipped_columns.append(original)
        else:
            tag_columns[i] = matched_tag
            used_columns.append(f"{original} -> {TAG_NAMES[matched_tag]}")

    by_date: dict[date, list[int]] = {}
    for row in rows:
        if not row:
            continue
        raw_date = row[date_idx] if date_idx < len(row) else None
        day = parse_excel_date(raw_date)
        if day is None:
            continue
        tags = sorted(
            tag
            for idx, tag in tag_columns.items()
            if idx < len(row) and is_true(row[idx])
        )
        by_date[day] = tags

    wb.close()
    return by_date, used_columns, skipped_columns, sheet_name


def image_datetime(path: Path) -> datetime:
    match = FILENAME_RE.match(path.name)
    if match:
        day_part, time_part = match.groups()
        try:
            return datetime.strptime(day_part + time_part, "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def list_images(folder: Path) -> list[tuple[Path, datetime]]:
    images: list[tuple[Path, datetime]] = []
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append((p, image_datetime(p)))
    images.sort(key=lambda item: (item[1], item[0].name.lower()))
    return images


def load_state(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"[WARN] Nie udało się odczytać stanu {path}: {exc}")
        return {}


def save_state(path: Path, state: dict[str, dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def normalize_status(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        if value.isdigit():
            return int(value)
        return STATUS_BY_NAME.get(value.strip().lower())
    return None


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


def upload_image(
    session: requests.Session,
    base_url: str,
    image_path: Path,
    upload_dt: datetime,
    tags: list[int],
    notes: str,
) -> str:
    content_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    fields: list[tuple[str, str]] = [
        ("uploadDate", upload_dt.strftime("%Y-%m-%dT%H:%M:%S")),
        ("notes", notes or ""),
    ]
    for tag in sorted(set(tags)):
        fields.append(("tags", str(tag)))

    with image_path.open("rb") as file_handle:
        response = session.post(
            f"{base_url}/api/SkinAnalysis",
            files={"Image": (image_path.name, file_handle, content_type)},
            data=fields,
            timeout=180,
        )

    if response.status_code not in (200, 201):
        raise RuntimeError(
            f"Upload nie powiódł się ({response.status_code}): {response.text[:500]}"
        )

    try:
        payload = response.json()
    except ValueError:
        payload = response.text
    if isinstance(payload, dict):
        payload = payload.get("id") or payload.get("analysisId") or payload
    analysis_id = str(payload).strip().strip('"')
    if not analysis_id:
        raise RuntimeError("Backend nie zwrócił ID analizy.")
    return analysis_id


def get_analysis(
    session: requests.Session, base_url: str, analysis_id: str
) -> dict[str, Any] | None:
    response = session.get(f"{base_url}/api/SkinAnalysis/{analysis_id}", timeout=30)
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise RuntimeError(
            f"GET analizy nie powiódł się ({response.status_code}): {response.text[:300]}"
        )
    return response.json()


def wait_for_analysis(
    session: requests.Session,
    base_url: str,
    analysis_id: str,
    poll_interval: float,
    timeout: float,
) -> dict[str, Any] | None:
    deadline = time.time() + timeout
    while True:
        analysis = get_analysis(session, base_url, analysis_id)
        if analysis is None:
            return None
        status = normalize_status(analysis.get("status", analysis.get("Status")))
        if status in (2, 3):
            return analysis
        if time.time() >= deadline:
            raise TimeoutError(
                f"Analiza {analysis_id} nie zakończyła się w {int(timeout)} s "
                f"(ostatni status: {STATUS_NAMES.get(status, status)})."
            )
        time.sleep(poll_interval)


def format_tags(tags: list[int]) -> str:
    return ", ".join(TAG_NAMES.get(t, str(t)) for t in tags) or "-"


def state_result_fields(analysis: dict[str, Any], status: int) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "status": status,
        "statusName": STATUS_NAMES.get(status, str(status)),
        "updatedAt": datetime.now().isoformat(timespec="seconds"),
    }
    result = analysis.get("result") or analysis.get("Result")
    if isinstance(result, dict):
        fields["acneScore"] = result.get("acneScore", result.get("AcneScore"))
        fields["acneCount"] = result.get("acneCount", result.get("AcneCount"))
    return fields


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Masowy upload zdjęć testowych i uruchomienie analiz DermaAI."
    )
    parser.add_argument("--dir", default=DEFAULT_DIR, help="Katalog ze zdjęciami i plikiem xlsx.")
    parser.add_argument("--excel", default=None, help="Ścieżka do pliku xlsx (domyślnie tradzik_tabelka.xlsx w --dir).")
    parser.add_argument("--base-url", default=os.environ.get("DERMA_API_URL", DEFAULT_BASE_URL))
    parser.add_argument("--email", default=os.environ.get("DERMA_EMAIL", DEFAULT_EMAIL))
    parser.add_argument("--password", default=os.environ.get("DERMA_PASSWORD"))
    parser.add_argument("--notes", default="", help="Notatka dodawana do każdej analizy.")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Odstęp sprawdzania statusu (s).")
    parser.add_argument("--timeout", type=float, default=600.0, help="Maksymalny czas oczekiwania na analizę (s).")
    parser.add_argument("--limit", type=int, default=0, help="Przetwórz maksymalnie N zdjęć (0 = wszystkie).")
    parser.add_argument("--state-file", default=None, help="Plik stanu (domyślnie .upload_state.json w --dir).")
    parser.add_argument("--dry-run", action="store_true", help="Tylko pokaż plan, nic nie wysyłaj.")
    parser.add_argument("--force", action="store_true", help="Wyślij ponownie nawet już zrobione zdjęcia.")
    parser.add_argument("--retry-failed", action="store_true", help="Przy ponownym uruchomieniu ponów analizy ze statusem Failed.")
    args = parser.parse_args()

    folder = Path(args.dir)
    if not folder.is_dir():
        print(f"[ERROR] Katalog nie istnieje: {folder}", file=sys.stderr)
        return 2

    excel_path = Path(args.excel) if args.excel else folder / "tradzik_tabelka.xlsx"
    if not excel_path.is_file():
        print(f"[ERROR] Nie znaleziono pliku Excel: {excel_path}", file=sys.stderr)
        return 2

    state_path = Path(args.state_file) if args.state_file else folder / ".upload_state.json"
    base_url = args.base_url.rstrip("/")

    try:
        excel_by_date, used_cols, skipped_cols, sheet_name = parse_excel(excel_path)
    except Exception as exc:
        print(f"[ERROR] Błąd odczytu Excel: {exc}", file=sys.stderr)
        return 2

    images = list_images(folder)
    if args.limit and args.limit > 0:
        images = images[: args.limit]

    print(f"Arkusz: '{sheet_name}' | dni w Excelu: {len(excel_by_date)} | zdjęć: {len(images)}")
    print("Kolumny mapowane na tagi aplikacji:")
    if used_cols:
        for item in used_cols:
            print(f"  + {item}")
    else:
        print("  (brak)")
    if skipped_cols:
        print("Kolumny pominięte (brak odpowiednika w aplikacji):")
        for item in skipped_cols:
            print(f"  - {item}")

    plan: list[tuple[Path, datetime, list[int]]] = []
    for image_path, dt in images:
        tags = excel_by_date.get(dt.date(), [])
        plan.append((image_path, dt, tags))

    if args.dry_run:
        print("\n--- DRY RUN ---")
        missing_dates: set[date] = set()
        for i, (image_path, dt, tags) in enumerate(plan, 1):
            note = ""
            if dt.date() not in excel_by_date:
                missing_dates.add(dt.date())
                note = "  (brak wiersza w Excelu -> bez tagów)"
            print(
                f"[{i:>3}/{len(plan)}] {image_path.name} | {dt.isoformat(sep=' ')} | "
                f"tags=[{format_tags(tags)}]{note}"
            )
        if missing_dates:
            print("\nDaty zdjęć bez wiersza w Excelu:")
            print("  " + ", ".join(d.isoformat() for d in sorted(missing_dates)))
        print("\nDry run zakończony - nic nie wysłano.")
        return 0

    password = args.password
    if not password:
        password = getpass.getpass(f"Hasło dla {args.email}: ")
    if not password:
        print("[ERROR] Brak hasła.", file=sys.stderr)
        return 2

    session = requests.Session()
    session.verify = False

    try:
        login(session, base_url, args.email, password)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(f"\nZalogowano jako {args.email} ({base_url}). Start wysyłania...\n")

    state = load_state(state_path)
    counters = {"uploaded": 0, "skipped": 0, "completed": 0, "failed": 0, "errors": 0}

    for index, (image_path, dt, tags) in enumerate(plan, 1):
        prefix = f"[{index:>3}/{len(plan)}] {image_path.name} ({dt.date().isoformat()})"
        entry = state.get(image_path.name)
        analysis_id: str | None = None

        if entry and entry.get("analysisId") and not args.force:
            analysis_id = str(entry["analysisId"])
            try:
                current = get_analysis(session, base_url, analysis_id)
            except Exception as exc:
                print(f"{prefix} | błąd sprawdzania istniejącej analizy: {exc}")
                counters["errors"] += 1
                continue

            if current is None:
                print(f"{prefix} | poprzednia analiza {analysis_id} nie istnieje w bazie, wysyłam ponownie")
                analysis_id = None
            else:
                status = normalize_status(current.get("status", current.get("Status")))
                if status == 2:
                    state[image_path.name] = {**entry, **state_result_fields(current, 2)}
                    save_state(state_path, state)
                    counters["skipped"] += 1
                    counters["completed"] += 1
                    print(f"{prefix} | SKIP (już Completed, id={analysis_id})")
                    continue
                if status == 3 and not args.retry_failed:
                    state[image_path.name] = {**entry, **state_result_fields(current, 3)}
                    save_state(state_path, state)
                    counters["skipped"] += 1
                    counters["failed"] += 1
                    print(f"{prefix} | SKIP (już Failed, id={analysis_id}; użyj --retry-failed, aby ponowić)")
                    continue
                if status == 3 and args.retry_failed:
                    print(f"{prefix} | poprzednia analiza Failed -> ponawiam")
                    analysis_id = None
                else:
                    print(
                        f"{prefix} | wznawiam oczekiwanie na istniejącą analizę "
                        f"(id={analysis_id}, status={STATUS_NAMES.get(status, status)})"
                    )

        if analysis_id is None:
            try:
                analysis_id = upload_image(
                    session, base_url, image_path, dt, tags, args.notes
                )
            except Exception as exc:
                counters["errors"] += 1
                state[image_path.name] = {
                    "error": str(exc),
                    "updatedAt": datetime.now().isoformat(timespec="seconds"),
                }
                save_state(state_path, state)
                print(f"{prefix} | BŁĄD uploadu: {exc}")
                continue

            counters["uploaded"] += 1
            state[image_path.name] = {
                "analysisId": analysis_id,
                "uploadDate": dt.strftime("%Y-%m-%dT%H:%M:%S"),
                "tags": tags,
                "status": 0,
                "statusName": "Pending",
                "updatedAt": datetime.now().isoformat(timespec="seconds"),
            }
            save_state(state_path, state)
            print(f"{prefix} | wysłano, id={analysis_id}, tags=[{format_tags(tags)}], czekam...")

        try:
            analysis = wait_for_analysis(
                session, base_url, analysis_id, args.poll_interval, args.timeout
            )
        except Exception as exc:
            counters["errors"] += 1
            state[image_path.name] = {
                **state.get(image_path.name, {}),
                "analysisId": analysis_id,
                "error": str(exc),
                "updatedAt": datetime.now().isoformat(timespec="seconds"),
            }
            save_state(state_path, state)
            print(f"{prefix} | BŁĄD oczekiwania: {exc}")
            continue

        if analysis is None:
            counters["errors"] += 1
            state[image_path.name] = {
                **state.get(image_path.name, {}),
                "analysisId": analysis_id,
                "error": "Analiza zniknęła z bazy (404).",
                "updatedAt": datetime.now().isoformat(timespec="seconds"),
            }
            save_state(state_path, state)
            print(f"{prefix} | analiza {analysis_id} zniknęła z bazy (404)")
            continue

        status = normalize_status(analysis.get("status", analysis.get("Status")))
        fields = state_result_fields(analysis, status if status is not None else 3)
        state[image_path.name] = {
            **state.get(image_path.name, {}),
            "analysisId": analysis_id,
            **fields,
        }
        save_state(state_path, state)

        if status == 2:
            counters["completed"] += 1
            score = fields.get("acneScore")
            count = fields.get("acneCount")
            print(
                f"{prefix} | Completed, id={analysis_id}, "
                f"acneScore={score}, acneCount={count}"
            )
        else:
            counters["failed"] += 1
            print(f"{prefix} | FAILED, id={analysis_id}")

    print("\n=== PODSUMOWANIE ===")
    print(f"Wysłano teraz:   {counters['uploaded']}")
    print(f"Pominięto:       {counters['skipped']}")
    print(f"Completed:       {counters['completed']}")
    print(f"Failed:          {counters['failed']}")
    print(f"Błędy (upload/oczekiwanie): {counters['errors']}")
    print(f"Stan zapisany w: {state_path}")
    return 1 if (counters["failed"] or counters["errors"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
