"""Masowy upload zdjęć do DermaAPI. Taki pomocniczy, aby zybciej potestować na moich zdjęciach.

Obsługiwany wzór nazwy pliku (priorytet w trybie filename):
    IMG_YYYYMMDD_HHMMSSmmm.jpg
    np. IMG_20251124_175614236.jpg

Przykłady:
    python Models/prod/upload_batch.py --folder C:\\zdjecia --email user@example.com --dry-run
    python Models/prod/upload_batch.py --folder C:\\zdjecia --email user@example.com
    python Models/prod/upload_batch.py --folder C:\\zdjecia --email user@example.com --date 2025-11-24
    python Models/prod/upload_batch.py --folder C:\\zdjecia --email user@example.com --date-from filename

Daty są wykrywane automatycznie: EXIF -> nazwa pliku -> data modyfikacji.
Dla nazw IMG_YYYYMMDD_HHMMSSmmm brany jest także czas z nazwy.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import prod_config
except Exception as exc:  # pragma: no cover - konfiguracja jest wymagana
    print(f"Nie można załadować prod_config: {exc}", file=sys.stderr)
    raise

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

IMG_PATTERN = re.compile(
    r"(?i)IMG[_-](?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})"
    r"[_-](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})(?P<ms>\d{0,3})"
)
DATE_PATTERNS = (
    re.compile(r"(?P<y>20\d{2})[-_.](?P<m>\d{1,2})[-_.](?P<d>\d{1,2})"),
    re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})"),
    re.compile(r"(?P<d>\d{1,2})[-_.](?P<m>\d{1,2})[-_.](?P<y>20\d{2})"),
)
EXIF_DATE_TAGS = (306, 36867, 36868)
EXIF_IFD = 0x8769

VALID_TAGS = {
    "PoczatekCyklu",
    "SloneJedzenie",
    "OstreJedzenie",
    "FastFood",
    "Alkohol",
}


def parse_exif_date(path: Path) -> datetime | None:
    try:
        from PIL import Image
    except ImportError:
        return None

    try:
        with Image.open(path) as image:
            exif = image.getexif()
            raw_values = [exif.get(tag) for tag in EXIF_DATE_TAGS]
            try:
                exif_ifd = exif.get_ifd(EXIF_IFD)
                raw_values.extend(exif_ifd.get(tag) for tag in (36867, 36868))
            except Exception:
                pass
    except Exception:
        return None

    for raw in raw_values:
        if not raw:
            continue
        text = str(raw).strip()
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d", "%Y-%m-%d"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
    return None


def parse_filename_date(path: Path) -> datetime | None:
    """Odczytuje datę (i czas) z nazwy pliku.

    Najpierw obsługuje wzór IMG_YYYYMMDD_HHMMSS[mmm], potem ogólne wzory daty.
    """
    stem = path.stem

    match = IMG_PATTERN.search(stem)
    if match:
        try:
            milliseconds = int((match.group("ms") or "").ljust(3, "0") or "0")
            return datetime(
                int(match.group("y")),
                int(match.group("m")),
                int(match.group("d")),
                int(match.group("H")),
                int(match.group("M")),
                int(match.group("S")),
                milliseconds * 1000,
            )
        except ValueError:
            pass

    for pattern in DATE_PATTERNS:
        match = pattern.search(stem)
        if not match:
            continue
        try:
            return datetime(
                int(match.group("y")),
                int(match.group("m")),
                int(match.group("d")),
            )
        except ValueError:
            continue
    return None


def parse_mtime_date(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime)


def detect_date(path: Path, source: str) -> tuple[datetime | None, str]:
    if source in {"auto", "exif"}:
        detected = parse_exif_date(path)
        if detected:
            return detected, "exif"
        if source == "exif":
            return None, "exif"

    if source in {"auto", "filename"}:
        detected = parse_filename_date(path)
        if detected:
            return detected, "filename"
        if source == "filename":
            return None, "filename"

    if source in {"auto", "mtime"}:
        return parse_mtime_date(path), "mtime"

    return None, source


def format_datetime(value: datetime) -> str:
    if value.time() == datetime.min.time():
        return value.strftime("%Y-%m-%d")
    return value.strftime("%Y-%m-%d %H:%M:%S")


def login(base_url: str, email: str, password: str, verify: bool) -> str:
    response = requests.post(
        f"{base_url.rstrip('/')}/api/Account/login",
        json={"email": email, "password": password},
        timeout=30,
        verify=verify,
    )
    response.raise_for_status()
    token = response.json().get("token")
    if not token:
        raise RuntimeError("Serwer nie zwrócił tokenu JWT.")
    return token


def upload_one(
    base_url: str,
    token: str,
    path: Path,
    upload_date: datetime,
    notes: str | None,
    tags: list[str],
    verify: bool,
) -> str:
    data: list[tuple[str, str]] = [
        ("uploadDate", upload_date.strftime("%Y-%m-%dT%H:%M:%S")),
    ]
    if notes:
        data.append(("notes", notes))
    for tag in tags:
        data.append(("tags", tag))

    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"

    with path.open("rb") as handle:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/SkinAnalysis",
            params={"startPipeline": "false"},
            headers={"Authorization": f"Bearer {token}"},
            data=data,
            files={"Image": (path.name, handle, mime)},
            timeout=120,
            verify=verify,
        )
    response.raise_for_status()

    try:
        return str(response.json())
    except ValueError:
        return response.text.strip()


def collect_files(folder: Path, recursive: bool) -> list[Path]:
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_tags(raw: str | None) -> list[str]:
    if not raw:
        return []
    tags = [part.strip() for part in raw.split(",") if part.strip()]
    invalid = [tag for tag in tags if tag not in VALID_TAGS]
    if invalid:
        raise ValueError(
            f"Nieprawidłowe tagi: {', '.join(invalid)}. "
            f"Dozwolone: {', '.join(sorted(VALID_TAGS))}."
        )
    return tags


def load_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def state_key(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"


def resolve_pipeline_python() -> str:
    """Use the interpreter configured for the detection pipeline, not the uploader env."""
    configured = os.getenv("DERMA_PYTHON_EXE")
    if configured and Path(configured).is_file():
        return configured

    pointer = SCRIPT_DIR / ".derma-python-exe"
    if pointer.is_file():
        candidate = pointer.read_text(encoding="utf-8").strip()
        if candidate and Path(candidate).is_file():
            return candidate

    return sys.executable


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Masowy upload zdjęć do DermaAPI i uruchomienie pipeline'u."
    )
    parser.add_argument("--folder", required=True, help="Folder ze zdjęciami.")
    parser.add_argument("--email", default=os.getenv("DERMA_USER_EMAIL"), help="Email użytkownika.")
    parser.add_argument("--password", default=os.getenv("DERMA_USER_PASSWORD"), help="Hasło użytkownika.")
    parser.add_argument("--base-url", default=None, help="Adres API (domyślnie z Models/.env).")
    parser.add_argument("--recursive", action="store_true", help="Przeszukuj podfoldery.")
    parser.add_argument("--date-from", choices=("auto", "exif", "filename", "mtime"),
                        default="auto", help="Źródło daty zdjęcia (domyślnie auto).")
    parser.add_argument("--date", default=None, help="Wymuś jedną datę YYYY-MM-DD dla wszystkich plików.")
    parser.add_argument("--notes", default=None, help="Wspólna notatka dla wszystkich analiz.")
    parser.add_argument("--tags", default=None,
                        help="Wspólne tagi, oddzielone przecinkami (np. FastFood,Alkohol).")
    parser.add_argument("--delay", type=float, default=0.0, help="Przerwa w sekundach między uploadami.")
    parser.add_argument("--limit", type=int, default=None, help="Wyślij tylko N plików (test).")
    parser.add_argument("--dry-run", action="store_true", help="Pokaż plan bez wysyłania.")
    parser.add_argument("--force", action="store_true", help="Wyślij ponownie pliki już zapisane w stanie.")
    parser.add_argument("--state-file", default=str(SCRIPT_DIR / "reports" / "upload_state.json"),
                        help="Plik stanu do wznawiania uploadu.")
    parser.add_argument("--insecure", action="store_true", help="Wyłącz weryfikację certyfikatu TLS.")
    parser.add_argument("--voting-mode", choices=("vote", "union"), default=None,
                        help="Sposób łączenia detekcji w pipeline: vote lub union.")
    parser.add_argument("--stop-on-error", action="store_true", help="Przerwij po pierwszym błędzie.")
    parser.add_argument("--no-process", dest="process", action="store_false",
                        help="Nie uruchamiaj pipeline'u po uploadzie.")
    parser.set_defaults(process=True)
    args = parser.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"Folder nie istnieje: {folder}")

    try:
        tags = parse_tags(args.tags)
    except ValueError as exc:
        parser.error(str(exc))

    override_date = None
    if args.date:
        try:
            override_date = datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            parser.error("Nieprawidłowa data --date (oczekiwano YYYY-MM-DD).")

    files = collect_files(folder, args.recursive)
    if args.limit:
        files = files[: args.limit]

    if not files:
        print(
            "Brak zdjęć .jpg/.jpeg/.png w folderze. "
            "HEIC najpierw przekonwertuj do JPG.",
            file=sys.stderr,
        )
        return 1

    state_file = Path(args.state_file)
    state = {} if args.force else load_state(state_file)

    planned: list[tuple[Path, datetime, str, str]] = []
    now = datetime.now()
    for path in files:
        key = state_key(path)
        if key in state:
            print(f"[SKIP] {path.name} — już wysłane ({state[key].get('analysisId')})")
            continue

        if override_date:
            detected, source = override_date, "override"
        else:
            detected, source = detect_date(path, args.date_from)

        if detected is None:
            print(f"[SKIP] {path.name} — nie wykryto daty (użyj --date/--date-from mtime).")
            continue

        if detected > now:
            print(f"[WARN] {path.name} — data z przyszłości ({format_datetime(detected)}); używam teraz.")
            detected = now
            source = f"{source} (przyszłość -> teraz)"

        planned.append((path, detected, source, key))

    if not planned:
        print("Brak plików do wysłania.")
        return 0

    if args.dry_run:
        for path, detected, source, _ in planned:
            print(f"[DRY] {path.name} -> {format_datetime(detected)} ({source})")
        print(f"Do wysłania: {len(planned)}")
        return 0

    email = args.email
    password = args.password
    if not email:
        parser.error("Podaj --email lub ustaw DERMA_USER_EMAIL.")
    if not password:
        password = getpass.getpass("Hasło: ")

    base_url = args.base_url or prod_config.BASE_URL or "https://localhost:7173"
    verify = False if args.insecure else prod_config.API_SSL_VERIFY

    try:
        token = login(base_url, email, password, verify)
    except requests.RequestException as exc:
        print(f"Nie udało się zalogować: {exc}", file=sys.stderr)
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            print("Spróbuj ponownie z flagą --insecure.", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Zalogowano jako {email}.")

    uploaded = 0
    failures: list[tuple[Path, str]] = []
    total = len(planned)

    for index, (path, detected, source, key) in enumerate(planned, start=1):
        print(
            f"[{index}/{total}] {path.name} -> {format_datetime(detected)} ({source}) ...",
            end=" ",
            flush=True,
        )
        try:
            analysis_id = upload_one(
                base_url, token, path, detected, args.notes, tags, verify
            )
        except requests.RequestException as exc:
            print(f"BŁĄD: {exc}")
            failures.append((path, str(exc)))
            if args.stop_on_error:
                break
            continue

        state[key] = {
            "file": str(path),
            "analysisId": analysis_id,
            "uploadDate": detected.isoformat(),
            "uploadedAt": datetime.now().isoformat(timespec="seconds"),
        }
        save_state(state_file, state)
        uploaded += 1
        print(f"OK ({analysis_id})")

        if args.delay:
            time.sleep(args.delay)

    print(f"Wysłano: {uploaded}, błędy: {len(failures)}")
    if failures:
        print("Nieudane pliki:")
        for path, error in failures:
            print(f"  - {path.name}: {error}")

    if uploaded and args.process:
        pipeline = SCRIPT_DIR / "process_pipeline_api.py"
        pipeline_python = resolve_pipeline_python()
        print(f"Uruchamiam pipeline dla oczekujących analiz: {pipeline}")
        print(f"Interpreter pipeline: {pipeline_python}")
        print("To może potrwać długo (model ładuje się raz, potem przetwarza wszystkie zdjęcia).")
        pipeline_cmd = [pipeline_python, str(pipeline)]
        if args.insecure:
            pipeline_cmd.append("--insecure")
        if args.voting_mode:
            pipeline_cmd.extend(["--voting-mode", args.voting_mode])
        result = subprocess.run(pipeline_cmd, cwd=str(SCRIPT_DIR))
        print(f"Pipeline zakończony kodem {result.returncode}.")
        if result.returncode != 0:
            failures.append((pipeline, f"exit code {result.returncode}"))
    elif uploaded:
        pipeline_python = resolve_pipeline_python()
        print("Pominięto pipeline (--no-process). Uruchom ręcznie:")
        print(f'  "{pipeline_python}" "{SCRIPT_DIR / "process_pipeline_api.py"}"')

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
