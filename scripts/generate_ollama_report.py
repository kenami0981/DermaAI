#!/usr/bin/env python3
"""Generowanie krótkiego raportu z użyciem lokalnego modelu przez Ollama.

Wymagania:
  1. Zainstalowana Ollama (https://ollama.com) i uruchomiona aplikacja/serwer.
  2. Pobrany model, np.:
       ollama pull qwen2.5:7b
     (na słabszym laptopie można użyć mniejszego, np. qwen2.5:3b lub llama3.2:3b)

Konfiguracja (opcjonalna):
  OLLAMA_URL    - adres serwera Ollama (domyślnie http://localhost:11434)
  OLLAMA_MODEL  - nazwa modelu (jeśli brak, skrypt wybierze pierwszy zainstalowany)

Przykłady:
  .\\.venv\\Scripts\\python.exe scripts\\generate_ollama_report.py --template-only
  .\\.venv\\Scripts\\python.exe scripts\\generate_ollama_report.py
  .\\.venv\\Scripts\\python.exe scripts\\generate_ollama_report.py --model qwen2.5:3b
  .\\.venv\\Scripts\\python.exe scripts\\generate_ollama_report.py --context reports\\factor_report_context.json --output reports\\ollama_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import report_common as base  # noqa: E402

PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CONTEXT = PROJECT_ROOT / "reports" / "factor_report_context.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "ollama_report.md"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "reports" / ".ollama_cache"
DEFAULT_URL = "http://localhost:11434"


def resolve_base_url(raw_url: str) -> str:
    url = (raw_url or DEFAULT_URL).strip().rstrip("/")
    if url and not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def chat_url(base_url: str) -> str:
    if base_url.endswith("/api/chat"):
        return base_url
    return base_url + "/api/chat"


def list_models(base_url: str, timeout: int) -> list[str]:
    url = base_url.rstrip("/") + "/api/tags"
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "DermaAI/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Nie można połączyć się z Ollamą pod adresem {base_url}: {exc.reason}"
        ) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Nieoczekiwany format odpowiedzi Ollamy (/api/tags).") from exc
    models = []
    for item in data.get("models", []):
        name = item.get("name") or item.get("model")
        if name:
            models.append(str(name))
    return models


def pick_model(
    base_url: str, requested: str, timeout: int
) -> str:
    requested = requested.strip()
    if requested:
        return requested
    models = list_models(base_url, timeout)
    if not models:
        raise RuntimeError(
            "Ollama nie ma żadnego modelu. Pobierz model, np.: "
            "ollama pull qwen2.5:3b"
        )
    print(f"[INFO] Wybrano zainstalowany model Ollama: {models[0]}")
    return models[0]


def _percent_int(value: Any) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return int(round(number * 100.0))


def _when_phrase(lag_days: Any) -> str:
    if str(lag_days) == "1":
        return "już po 1 dniu"
    return f"po {lag_days} dniach"


def build_compact_context(context: dict[str, Any]) -> dict[str, Any]:
    """Krótki, gotowy do opisania kontekst dla lokalnego modelu.

    Zawiera tylko najważniejsze fakty i przeliczone wartości, żeby mały model
    nie musiał sam liczyć ani wymyślać szczegółów.
    """
    dataset = context.get("dataset", {})
    overall = context.get("overall", {})
    factors: list[dict[str, Any]] = []
    no_comparison: list[str] = []
    for factor in context.get("factors", []):
        lags = factor.get("lags", [])
        significant = [
            lag
            for lag in lags
            if lag.get("significant") is True and lag.get("diff") is not None
        ]
        if significant:
            best = sorted(significant, key=lambda lag: float(lag["p_adj"]))[0]
            diff = float(best["diff"])
            if diff > 0:
                effect = "może mieć zły wpływ"
                direction = "wyższe"
            elif diff < 0:
                effect = "może mieć dobry wpływ"
                direction = "niższe"
            else:
                continue
            factors.append(
                {
                    "label": factor.get("label", "czynnik"),
                    "effect": effect,
                    "when": _when_phrase(best.get("lag_days")),
                    "difference_percentage_points": _percent_int(abs(diff)),
                    "direction": direction,
                }
            )
        elif lags and all(lag.get("n_without", 0) == 0 for lag in lags):
            no_comparison.append(str(factor.get("label", "")))
    return {
        "period_from": dataset.get("date_from"),
        "period_to": dataset.get("date_to"),
        "days": dataset.get("n_days"),
        "mean_severity_percent": _percent_int(overall.get("mean_score")),
        "first_severity_percent": _percent_int(overall.get("first_score")),
        "last_severity_percent": _percent_int(overall.get("last_score")),
        "trend": base._trend_label(overall.get("trend")),
        "factors": factors,
        "no_comparison": no_comparison,
    }


def build_local_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    system_prompt = (
        "Jesteś asystentem piszącym krótki, przyjazny raport dla zwykłego człowieka "
        "w projekcie DermaAI. Pisz po polsku, prosto, ciepło i naturalnie, bez żargonu. "
        "Zasady: "
        "(1) korzystaj WYŁĄCZNIE z faktów i liczb z podanego JSON - nie wymyślaj "
        "innych liczb, dat ani sytuacji; "
        "(2) raport ma mieć nagłówek '# Twoje krótkie podsumowanie'; "
        "(3) wstęp napisz dokładnie wg wzoru: 'W okresie od {period_from} do "
        "{period_to} ({days} dni) średnie nasilenie trądziku wyniosło "
        "{mean_severity_percent}%. Na początku było to {first_severity_percent}%, "
        "a na końcu {last_severity_percent}% - {trend}. Wartości podajemy "
        "w procentach, gdzie 0% oznacza skórę bez widocznych zmian.' "
        "Nie dodawaj innych zdań o zmianach; "
        "(4) w sekcji '## Co mogło mieć zły lub dobry wpływ' umieść po jednym "
        "punkcie dla każdego elementu listy factors, dokładnie w stylu: "
        "'- **NAZWA** MOŻE MIEĆ ZŁY/DOBRY WPŁYW. JUŻ PO 1 DNIU/PO X DNIACH od jego "
        "wystąpienia nasilenie trądziku było średnio o LICZBA punktów procentowych "
        "WYŻSZE/NIŻSZE niż zwykle.' - użyj pól label, effect, when, "
        "difference_percentage_points i direction; "
        "(5) jeśli lista no_comparison nie jest pusta, po punktach dodaj zdanie: "
        "'Kosmetyki: NAZWA1, NAZWA2 były stosowane codziennie przez cały okres, "
        "więc nie było z czym ich porównać i nie oceniamy ich wpływu.' - wypisz "
        "wszystkie nazwy z listy no_comparison; "
        "(6) nie pisz, że coś 'powoduje' trądzik, nie diagnozuj, nie zalecaj leków "
        "ani leczenia; "
        "(7) nie używaj słów: p_adj, p-value, istotność statystyczna, korelacja, "
        "acneScore, ekspozycja skumulowana, obserwacje, ujęcie twarzy; "
        "(8) na końcu dodaj sekcję '## Pamiętaj' z dokładnie takim tekstem: "
        "'To podsumowanie pokazuje związki, a nie dowody. Wyniki mówią, co w danych "
        "występowało razem z większym lub mniejszym nasileniem trądziku, ale nie "
        "przesądzają, że coś bezpośrednio powoduje poprawę lub pogorszenie.'; "
        "(9) zakończ dokładnie zdaniem: "
        f"\"{base.DISCLAIMER}\"."
    )
    compact = build_compact_context(context)
    user_prompt = (
        "Przygotuj raport na podstawie poniższych danych JSON. Odpowiedz od razu "
        "gotowym raportem, bez wstępnego rozumowania.\n\n"
        + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def call_ollama(
    messages: list[dict[str, str]],
    base_url: str,
    model: str,
    timeout: int,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 800,
        },
    }
    request = urllib.request.Request(
        chat_url(base_url),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "DermaAI/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code}: {details}") from exc
    except urllib.error.URLError as exc:
        reason = str(exc.reason)
        if "timed out" in reason.lower():
            raise RuntimeError(
                f"przekroczono czas oczekiwania ({timeout}s). Lokalny model może "
                "potrzebować więcej czasu - spróbuj ponownie z --timeout 600 "
                "albo z mniejszym modelem (np. qwen2.5:3b)."
            ) from exc
        raise RuntimeError(f"Błąd połączenia: {reason}") from exc
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Nieoczekiwany format odpowiedzi Ollamy.") from exc
    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )
    text = str(content or "").strip()
    if not text:
        reason = data.get("done_reason", "brak informacji")
        raise RuntimeError(
            f"Model zwrócił pustą treść (done_reason={reason}) - "
            "zwiększ limit tokenów lub użyj innego modelu."
        )
    return text


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description=(
            "Krótki raport statystyczny z kontekstu JSON + lokalny model przez Ollama."
        )
    )
    parser.add_argument(
        "--context",
        default=str(DEFAULT_CONTEXT),
        help="Ścieżka do factor_report_context.json.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Ścieżka wyjściowego raportu Markdown.",
    )
    parser.add_argument(
        "--template-only",
        action="store_true",
        help="Pomiń Ollamę i wygeneruj raport szablonowy.",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("OLLAMA_URL")
        or os.environ.get("OLLAMA_HOST")
        or DEFAULT_URL,
        help="Adres serwera Ollama (domyślnie OLLAMA_URL lub http://localhost:11434).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", ""),
        help="Nazwa modelu Ollama (domyślnie OLLAMA_MODEL).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout zapytania do Ollamy w sekundach (domyślnie 600).",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help="Katalog cache odpowiedzi lokalnego modelu.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Nie korzystaj z cache odpowiedzi.",
    )
    args = parser.parse_args()

    context_path = Path(args.context)
    context = base.load_context(context_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    template = base.build_template_report(context)

    use_llm = not args.template_only
    base_url = resolve_base_url(args.url)

    if not use_llm:
        output_path.write_text(
            base.finalize_report(template, output_path.parent, context),
            encoding="utf-8",
        )
        print(f"Zapisano raport (szablon): {output_path}")
        return 0

    model = ""
    try:
        model = pick_model(base_url, args.model, min(args.timeout, 30))
    except Exception as exc:
        print(f"[WARN] Ollama niedostępna ({exc}) - raport szablonowy.", file=sys.stderr)
        use_llm = False

    messages = build_local_messages(context) if use_llm else []
    cache_path = None
    if use_llm and not args.no_cache:
        cache_key = hashlib.sha256(
            (
                json.dumps(messages, ensure_ascii=False, sort_keys=True)
                + "\n"
                + model
                + "\n"
                + base_url
            ).encode("utf-8")
        ).hexdigest()
        cache_dir = Path(args.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cache_key}.txt"

    report_text = ""
    source = "Ollama"
    if use_llm and cache_path is not None and cache_path.is_file():
        report_text = cache_path.read_text(encoding="utf-8")
        source = "cache Ollama"
    elif use_llm:
        try:
            report_text = call_ollama(messages, base_url, model, args.timeout)
        except Exception as exc:
            print(f"[WARN] Ollama niedostępna ({exc}) - raport szablonowy.", file=sys.stderr)
            use_llm = False

    if use_llm:
        issues = base.validate_report(report_text, context)
        if issues:
            print(
                "[WARN] Odpowiedź modelu odrzucona przez walidację: "
                + "; ".join(issues)
                + " - raport szablonowy.",
                file=sys.stderr,
            )
            use_llm = False
        else:
            if base.DISCLAIMER not in report_text:
                report_text = report_text.rstrip() + "\n\n" + base.DISCLAIMER + "\n"
            if cache_path is not None:
                cache_path.write_text(report_text, encoding="utf-8")

    if use_llm:
        output_path.write_text(
            base.finalize_report(report_text, output_path.parent, context),
            encoding="utf-8",
        )
        print(f"Zapisano raport ({source}): {output_path}")
    else:
        output_path.write_text(
            base.finalize_report(template, output_path.parent, context),
            encoding="utf-8",
        )
        print(f"Zapisano raport (szablon): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
