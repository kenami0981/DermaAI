#!/usr/bin/env python3
"""Zamienia raport Markdown (z wykresami PNG) w jeden samodzielny plik HTML.

Przykłady:
  .\\.venv\\Scripts\\python.exe scripts\\export_report_html.py
  .\\.venv\\Scripts\\python.exe scripts\\export_report_html.py --input reports\\ollama_report.md --output reports\\ollama_report.html
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import re
import sys
from pathlib import Path

import markdown

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "reports" / "ollama_report.md"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "ollama_report.html"

IMG_SRC_RE = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', re.IGNORECASE)
MD_IMG_RE = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Raport DermaAI</title>
<style>
  body {{
    font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
    color: #2b2b33;
    background: #f6f7fb;
    margin: 0;
    padding: 32px 16px;
    line-height: 1.65;
  }}
  main {{
    max-width: 920px;
    margin: 0 auto;
    background: #ffffff;
    border-radius: 14px;
    box-shadow: 0 4px 24px rgba(30, 30, 60, 0.08);
    padding: 40px 48px 56px;
  }}
  h1 {{ font-size: 1.9rem; margin: 0 0 8px; color: #1f2a44; }}
  h2 {{ font-size: 1.35rem; margin: 34px 0 12px; color: #1f2a44; border-bottom: 2px solid #eef0f7; padding-bottom: 6px; }}
  h3 {{ font-size: 1.08rem; margin: 26px 0 8px; color: #33406b; }}
  p {{ margin: 10px 0; }}
  strong {{ color: #1f2a44; }}
  img {{ max-width: 100%; height: auto; border-radius: 8px; margin: 10px 0; }}
  hr {{ border: 0; border-top: 1px solid #e6e8f0; margin: 24px 0; }}
  ul, ol {{ padding-left: 22px; }}
  li {{ margin: 8px 0; }}
  blockquote {{
    margin: 16px 0; padding: 10px 16px;
    border-left: 4px solid #7c8bd6;
    background: #f4f6ff; border-radius: 6px;
  }}
  code {{ background: #f1f2f7; padding: 1px 5px; border-radius: 4px; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    main {{ box-shadow: none; padding: 0; max-width: none; }}
  }}
  @media (max-width: 640px) {{
    main {{ padding: 24px 18px 36px; }}
  }}
</style>
</head>
<body>
<main>
{content}
</main>
</body>
</html>
"""


def _data_uri(image_path: Path) -> str | None:
    if not image_path.is_file():
        return None
    mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _replace_image(src: str, base_dir: Path) -> str:
    src = src.strip()
    if src.startswith(("data:", "http://", "https://")):
        return src
    resolved = (base_dir / src).resolve()
    data_uri = _data_uri(resolved)
    return data_uri if data_uri else src


def convert_markdown_to_html(text: str) -> str:
    return markdown.markdown(
        text,
        extensions=["tables", "sane_lists", "nl2br"],
        output_format="html5",
    )


def export_html(input_path: Path, output_path: Path) -> Path:
    report_text = input_path.read_text(encoding="utf-8")
    base_dir = input_path.parent
    body_html = convert_markdown_to_html(report_text)
    body_html = IMG_SRC_RE.sub(
        lambda match: match.group(1)
        + _replace_image(match.group(2), base_dir)
        + match.group(3),
        body_html,
    )
    document = HTML_TEMPLATE.format(content=body_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Zamienia raport Markdown w samodzielny plik HTML z osadzonymi wykresami."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Raport Markdown.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Wynikowy plik HTML.")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Nie znaleziono raportu: {input_path}", file=sys.stderr)
        return 1
    result = export_html(input_path, Path(args.output))
    print(f"Zapisano samodzielny raport HTML: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
