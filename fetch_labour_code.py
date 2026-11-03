"""Fetch the consolidated Lithuanian Labour Code (Lietuvos Respublikos darbo kodeksas) from e-TAR.

Saves to data/raw/:
    darbo_kodeksas.docx       - official DOCX export of the current consolidated version
    darbo_kodeksas.txt        - plain text, one paragraph per line
    darbo_kodeksas_meta.json  - source URL, version validity, download time, SHA-256

Usage:
    python fetch_labour_code.py
"""

import hashlib
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import requests

ETAR = "https://www.e-tar.lt"
DK_ID = "f6d686707e7011e6b969d7ae07280e89"
PAGE_URL = f"{ETAR}/portal/lt/legalAct/{DK_ID}/asr"
HEADERS = {"User-Agent": "Mozilla/5.0 (VU LLM course project)"}

OUT_DIR = Path(__file__).resolve().parent / "data" / "raw"
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def find_docx_url(html: str) -> str:
    # The DOCX link contains a version-specific token, so it is read from the page each time.
    match = re.search(r'href="(/rs/actualedition/[^"]+/format/MSO2010_DOCX/)"', html)
    if not match:
        raise RuntimeError("DOCX download link not found on the e-TAR page")
    return ETAR + match.group(1)


def find_version(html: str) -> str | None:
    match = re.search(r"Suvestinė redakcija \(([^)]+)\)", html)
    return match.group(1).strip() if match else None


def docx_to_lines(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        root = ElementTree.fromstring(zf.read("word/document.xml"))
    lines = []
    for p in root.iter(f"{W_NS}p"):
        parts = []
        for run in p.iter(f"{W_NS}r"):
            valign = run.find(f"{W_NS}rPr/{W_NS}vertAlign")
            superscript = valign is not None and valign.get(f"{W_NS}val") == "superscript"
            for el in run:
                if el.tag == f"{W_NS}t":
                    text = el.text or ""
                    # Article numbers like 72¹ are written with a superscript: render as "72-1"
                    if superscript and text.isdigit() and parts and parts[-1][-1:].isdigit():
                        text = "-" + text
                    parts.append(text)
                elif el.tag in (f"{W_NS}br", f"{W_NS}tab"):
                    parts.append(" ")
        text = "".join(parts)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            lines.append(text)
    return lines


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    page = requests.get(PAGE_URL, headers=HEADERS, timeout=60)
    page.raise_for_status()
    docx_url = find_docx_url(page.text)
    version = find_version(page.text)

    docx = requests.get(docx_url, headers=HEADERS, timeout=120)
    docx.raise_for_status()
    docx_path = OUT_DIR / "darbo_kodeksas.docx"
    docx_path.write_bytes(docx.content)

    lines = docx_to_lines(docx_path)
    (OUT_DIR / "darbo_kodeksas.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    n_articles = sum(bool(re.match(r"\d+(-\d+)? straipsnis\.", line)) for line in lines)
    meta = {
        "act": "Lietuvos Respublikos darbo kodeksas",
        "etar_id": DK_ID,
        "page_url": PAGE_URL,
        "docx_url": docx_url,
        "version": version,
        "downloaded": datetime.now().isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(docx.content).hexdigest(),
        "n_paragraphs": len(lines),
        "n_article_headings": n_articles,
    }
    (OUT_DIR / "darbo_kodeksas_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Version: {version}")
    print(f"Saved {len(lines)} paragraphs, {n_articles} article headings -> {OUT_DIR}")


if __name__ == "__main__":
    main()
