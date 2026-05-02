"""LP IPS (Investment Policy Statement) text enricher.

Reads PDFs from backend/data/_raw/ips/<lp_name_slug>.pdf, extracts first
30 pages of text, attaches as ips_text column on investors.csv. Returns
the input df unchanged (with empty ips_text) if pdfplumber is missing
or no PDFs are present. Never raises.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


IPS_DIR = Path("backend/data/_raw/ips")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def enrich(investors: pd.DataFrame) -> pd.DataFrame:
    out = investors.copy()
    if "ips_text" not in out.columns:
        out["ips_text"] = ""

    try:
        import pdfplumber
    except ImportError:
        return out

    if not IPS_DIR.exists():
        return out

    texts: list[str] = []
    for name in out["name"]:
        slug = _slugify(str(name))
        path = IPS_DIR / f"{slug}.pdf"
        if not path.exists():
            texts.append("")
            continue
        try:
            with pdfplumber.open(path) as pdf:
                t = "\n".join((p.extract_text() or "") for p in pdf.pages[:30])
            texts.append(t[:50_000])
        except Exception:
            texts.append("")
    out["ips_text"] = texts
    return out
