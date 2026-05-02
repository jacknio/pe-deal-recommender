"""PPM text enricher — gated by INCLUDE_PPM_TEXT env var.

PPMs are GP-confidential. When INCLUDE_PPM_TEXT=1:
  - Every PPM must have an entry in backend/data/_raw/ppm_provenance.csv
    documenting source + permission. Build raises RuntimeError if the
    provenance log is missing.
  - Provenance log is echoed into the profile output dir for audit.

When INCLUDE_PPM_TEXT=0 (default), returns df unchanged with empty
ppm_text column.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


PPM_DIR = Path("backend/data/_raw/ppm")
PROVENANCE_CSV = Path("backend/data/_raw/ppm_provenance.csv")


def is_enabled() -> bool:
    return os.environ.get("INCLUDE_PPM_TEXT", "0") == "1"


def enrich(funds: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    out = funds.copy()
    if "ppm_text" not in out.columns:
        out["ppm_text"] = ""

    if not is_enabled():
        return out

    if not PROVENANCE_CSV.exists():
        raise RuntimeError(
            "INCLUDE_PPM_TEXT=1 but provenance log missing at "
            f"{PROVENANCE_CSV}. Refusing to train on undocumented PPMs."
        )
    provenance = pd.read_csv(PROVENANCE_CSV)
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance.to_csv(output_dir / "provenance_log.csv", index=False)

    # v1 leaves PDF extraction as a follow-up; ppm_text stays empty.
    # This keeps the flag-toggle wired end-to-end without requiring real
    # PPM PDFs at build time.
    return out
