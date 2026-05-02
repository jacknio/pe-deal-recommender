"""SEC Form ADV Schedule D Section 7.B.1 private-fund ingestion.

Every SEC-registered investment adviser files Form ADV Schedule D with
one row per private fund they manage. The 7.B.1 block carries the
fund's persistent Private Fund Identification Number (PFID), fund type
(Hedge / Liquidity / Private Equity / Real Estate / Securitized Asset
/ Venture Capital / Other), master/feeder linkage, gross asset value
(GAV), minimum investment, beneficial owner counts, and service
providers (auditor, custodian, administrator, marketer).

For a PE recommender this is a goldmine: ~5–20k unique PE fund rows
keyed on a persistent ID, filtered out of the much larger Schedule D
universe (which is ~80% hedge funds by count).

Source:
    https://www.sec.gov/foia-services/frequently-requested-documents/form-adv-data
    → `adv-filing-data-20111105-20241231-part2.zip` (428 MB, covers
    the modern ADV era through 2024-12-31).

Inside the ZIP the main fund identification table is
`IA_Schedule_D_7B1_20111105_20241231.csv`. Each fund appears once per
filing (advisers refile annually), so we dedupe by `Fund ID` (PFID)
taking the row with the highest `FilingID` — the latest reported GAV.

Usage (one-shot; outputs a sidecar consumed by merge_enrichments.py):
    # Download + parse + emit sidecar in one shot:
    python -m backend.data_pipeline.enrich_sec_adv_schedule_d_7b1 --profile public

    # Skip the 428 MB download (reuse existing local ZIP):
    python -m backend.data_pipeline.enrich_sec_adv_schedule_d_7b1 --profile public --no-download

The resulting sidecar lives at
`backend/data/<profile>/_enrich/adv_schedule_d_7b1.csv` and
`merge_enrichments.py::_apply_schedule_d_7b1` picks it up to stamp
funds.csv with `pfid`, `is_master`, `master_pfid`, and GAV-backed
`target_size_usd_millions` where the current value is the
`build_dataset` 0.5-sentinel placeholder.

Caveats (deliberately out of scope for this pass):
    - Fund names in 7B1 can differ from pension disclosures (e.g.
      "KKR NORTH AMERICA FUND XIII (AIV) L.P." vs "KKR North
      America Fund XIII, L.P."). Match is case-insensitive exact on
      a normalized form first, then fuzzy as a fallback (implemented
      inside merge_enrichments.py, not here).
    - Non-US / unregistered GPs don't file Form ADV so their funds
      never appear here (Permira, EQT, Hg, and many APAC GPs).
    - Master/feeder linkage via `Master Fund ID` may cross PFIDs not
      present in the snapshot — treat as a foreign key that may point
      nowhere.
"""
from __future__ import annotations

import argparse
import io
import re
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


_BULK_URL = "https://www.sec.gov/files/adv-filing-data-20111105-20241231-part2.zip"
_BULK_ZIP_PATH = Path("backend/data/_raw/sec_adv_schedule_d/adv-filing-data-part2.zip")
_INNER_CSV = (
    "adv-filing-data-20111105-20241231-part2/"
    "IA_Schedule_D_7B1_20111105_20241231.csv"
)
_SIDECAR_COLUMNS = [
    "fund_name_raw",
    "fund_name_normalized",
    "pfid",
    "gav_usd",
    "is_master",
    "master_pfid",
    "state",
    "country",
    "minimum_investment_usd",
    "owners",
    "auditor",
    "custodian",
    "administrator",
    "filing_id",
]


_FUND_TYPE_PE = "Private Equity Fund"


def _normalize_fund_name(name: str) -> str:
    """Lowercase + strip punctuation + collapse whitespace.

    Used as the fuzzy-match key so `"KKR North America Fund XIII, L.P."`
    and `"KKR NORTH AMERICA FUND XIII L.P."` collide.
    """
    if name is None:
        return ""
    s = str(name).strip().lower()
    # Strip common legal suffixes + punctuation to stabilize the join key.
    s = re.sub(r"\b(l\.?p\.?|l\.?l\.?c\.?|ltd\.?|inc\.?|gp|limited partnership)\b", "", s)
    s = re.sub(r"[,\.\(\)&/\\\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _download_bulk_zip(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 100_000_000:
        print(f"[adv_7b1] reusing existing {target} ({target.stat().st_size/1e6:.1f} MB)",
              file=sys.stderr)
        return
    req = urllib.request.Request(
        _BULK_URL,
        headers={"User-Agent": "PE-recommender research-bot (educational use)"},
    )
    print(f"[adv_7b1] downloading {_BULK_URL}...", file=sys.stderr)
    with urllib.request.urlopen(req) as resp, target.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    print(f"[adv_7b1] downloaded {target.stat().st_size/1e6:.1f} MB", file=sys.stderr)


def _read_7b1(zip_path: Path) -> pd.DataFrame:
    """Stream the 7B1 CSV from inside the bulk ZIP without full extraction.

    SEC publishes this as Windows-1252 (a.k.a. cp1252) — fund names contain
    non-ASCII chars (registered trademark, en-dash, fancy apostrophes) that
    break utf-8 decoding. cp1252 is a safe superset for Western fund names.
    """
    with zipfile.ZipFile(zip_path) as z:
        with z.open(_INNER_CSV) as f:
            raw = f.read()
    return pd.read_csv(
        io.BytesIO(raw),
        dtype=str,
        low_memory=False,
        encoding="cp1252",
    )


def _to_float_dollars(series: pd.Series) -> pd.Series:
    # GAV is emitted as bare digit strings (no commas, no $). Safe numeric
    # coercion with NaN on empty / non-numeric cells.
    return pd.to_numeric(series, errors="coerce")


@dataclass
class SummaryStats:
    total_rows: int
    pe_fund_rows: int
    unique_pfids: int
    rows_after_latest_per_pfid: int


def ingest(
    zip_path: Path = _BULK_ZIP_PATH,
    filter_fund_type: str = _FUND_TYPE_PE,
) -> tuple[pd.DataFrame, SummaryStats]:
    """Parse the 7B1 CSV and return one row per PE fund PFID.

    Returns (sidecar_df, stats). sidecar_df has exactly `_SIDECAR_COLUMNS`.
    """
    raw = _read_7b1(zip_path)
    total_rows = len(raw)
    pe_rows = raw[raw["Fund Type"] == filter_fund_type].copy()
    pe_count = len(pe_rows)

    # Sort by FilingID ascending (stringly numeric is fine — FilingIDs are
    # monotonically increasing integers stored as strings) then keep last
    # row per `Fund ID`. That gives us the most recent GAV per fund.
    pe_rows["_filing_int"] = pd.to_numeric(pe_rows["FilingID"], errors="coerce")
    pe_rows = pe_rows.sort_values("_filing_int", kind="stable", na_position="first")
    deduped = pe_rows.drop_duplicates(subset=["Fund ID"], keep="last").copy()
    unique_pfids = deduped["Fund ID"].nunique()

    sidecar = pd.DataFrame({
        "fund_name_raw": deduped["Fund Name"].astype(str),
        "fund_name_normalized": deduped["Fund Name"].astype(str).map(_normalize_fund_name),
        "pfid": deduped["Fund ID"].astype(str),
        "gav_usd": _to_float_dollars(deduped["Gross Asset Value"]),
        "is_master": (deduped["Master Fund"].fillna("") == "Y"),
        "master_pfid": deduped["Master Fund ID"].fillna("").astype(str),
        "state": deduped["State"].fillna("").astype(str),
        "country": deduped["Country"].fillna("").astype(str),
        "minimum_investment_usd": _to_float_dollars(deduped["Minimum Investment"]),
        "owners": pd.to_numeric(deduped["Owners"], errors="coerce"),
        "auditor": deduped.get("Annual Audit", pd.Series([""] * len(deduped))).fillna(""),
        "custodian": deduped["Custodians"].fillna("").astype(str),
        "administrator": deduped["Administrator"].fillna("").astype(str),
        "filing_id": deduped["FilingID"].astype(str),
    })[_SIDECAR_COLUMNS].reset_index(drop=True)

    stats = SummaryStats(
        total_rows=total_rows,
        pe_fund_rows=pe_count,
        unique_pfids=unique_pfids,
        rows_after_latest_per_pfid=len(sidecar),
    )
    return sidecar, stats


def write_sidecar(profile: str, sidecar: pd.DataFrame) -> Path:
    out_dir = Path(f"backend/data/{profile}/_enrich")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "adv_schedule_d_7b1.csv"
    sidecar.to_csv(out_path, index=False)
    return out_path


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument(
        "--no-download", action="store_true",
        help="skip the 428 MB download and reuse existing local ZIP",
    )
    ap.add_argument(
        "--zip-path", type=Path, default=_BULK_ZIP_PATH,
        help=f"override local ZIP path (default: {_BULK_ZIP_PATH})",
    )
    args = ap.parse_args(argv)

    if not args.no_download:
        _download_bulk_zip(args.zip_path)

    if not args.zip_path.exists():
        print(f"[adv_7b1] ERROR: {args.zip_path} missing; rerun without --no-download",
              file=sys.stderr)
        return 1

    sidecar, stats = ingest(args.zip_path)
    out_path = write_sidecar(args.profile, sidecar)
    print(
        f"[adv_7b1] total_filings={stats.total_rows:,} "
        f"pe_fund_rows={stats.pe_fund_rows:,} "
        f"unique_pfids={stats.unique_pfids:,} "
        f"wrote {out_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
