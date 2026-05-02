"""LP realized-IRR sidecar normalizer.

Unifies the 6 pension PE parsers' outputs into a single
_enrich/lp_realized_irr.csv keyed by (investor_id, fund_id), consumed
by merge_enrichments.py.

Only rows with at least one of realized_irr or realized_multiple
non-null are emitted. Rows whose fund_name can't be matched against
funds.csv are dropped with a counter.

Usage (from repo root):
    python -m backend.data_pipeline.enrich_lp_realized_irr --profile public
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd


# Map each parser's logical name to the `investors.csv` LP name.
# Names must match investors.csv exactly (case sensitive).
#
# Parser status as of 2026-04-24:
#   PSERS       — working; produced the 54-row snapshot on disk when
#                 backend/data/_raw/psers/*.pdf was populated.
#   NYSCRF      — working parser, but PDFs are not published with per-fund
#                 IRR or multiple (Security Description + Date + Committed
#                 + Contributed + Distributions + Fair Value only), so every
#                 row drops at the no-IRR gate in normalize_parser_outputs.
#   CPPIB       — CPPIB is not in investors.csv; parser rows will drop at
#                 drops_no_investor_match.
#   WSIB        — parser targets a WSIB Holdings report under
#                 backend/data/_raw/wsib/; when that PDF is absent, parser
#                 returns an empty frame.
#   Oregon PERF — stubbed: quarterly performance PDFs are asset-class
#                 aggregates only, no per-fund PE data. Parser returns empty.
#   OMERS       — stubbed: OMERS reports PE at asset-class level only; per-
#                 fund detail would require an Ontario FIPPA request.
#                 Parser returns empty. Also, OMERS is not in investors.csv.
_PARSER_TO_LP_NAME: dict[str, str] = {
    "PSERS": "PSERS",
    "NYSCRF": "NYSCRF",
    "CPPIB": "CPPIB",
    "WSIB": "WSIB",
    "Oregon PERF": "Oregon PERF",
    "OMERS": "OMERS",
}


def match_fund_id(fund_name: str, funds: pd.DataFrame) -> int | None:
    """Three-tier fund_name -> fund_id lookup: exact, case-insensitive, prefix."""
    if not isinstance(fund_name, str) or not fund_name.strip():
        return None

    # Tier 1: exact
    hit = funds[funds["name"] == fund_name]
    if not hit.empty:
        return int(hit.iloc[0]["fund_id"])

    # Tier 2: case-insensitive strip
    lhs = fund_name.strip().lower()
    hit = funds[funds["name"].astype(str).str.strip().str.lower() == lhs]
    if not hit.empty:
        return int(hit.iloc[0]["fund_id"])

    # Tier 3: longest common prefix >= 10 chars
    best_id: int | None = None
    best_score = 0
    for _, row in funds.iterrows():
        candidate = str(row["name"]).lower()
        score = _longest_common_prefix_len(lhs, candidate)
        if score > best_score and score >= 10:
            best_score = score
            best_id = int(row["fund_id"])
    return best_id


def _longest_common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def normalize_parser_outputs(
    parser_outputs: dict[str, pd.DataFrame],
    investors: pd.DataFrame,
    funds: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    """Normalize every parser's DataFrame into (investor_id, fund_id,
    realized_irr, realized_multiple, as_of_date, source_parser) rows.

    Writes _enrich/lp_realized_irr.csv + lp_realized_irr_manifest.json.
    Returns the manifest dict.
    """
    t0 = time.time()

    # Build LP-name -> investor_id lookup
    lp_lookup: dict[str, int] = {}
    for _, row in investors.iterrows():
        lp_lookup[str(row["name"])] = int(row["investor_id"])

    rows: list[dict[str, Any]] = []
    total_input = 0
    drops_no_fund_match = 0
    drops_no_investor_match = 0

    for parser_name, df in parser_outputs.items():
        total_input += len(df)
        lp_name = _PARSER_TO_LP_NAME.get(parser_name, parser_name)
        investor_id = lp_lookup.get(lp_name)
        if investor_id is None:
            drops_no_investor_match += len(df)
            continue
        for _, prow in df.iterrows():
            irr = prow.get("realized_irr")
            mult = prow.get("realized_multiple")
            if pd.isna(irr) and pd.isna(mult):
                continue
            fund_id = match_fund_id(str(prow.get("fund_name", "")), funds)
            if fund_id is None:
                drops_no_fund_match += 1
                continue
            commit = prow.get("commitment_usd_millions")
            rows.append({
                "investor_id": investor_id,
                "fund_id": fund_id,
                "realized_irr": irr if pd.notna(irr) else None,
                "realized_multiple": mult if pd.notna(mult) else None,
                "commitment_usd_millions": (
                    float(commit) if pd.notna(commit) else None
                ),
                "as_of_date": None,  # parsers don't currently emit an as-of date
                "source_parser": parser_name,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(rows, columns=[
        "investor_id", "fund_id", "realized_irr",
        "realized_multiple", "commitment_usd_millions",
        "as_of_date", "source_parser",
    ])
    out_csv = out_dir / "lp_realized_irr.csv"
    # Missing raw PDFs make every parser return empty; do not blow away an
    # existing snapshot in that case.
    if len(df_out) == 0 and out_csv.exists():
        existing = pd.read_csv(out_csv)
        if len(existing) > 0:
            print(
                f"[enrich_lp_realized_irr] 0 rows emitted; preserving existing "
                f"{out_csv} ({len(existing)} rows).",
                flush=True,
            )
            return {
                "source": "lp_realized_irr",
                "run_at": datetime.now(timezone.utc).isoformat(),
                "row_count": int(len(existing)),
                "coverage_pct": 0.0,
                "filter_population_size": int(total_input),
                "errors": int(drops_no_fund_match + drops_no_investor_match),
                "wall_clock_seconds": round(time.time() - t0, 2),
                "note": "no rows produced this run; existing snapshot preserved",
            }
    df_out.to_csv(out_csv, index=False)

    manifest = {
        "source": "lp_realized_irr",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df_out)),
        "coverage_pct": round(100.0 * len(df_out) / max(total_input, 1), 2),
        "filter_population_size": int(total_input),
        "errors": int(drops_no_fund_match + drops_no_investor_match),
        "wall_clock_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "lp_realized_irr_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _import_parsers() -> dict[str, Callable[[], pd.DataFrame]]:
    """Import the 6 parsers lazily. Returns {parser_name: thunk}."""
    from backend.data_pipeline.scrape_pension_cppib_pe import CPPIBPrivateEquityParser
    from backend.data_pipeline.scrape_pension_nyscrf_asset_listing import NYSCRFAssetListingParser
    from backend.data_pipeline.scrape_pension_psers_pe import PSERSPrivateEquityParser
    from backend.data_pipeline.scrape_pension_wsib_ho import WSIBHoldingsParser
    from backend.data_pipeline.scrape_pension_oregon_perf import OregonPERFParser
    from backend.data_pipeline.scrape_pension_omers_annual import OMERSAnnualReportParser
    return {
        "CPPIB": lambda: CPPIBPrivateEquityParser().run(),
        "NYSCRF": lambda: NYSCRFAssetListingParser().run(),
        "PSERS": lambda: PSERSPrivateEquityParser().run(),
        "WSIB": lambda: WSIBHoldingsParser().run(),
        "Oregon PERF": lambda: OregonPERFParser().run(),
        "OMERS": lambda: OMERSAnnualReportParser().run(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    args = ap.parse_args()

    profile_dir = Path(args.data_root) / args.profile
    investors = pd.read_csv(profile_dir / "investors.csv")
    funds = pd.read_csv(profile_dir / "funds.csv")

    print("[enrich_lp_realized_irr] running 6 pension parsers...", flush=True)
    parsers = _import_parsers()
    outputs = {}
    for name, thunk in parsers.items():
        try:
            df = thunk()
        except Exception as exc:
            print(f"  {name}: FAILED ({exc})", flush=True)
            df = pd.DataFrame()
        outputs[name] = df
        print(f"  {name}: {len(df)} rows", flush=True)

    out_dir = profile_dir / "_enrich"
    manifest = normalize_parser_outputs(
        parser_outputs=outputs, investors=investors, funds=funds, out_dir=out_dir,
    )
    print(
        f"[enrich_lp_realized_irr] {manifest['row_count']}/{manifest['filter_population_size']} rows "
        f"emitted ({manifest['coverage_pct']:.1f}%); errors={manifest['errors']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
