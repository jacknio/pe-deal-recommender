"""Schedule D 7.B.1 enrichment contract tests (D19).

Does NOT exercise the 428 MB bulk ZIP — fixture-level only. Hits the
three invariants that must hold for merge_enrichments to join correctly:

1. `_normalize_fund_name` collapses common legal-suffix / punctuation
   variants to the same key, and that key is exactly what the sidecar
   stores (so matching inside merge_enrichments is an exact lookup,
   not a fuzzy match that would risk silent drift).
2. `ingest()` filters to `Fund Type == "Private Equity Fund"` and
   dedupes per PFID taking the latest FilingID.
3. The merge stamps funds.csv with `pfid` + GAV-backed
   `target_size_usd_millions` only where the current size is the
   0.5 sentinel; observed disclosed sizes are left alone.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from backend.data_pipeline.enrich_sec_adv_schedule_d_7b1 import (
    _normalize_fund_name,
    ingest,
)
from backend.data_pipeline.merge_enrichments import _apply_schedule_d_7b1


# ── (1) Name normalization ─────────────────────────────────────────

@pytest.mark.parametrize("a,b", [
    ("KKR North America Fund XIII, L.P.", "KKR NORTH AMERICA FUND XIII L.P."),
    ("Blackstone Capital Partners VIII, LP", "BLACKSTONE CAPITAL PARTNERS VIII LP"),
    ("Apollo Fund IX (Parallel), LLC", "Apollo Fund IX Parallel LLC"),
    ("Carlyle/Riverstone Global Fund II", "Carlyle Riverstone Global Fund II"),
])
def test_normalize_collapses_variants(a, b):
    assert _normalize_fund_name(a) == _normalize_fund_name(b)


def test_normalize_handles_none_and_empty():
    assert _normalize_fund_name(None) == ""
    assert _normalize_fund_name("") == ""
    assert _normalize_fund_name("   ,..  ") == ""


# ── (2) ingest() filter + dedupe invariants ────────────────────────

def _build_tiny_7b1_zip(tmp_path: Path) -> Path:
    """Make a miniature bulk ZIP containing exactly `IA_Schedule_D_7B1...csv`
    with 7 rows: 4 PE funds (2 of them re-filings of the same PFID at
    different FilingIDs) + 3 hedge funds. Exercises both the Fund Type
    filter and the latest-per-PFID dedupe."""
    csv_body = (
        "FilingID,Fund Name,Fund ID,ReferenceID,State,Country,"
        "3(c)(1) Exclusion,3(c)(7) Exclusion,Master Fund,Feeder Fund,"
        "Master Fund Name,Master Fund ID,Fund of Funds,"
        "Fund Invested Self or Related,Fund Invested in Securities,"
        "Fund Type,Fund Type Other,Gross Asset Value,Minimum Investment,"
        "Owners,%Owned You or Related,%Owned Funds,Sales Limited,"
        "%Owned Non-US,Subadviser,Other IAs Advise,Clients Solicited,"
        "Percentage Invested,Exempt from Registration,Annual Audit,GAAP,"
        "FS Distributed,Unqualified Opinion,Prime Brokers,Custodians,"
        "Administrator,% Assets Valued,Marketing\n"
        # PE fund A, older filing (lower GAV)
        "100,Apollo Fund IX (Parallel) LP,805-1111,,DE,USA,N,Y,Y,N,,,N,N,N,"
        "Private Equity Fund,,1000000000,5000000,50,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
        # PE fund A, newer filing (higher GAV) — this one should win
        "200,Apollo Fund IX (Parallel) LP,805-1111,,DE,USA,N,Y,Y,N,,,N,N,N,"
        "Private Equity Fund,,3000000000,5000000,55,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
        # PE fund B (master)
        "300,KKR North America Fund XII LP,805-2222,,DE,USA,N,Y,Y,N,,,N,N,N,"
        "Private Equity Fund,,2500000000,10000000,80,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
        # PE fund C (feeder of B)
        "300,KKR NA Fund XII Feeder LP,805-3333,,DE,USA,N,Y,N,Y,KKR North America Fund XII LP,805-2222,N,N,N,"
        "Private Equity Fund,,500000000,1000000,20,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
        # 3 hedge funds — must be filtered out
        "400,XYZ Macro Fund LP,805-4444,,DE,USA,N,Y,N,N,,,N,N,N,"
        "Hedge Fund,,750000000,1000000,30,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
        "500,XYZ Equity Hedge Fund LP,805-5555,,DE,USA,N,Y,N,N,,,N,N,N,"
        "Hedge Fund,,1200000000,1000000,40,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
        "600,XYZ Credit Fund LP,805-6666,,DE,USA,N,Y,N,N,,,N,N,N,"
        "Hedge Fund,,800000000,1000000,45,0,100,N,0,N,N,N,0,N,Y,Y,Y,Yes,N,Y,Y,100,N\n"
    )
    zip_path = tmp_path / "tiny_adv.zip"
    inner_name = (
        "adv-filing-data-20111105-20241231-part2/"
        "IA_Schedule_D_7B1_20111105_20241231.csv"
    )
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr(inner_name, csv_body.encode("cp1252"))
    return zip_path


def test_ingest_filters_to_pe_and_keeps_latest_per_pfid(tmp_path):
    zp = _build_tiny_7b1_zip(tmp_path)
    sidecar, stats = ingest(zp)
    assert stats.total_rows == 7
    assert stats.pe_fund_rows == 4  # 2 Apollo (same PFID) + 1 KKR master + 1 KKR feeder
    assert stats.unique_pfids == 3
    assert len(sidecar) == 3

    apollo = sidecar[sidecar["pfid"] == "805-1111"].iloc[0]
    # Latest FilingID=200 → GAV=$3B, not the older $1B row
    assert float(apollo["gav_usd"]) == 3_000_000_000
    assert apollo["filing_id"] == "200"

    kkr_master = sidecar[sidecar["pfid"] == "805-2222"].iloc[0]
    assert bool(kkr_master["is_master"]) is True
    assert kkr_master["master_pfid"] == ""

    kkr_feeder = sidecar[sidecar["pfid"] == "805-3333"].iloc[0]
    assert bool(kkr_feeder["is_master"]) is False
    assert kkr_feeder["master_pfid"] == "805-2222"


# ── (3) merge_enrichments._apply_schedule_d_7b1 invariants ──────────

def test_apply_schedule_d_stamps_pfid_and_replaces_sentinel_only():
    funds = pd.DataFrame({
        "fund_id": [1, 2, 3, 4],
        "name": [
            "Apollo Fund IX Parallel L.P.",      # normalized matches sidecar
            "KKR North America Fund XII, LP",    # normalized matches master
            "Some Other Fund, L.P.",             # no match
            "Apollo Fund IX Parallel L.P.",      # duplicate name, observed size — should stay
        ],
        "target_size_usd_millions": [0.5, 0.5, 0.5, 2500.0],  # last is disclosed
    })
    sidecar = pd.DataFrame({
        "fund_name_raw": ["Apollo Fund IX Parallel LP", "KKR North America Fund XII LP"],
        "fund_name_normalized": ["apollo fund ix parallel", "kkr north america fund xii"],
        "pfid": ["805-1111", "805-2222"],
        "gav_usd": [3_000_000_000, 2_500_000_000],
        "is_master": [False, True],
        "master_pfid": ["", ""],
        "state": ["DE", "DE"],
        "country": ["USA", "USA"],
    })
    merged = _apply_schedule_d_7b1(funds, sidecar)

    # PFID stamped on rows 0, 1, 3 (names match); row 2 stays null
    assert merged.loc[0, "pfid"] == "805-1111"
    assert merged.loc[1, "pfid"] == "805-2222"
    assert pd.isna(merged.loc[2, "pfid"]) or merged.loc[2, "pfid"] == ""
    assert merged.loc[3, "pfid"] == "805-1111"

    # Sentinel (0.5) replaced with GAV-in-millions; observed 2500.0 stays put
    assert merged.loc[0, "target_size_usd_millions"] == 3000.0  # 3B / 1e6
    assert merged.loc[1, "target_size_usd_millions"] == 2500.0  # 2.5B / 1e6
    assert pd.isna(merged.loc[2, "target_size_usd_millions"]) or \
           merged.loc[2, "target_size_usd_millions"] == 0.5  # no-match keeps sentinel
    assert merged.loc[3, "target_size_usd_millions"] == 2500.0  # observed stays

    # target_size_estimated flag toggled only for sentinel-replaced rows
    assert bool(merged.loc[0, "target_size_estimated"]) is True
    assert bool(merged.loc[1, "target_size_estimated"]) is True
    # Row 3 had observed size, shouldn't be flagged estimated
    assert bool(merged.loc[3, "target_size_estimated"]) is False


def test_apply_schedule_d_is_noop_on_empty_sidecar():
    funds = pd.DataFrame({
        "fund_id": [1],
        "name": ["Some Fund L.P."],
        "target_size_usd_millions": [0.5],
    })
    merged = _apply_schedule_d_7b1(funds, pd.DataFrame())
    # No-op — funds shouldn't gain pfid column when sidecar is empty
    assert "pfid" not in merged.columns or merged["pfid"].isna().all()
