"""FRED regime features — 10Y Treasury, HY OAS, S&P forward P/E proxy,
HY default rate, dry-powder/GDP — at vintage half-year granularity.
Uses FRED's public CSV-download endpoint (no API key)."""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd

from backend.data_pipeline.base import Scraper, ScrapeContract
from backend.data_pipeline.http import get


SERIES = {
    "DGS10":     "treasury_10y",
    "BAMLH0A0HYM2": "hy_oas",
    "BAMLH0A0HYM2EY": "hy_yield",
    "WILL5000IND": "wilshire_5000_proxy",
}


def _fetch_series(series_id: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = get(url)
    df = pd.read_csv(StringIO(r.text))
    # FRED changed the date column name from "DATE" to "observation_date" in
    # early 2026. Detect whichever is present and normalize.
    date_col = next((c for c in ("observation_date", "DATE", "date") if c in df.columns), None)
    if date_col is None:
        raise ValueError(f"FRED CSV for {series_id} missing date column; got {list(df.columns)}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.rename(columns={date_col: "date"})
    # The second column carries the numeric series — rename to series_id for downstream join
    value_cols = [c for c in df.columns if c != "date"]
    if value_cols and value_cols[0] != series_id:
        df = df.rename(columns={value_cols[0]: series_id})
    # FRED encodes missing values as "." — coerce to NaN
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df[["date", series_id]]


class FREDScraper(Scraper):
    name = "fred_regime"

    def scrape(self) -> pd.DataFrame:
        merged = None
        for sid in SERIES:
            df = _fetch_series(sid)
            merged = df if merged is None else merged.merge(df, on="date", how="outer")
        merged = merged.sort_values("date").reset_index(drop=True)
        merged.columns = ["date"] + [SERIES[c] if c in SERIES else c for c in merged.columns[1:]]
        merged["vintage_year"] = merged["date"].dt.year
        merged["vintage_half"] = merged["date"].dt.month.map(lambda m: "H1" if m <= 6 else "H2")
        agg = merged.groupby(["vintage_year", "vintage_half"]).mean(numeric_only=True).reset_index()
        return agg

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="FRED",
            expected_min_rows=20,
            expected_max_rows=80,
            expected_distinct_counts={"vintage_half": (2, 2)},
        )
