"""Scraper ABC + ScrapeContract dataclass.

Every scraper:
- inherits Scraper
- emits two artifacts to its output dir:
  1. <name>_raw.parquet (the scraped dataset)
  2. <name>_contract.json (ScrapeContract-as-JSON)
- ScrapeContract enforces upstream-drift detection — failing the contract
  fails the whole dataset build (per spec §11 R4).
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class ScrapeContract:
    """Per-scrape contract — upstream-drift detection.

    Build fails if any check violates: row count out of bounds,
    distinct value count out of bounds, golden-row hash mismatch, or
    fingerprint of source content shifts unexpectedly.
    """
    source_name: str
    expected_min_rows: int
    expected_max_rows: int
    expected_distinct_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    golden_row_fingerprints: dict[str, str] = field(default_factory=dict)
    fetch_checksum: str = ""
    fetched_at: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self, df: pd.DataFrame) -> None:
        """Raise ValueError on contract violation."""
        n = len(df)
        if not (self.expected_min_rows <= n <= self.expected_max_rows):
            raise ValueError(
                f"{self.source_name}: row count {n} outside [{self.expected_min_rows},"
                f"{self.expected_max_rows}]"
            )
        for col, (lo, hi) in self.expected_distinct_counts.items():
            if col in df.columns:
                d = df[col].nunique()
                if not (lo <= d <= hi):
                    raise ValueError(
                        f"{self.source_name}.{col}: distinct count {d} outside [{lo},{hi}]"
                    )
        # Golden row fingerprints checked by individual scrapers post-extract.


class Scraper(ABC):
    """Base class for all scrapers."""

    name: str  # subclass sets

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def scrape(self) -> pd.DataFrame:
        """Fetch + parse + return a dataframe. May raise."""

    @abstractmethod
    def contract(self) -> ScrapeContract:
        """Return the ScrapeContract this scraper enforces."""

    def run(self) -> pd.DataFrame:
        """Standard run flow: scrape, validate against contract, persist."""
        df = self.scrape()
        contract = self.contract()
        contract.validate(df)
        df.to_parquet(self.output_dir / f"{self.name}_raw.parquet", index=False)
        (self.output_dir / f"{self.name}_contract.json").write_text(
            json.dumps(contract.to_json(), indent=2, default=str)
        )
        return df
