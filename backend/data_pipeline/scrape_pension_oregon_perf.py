"""Oregon PERF quarterly performance report parser — aggregate-only stub.

Oregon Public Employees Retirement Fund (Oregon PERF) publishes quarterly
"Summary of Performance — Net of Fees" PDFs via the Oregon State Treasury.
These documents (e.g., operf_q4_2023.pdf, operf_q4_2024.pdf, operf_q3_2025.pdf)
are single-page reports that show total fund and asset-class level rates of
return (YTD / 1-year / 3-year / 5-year) alongside aggregate market values in
USD thousands.

**No per-fund PE data is present in these PDFs.**  The quarterly performance
report lists only top-level asset-class aggregates (e.g., "TOTAL OPERF REGULAR
ACCOUNT") — there are no fund names, vintages, commitments, IRRs, or multiples
at the individual PE partnership level.  Per-fund private equity holdings would
require a separate holdings report (schedule of investments) that Oregon State
Treasury does not publish in machine-readable form in these quarterly PDFs.

Coverage: 0 — this parser always returns an empty DataFrame.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from backend.data_pipeline.base import Scraper, ScrapeContract


_LP_NAME = "Oregon PERF"

_COLUMNS = [
    "fund_name",
    "gp_firm_name",
    "vintage_year",
    "commitment_usd_millions",
    "realized_irr",
    "realized_multiple",
]

_RAW_DIR = Path("backend/data/_raw/oregon")


def parse_oregon_perf_pdf(pdf_path: Path) -> pd.DataFrame:
    """Attempt to parse a single Oregon PERF quarterly performance PDF.

    These PDFs are aggregate-only (single-page quarterly summaries of total
    fund returns by asset class). No per-fund PE rows are present, so this
    function always returns an empty DataFrame with the correct schema.

    Parameters
    ----------
    pdf_path:
        Path to a .pdf file from Oregon State Treasury quarterly reports.

    Returns
    -------
    pd.DataFrame
        Empty DataFrame with columns: fund_name, gp_firm_name, vintage_year,
        commitment_usd_millions, realized_irr, realized_multiple.
    """
    return pd.DataFrame(columns=_COLUMNS)


class OregonPERFParser(Scraper):
    """Oregon PERF quarterly performance report parser (aggregate-only stub).

    Oregon State Treasury's public quarterly PDFs show only top-level asset-
    class totals and benchmark returns.  No individual PE fund names, vintage
    years, commitment amounts, IRRs, or investment multiples appear in these
    documents.  A per-fund schedule of investments is not publicly released
    in machine-readable form in the files available at:

      https://www.oregon.gov/treasury/invested-for-oregon/pages/performance-holdings.aspx

    This parser satisfies the interface contract (same as other pension scrapers)
    and returns an empty DataFrame with the correct schema so that the build
    pipeline does not hard-fail on this LP.

    Coverage: 0 rows.  Flag: aggregate-only.
    """

    name = "oregon_perf"
    lp_name = _LP_NAME

    _RAW_SUBDIR: Path = _RAW_DIR

    def __init__(self, output_dir: Path | None = None) -> None:
        # Default output_dir so `OregonPERFParser()` works from the
        # realized-IRR orchestrator (mirrors CPPIB/PSERS/NYSCRF which all
        # bypass Scraper.__init__ entirely). Downstream writes land under
        # backend/data/_raw/oregon/ where the raw PDFs already live.
        super().__init__(output_dir or self._RAW_SUBDIR)

    def scrape(self) -> pd.DataFrame:
        print(
            "[stub] Oregon PERF: quarterly performance PDFs are aggregate-only "
            "(asset-class totals / benchmark returns only); no per-fund PE data "
            "is available in these documents — returning empty DataFrame.",
            file=sys.stderr,
        )
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        return ScrapeContract(
            source_name="OregonPERF_quarterly_PDF_aggregate_stub",
            expected_min_rows=0,
            expected_max_rows=1,
        )
