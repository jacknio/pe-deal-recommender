"""Synthetic fixture for NYSCRF asset-listing parser unit tests.

Provides a callable that returns synthetic pdfplumber-style word-group data
(per-page lists of word dicts) and table structures mirroring the real NYSCRF
asset listing PDF.

Usage::

    from tests.fixtures.nyscrf_asset_listing_sample import (
        nyscrf_pe_word_groups,
        nyscrf_mixed_tables,
    )
"""
from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_words_for_row(
    fund_name: str,
    date: str,
    commitment: str,
    contributed: str,
    distributions: str,
    fair_value: str,
    total_value: str,
    top: float,
) -> list[dict[str, Any]]:
    """Build a list of pdfplumber-style word dicts for one PE fund row.

    Positions are synthetic but monotonically increasing per token so that
    the word-group sorter produces a stable left-to-right order.
    """
    tokens = fund_name.split() + [date, commitment, contributed, distributions, fair_value, total_value]
    words = []
    x = 20.0
    for tok in tokens:
        words.append({"text": tok, "x0": x, "top": top})
        x += len(tok) * 6.5 + 4.0
    return words


# ---------------------------------------------------------------------------
# PE word groups fixture
# ---------------------------------------------------------------------------

def nyscrf_pe_word_groups() -> list[list[list[dict[str, Any]]]]:
    """Return a list of per-page word groups for the PE direct-fund section.

    Shape: pages -> rows -> words.

    Page 0: 3 valid PE fund rows + 1 header row (should be ignored).
    Page 1: 2 more valid PE fund rows.
    Page 2: A non-PE heading page (should not be processed as PE data).
    """
    # Header row (should be skipped — no date token in it)
    header_words = [
        {"text": "Security", "x0": 19.7, "top": 90.0},
        {"text": "Description", "x0": 80.0, "top": 90.0},
        {"text": "Date", "x0": 254.8, "top": 90.0},
        {"text": "Committed", "x0": 294.9, "top": 90.0},
        {"text": "Contributed", "x0": 352.0, "top": 90.0},
        {"text": "Distributions", "x0": 408.7, "top": 90.0},
        {"text": "Value", "x0": 478.2, "top": 90.0},
        {"text": "Value", "x0": 536.6, "top": 90.0},
    ]

    # Valid fund rows on page 0
    row0 = _make_words_for_row(
        "Blackstone Capital Partners VIII, LP",
        "03/29/19",
        "500,000,000",
        "351,588,531",
        "26,274,783",
        "398,450,592",
        "424,725,375",
        top=107.0,
    )
    row1 = _make_words_for_row(
        "Apollo Investment Fund IX, LP",
        "06/30/17",
        "480,000,000",
        "449,549,854",
        "202,367,356",
        "483,000,816",
        "685,368,172",
        top=117.0,
    )
    row2 = _make_words_for_row(
        "Hellman & Friedman Capital Partners IX, LP",
        "10/04/18",
        "325,000,000",
        "330,360,243",
        "33,554,638",
        "460,968,418",
        "494,523,056",
        top=127.0,
    )

    page0_groups = [header_words, row0, row1, row2]

    # Valid fund rows on page 1
    row3 = _make_words_for_row(
        "Clearlake Capital Partners VI, LP",
        "03/30/20",
        "180,000,000",
        "188,471,074",
        "29,233,466",
        "286,427,762",
        "315,661,228",
        top=107.0,
    )
    row4 = _make_words_for_row(
        "Brookfield Capital Partners V, LP",
        "12/20/18",
        "400,000,000",
        "418,159,085",
        "68,348,722",
        "531,426,451",
        "599,775,173",
        top=117.0,
    )

    page1_groups = [row3, row4]

    # Page 2 represents a non-PE section — no valid PE rows should be returned
    # (the section detection is handled at page level, not word-group level;
    #  here we just include a row that looks like a Real Estate fund to confirm
    #  that if somehow passed in it doesn't break the row parser)
    row_re = _make_words_for_row(
        "Blackstone Real Estate Partners IX, LP",
        "04/12/19",
        "300,000,000",
        "290,000,000",
        "15,000,000",
        "340,000,000",
        "355,000,000",
        top=107.0,
    )
    page2_groups = [row_re]

    return [page0_groups, page1_groups, page2_groups]


# ---------------------------------------------------------------------------
# Table-format fixture (for _rows_from_tables unit tests)
# ---------------------------------------------------------------------------

def nyscrf_mixed_tables() -> dict[str, list[list[list[str | None]]]]:
    """Return synthetic table structures.

    Keys
    ----
    ``pe_tables``:
        Tables from a PE section page — 3 valid rows.
    ``re_tables``:
        Tables from a Real Estate section page — should be excluded when only
        pe_tables are passed to the helper.
    ``malformed_tables``:
        Tables with rows that are missing numeric columns or have bad data.
    """
    # PE tables: [fund_name, date, commitment, contributed, distributions, fair, total]
    pe_table: list[list[str | None]] = [
        # Header row (skipped by _rows_from_tables because date not in position 1)
        ["Security Description", "Date", "Committed", "Contributed", "Distributions", "Fair Value", "Total Value"],
        ["Blackstone Capital Partners VIII, LP", "03/29/19", "500,000,000", "351,588,531", "26,274,783", "398,450,592", "424,725,375"],
        ["Apollo Investment Fund IX, LP", "06/30/17", "480,000,000", "449,549,854", "202,367,356", "483,000,816", "685,368,172"],
        ["Hellman & Friedman Capital Partners IX, LP", "10/04/18", "325,000,000", "330,360,243", "33,554,638", "460,968,418", "494,523,056"],
    ]

    # Real Estate table — same column structure but different fund names
    re_table: list[list[str | None]] = [
        ["Security Description", "Date", "Committed", "Contributed", "Distributions", "Fair Value", "Total Value"],
        ["Blackstone Real Estate Partners IX, LP", "04/12/19", "300,000,000", "290,000,000", "15,000,000", "340,000,000", "355,000,000"],
    ]

    # Malformed rows: missing columns, zero commitment, non-numeric commitment
    malformed_table: list[list[str | None]] = [
        ["Security Description", "Date", "Committed"],       # Only 3 cols — kept if date+commitment valid
        ["Bad Fund No Date", "", "100,000,000", "90,000,000", "5,000,000", "105,000,000", "110,000,000"],  # no date
        ["Zero Commitment Fund, LP", "01/01/20", "0", "0", "0", "0", "0"],           # zero commitment
        ["NonNumeric Fund, LP", "01/01/20", "N/A", "0", "0", "0", "0"],             # non-numeric commitment
        [None, "01/01/20", "100,000,000", "90,000,000", "5,000,000", "95,000,000", "100,000,000"],  # None fund name
    ]

    return {
        "pe_tables": [pe_table],
        "re_tables": [re_table],
        "malformed_tables": [malformed_table],
    }
