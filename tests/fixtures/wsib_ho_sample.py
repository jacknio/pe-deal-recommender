"""Synthetic fixture for WSIB Holdings Annual parser unit tests.

Returns raw table data in pdfplumber's ``extract_tables()`` format:
a list of tables, each table being a list of rows, each row being a
list of cell strings.

Two flavours are provided:

- ``wsib_ho_pe_tables()``  — a PE-style table (Fund Name / Vintage / etc.)
  that the parser *should* extract.  This represents a hypothetical future
  format where WSIB adds a PE summary section inside a Holdings PDF, or any
  document that shares the wsib_ho naming convention but contains tabular
  PE data.

- ``wsib_ho_securities_tables()``  — a securities-level holdings table
  ("Description % Invested") that the parser must *ignore*.  This matches the
  real wsib_hoYY.pdf format.

Usage::

    from tests.fixtures.wsib_ho_sample import wsib_ho_pe_tables, wsib_ho_securities_tables
"""
from __future__ import annotations

from typing import List


# Type alias for clarity: one table = list[list[str]]
Table = List[List[str]]


def wsib_ho_pe_tables() -> List[Table]:
    """PE-style table fixture (Fund Name, Vintage, Commitment, IRR, Multiple).

    Includes:
    - 3 happy-path rows (complete data)
    - 1 row with N/M IRR (must parse IRR as NaN, keep row if other numeric ok)
    - 1 row with alternate header spelling ("Partnership" not "Fund Name")
    - 1 malformed row (too few cells — must be dropped)
    - 1 header-only rows that should be skipped (total/subtotal pattern)
    """
    happy_path_table: Table = [
        # Header row
        ["Fund Name", "Vintage Year", "Commitment ($M)", "Net IRR (%)", "Investment Multiple"],
        # Row 1: clean data
        ["Acme Buyout Fund IV, L.P.", "2019", "250.0", "14.5%", "1.87x"],
        # Row 2: negative IRR
        ["Frontier Growth Partners II", "2016", "100.0", "-2.3%", "0.88x"],
        # Row 3: N/M IRR (too early to report), multiple present
        ["Sunrise Venture Capital VI", "2023", "50.0", "N/M", "1.05x"],
        # Row 4: malformed — only 2 cells (should be dropped)
        ["Bad Row Only Name"],
        # Row 5: total line (should be skipped)
        ["Total Private Equity", "", "1200.0", "11.2%", "1.72x"],
    ]

    return [happy_path_table]


def wsib_ho_pe_tables_alternate_header() -> List[Table]:
    """Variant with 'Partnership' header instead of 'Fund Name', and DPI column."""
    variant_table: Table = [
        # Alternate header spelling — still maps to fund_name / realized_multiple
        ["Partnership Name", "Vintage", "Committed ($M)", "Net IRR", "DPI"],
        ["Cedar Ridge Private Equity I", "2018", "175.0", "9.8%", "1.35x"],
        ["Blue Oaks Special Situations", "2020", "80.0", "22.1%", "0.91x"],
        # Row with missing multiple cell — extended with empty string by parser
        ["Oak Street Infrastructure", "2017", "200.0", "7.4%", ""],
    ]
    return [variant_table]


def wsib_ho_securities_tables() -> List[Table]:
    """Securities-level holdings table (real wsib_hoYY.pdf format).

    The parser must *ignore* this table because the header contains
    '% Invested' which marks it as a securities holdings table, not a
    PE partnership table.
    """
    securities_table: Table = [
        ["Description", "% Invested"],
        ["APPLE INC", "0.023456%"],
        ["MICROSOFT CORP", "0.018234%"],
        ["AMAZON COM INC", "0.011230%"],
        ["NVIDIA CORP", "0.009870%"],
    ]
    return [securities_table]


def wsib_ho_empty_tables() -> List[Table]:
    """Empty table list — should produce empty DataFrame."""
    return []
