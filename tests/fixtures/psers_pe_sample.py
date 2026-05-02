"""Synthetic fixture for PSERS PE parser unit tests.

Returns a list of page-text strings (one per simulated PDF page) that mimic
the structure of the real PSERS Private Markets PDF.

Usage::

    from tests.fixtures.psers_pe_sample import psers_pe_sample_page_texts
    page_texts = psers_pe_sample_page_texts()
"""
from __future__ import annotations

from typing import List


def psers_pe_sample_page_texts() -> List[str]:
    """Return synthetic page texts matching the PSERS PDF format.

    Page 0: cover page / summary — no fund rows.
    Page 1: PE Active Partnerships — 3 valid fund rows + 1 malformed.
    Page 2: PE Active Partnerships (Continued) — 2 more valid rows.
    Page 3: Total rows + transition to Real Estate (marks PE section end).

    The function returns a ``list[str]``; each element is the full text that
    pdfplumber's ``page.extract_text()`` would return for that page.
    """
    page0 = (
        "PSERS Private Markets\n"
        "As of: September 30, 2025\n"
        "Summary Page\n"
    )

    page1 = (
        "PSERS Private Markets Portfolio Summary by Asset Class\n"
        "As of: September 30, 2025\n"
        "Vintage Total Commitment Contributions Distributions NAV ITD\n"
        "TVPI\n"
        "Year ($M) ($M) ($M) ($M) Net IRR\n"
        "Private Equity Active Partnerships\n"
        # Happy path: 3 valid rows
        "Blackstone Capital Partners VIII, L.P. 2019 300.0 285.2 45.3 312.8 12.5% 1.25x\n"
        "Apollo Investment Fund IX, L.P. 2018 225.0 231.4 141.0 206.6 14.8% 1.50x\n"
        "Clearlake Capital Partners VI, L.P. 2020 150.0 156.6 23.9 214.1 11.3% 1.52x\n"
        # Malformed: wrong-length — only 3 numeric tokens after name+vintage
        "Bad Fund Row Only Three Numbers 2021 100.0 50.0 25.0\n"
        "Reporting Period: As of September 2025\n"
        "2\n"
    )

    page2 = (
        "PSERS Private Markets Portfolio Summary by Asset Class\n"
        "As of: September 30, 2025\n"
        "Vintage Total Commitment Contributions Distributions NAV ITD\n"
        "TVPI\n"
        "Year ($M) ($M) ($M) ($M) Net IRR\n"
        "Private Equity Active Partnerships (Continued)\n"
        # n.m. IRR with no TVPI (very new fund)
        "Hg Mercury 5 A 2025 28.5 - - - n.m.\n"
        # Negative IRR + TVPI < 1
        "Actis Emerging Markets 3, L.P. 2007 200.0 230.9 210.8 1.6 -2.2% 0.92x\n"
        "Reporting Period: As of September 2025\n"
        "3\n"
    )

    page3 = (
        "PSERS Private Markets Portfolio Summary by Asset Class\n"
        "As of: September 30, 2025\n"
        "Private Equity Active Partnerships (Continued)\n"
        "Venor Special Situations Fund II, L.P. 2015 100.0 100.0 103.8 18.4 4.4% 1.22x\n"
        "Total Private Equity Active Partnerships (151) 17,981.9 17,125.4 18,495.8 8,923.0 10.9% 1.60x\n"
        "Liquidated Private Equity Partnerships (175) 17,909.6 18,811.9 29,428.0 0.0 11.7% 1.56x\n"
        "PSERS Total Private Equity 37,504.5 37,385.8 49,611.3 10,064.3 11.6% 1.60x\n"
        # Transition line — parser must stop here
        "Private Real Estate Active Partnerships\n"
        "AG Core Plus Realty Fund IV, L.P. 2014 100.0 92.3 79.3 23.8 2.4% 1.12x\n"
        "Reporting Period: As of September 2025\n"
        "4\n"
    )

    return [page0, page1, page2, page3]
