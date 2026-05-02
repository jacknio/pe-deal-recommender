"""California State Teachers' Retirement System (CalSTRS) AB 2833 scraper.

Parses the AB 2833 "Report Pursuant to Assembly Bill 2833" PDF CalSTRS
publishes annually for its Investment Committee. The report lists every PE
partnership with vintage year, commitment, contributions, distributions,
NAV + distributions, fees, carried interest, multiple, net IRR, and (for
Part A post-2017 venture partnerships) a separate gross IRR column.

PDF layout (FY2024, released September 2025):
- Pages 1-4: Part A — commitments made on or after January 1, 2017
  (~198 funds). Row ends with either 11 or 12 numeric tokens depending
  on whether the partnership discloses gross IRR.
- Pages 5-8: Part B — commitments made prior to January 1, 2017
  (~199 funds). Rows always have 11 numeric tokens.

Each fund line shares the same prefix pattern::

    <id>  <fund_name>  <YYYY>  <commit>  <contrib>  <distrib>  <cash_out+rv>
          <mgmt_fees>  <other_fees>  <carried_int>  <other_fees_to_gp>
          <multiple>  <net_irr%>  [<gross_irr%>]  <realized_gains>

We anchor on the 4-digit vintage year and parse everything afterwards, so
a fund name that contains years (e.g. "Hony Capital Fund 2008, L.P.")
still parses as long as the *trailing* year has a plausible number of
numerics after it.

Emitted columns match the LACERA scraper contract so the downstream
``build_dataset._build_interactions`` can fold these rows in without a
special case: ``fund_name, vintage_year, capital_committed, cash_in,
cash_out, cash_out_plus_remaining_value, net_irr, investment_multiple,
lp_name``.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from backend.data_pipeline.base import Scraper, ScrapeContract
from backend.data_pipeline.http import get

_CONFIG_PATH = Path("configs/pension_urls.yaml")

_COLUMNS = [
    "fund_name", "vintage_year", "capital_committed",
    "cash_in", "cash_out", "cash_out_plus_remaining_value",
    "net_irr", "investment_multiple", "lp_name",
]

_LP_NAME = "CalSTRS"

# A numeric token in the AB 2833 table: optional sign, optional thousands
# separators, optional decimals, optional trailing percent sign. Standalone
# "-" is used for zero in a few spots, accept that too.
_NUM_RE = re.compile(r"^(?:-|-?[\d,]+(?:\.\d+)?%?)$")


def _parse_currency(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = re.sub(r"[\$,\s]", "", str(raw))
    if not s or s in {"-", "--"} or s.upper() in {"N/A", "N/M", ""}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_irr(raw: str) -> float:
    """Turn '16.8%' into 0.168, 'n.m.' / 'N/M' into NaN."""
    if raw is None:
        return float("nan")
    s = str(raw).strip()
    if s.lower() in {"n.m.", "nm", "n/m", "n/a", "-", ""}:
        return float("nan")
    s = s.rstrip("%").replace(",", "")
    try:
        return float(s) / 100.0
    except ValueError:
        return float("nan")


def _parse_multiple(raw: str) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip().lower().rstrip("x").replace(",", "")
    if s in {"n/a", "n/m", "-", ""}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _looks_numeric(tok: str) -> bool:
    return bool(_NUM_RE.match(tok))


def _parse_data_line(line: str) -> dict[str, Any] | None:
    """Parse one CalSTRS AB 2833 data line.

    Line shape::

        <id> <fund_name...> <vintage_year> <commit> <contrib> <distrib>
        <cash_out+rv> <mgmt_fees> <other_fees> <carried> <other_fees_to_gp>
        <multiple> <net_irr%> [<gross_irr%>] <realized_gains>

    Returns None if the line does not look like a data row (header line,
    footer, section title).
    """
    toks = line.strip().split()
    if len(toks) < 13:
        return None
    # First token must be a 1-3 digit row id.
    if not re.fullmatch(r"\d{1,3}", toks[0]):
        return None

    # Locate the *latest* 4-digit year (in case the fund name contains a
    # year) that is followed by 11+ numeric tokens.
    vintage_idx: int | None = None
    for idx in range(len(toks) - 11, 0, -1):
        t = toks[idx]
        if re.fullmatch(r"(19|20)\d{2}", t):
            rest = toks[idx + 1:]
            if len(rest) >= 11 and all(_looks_numeric(x) for x in rest):
                vintage_idx = idx
                break
    if vintage_idx is None:
        return None

    fund_name = " ".join(toks[1:vintage_idx]).strip()
    if not fund_name:
        return None
    if re.match(r"^(total|subtotal|part [ab]|page|private equity)", fund_name, re.I):
        return None

    try:
        vintage = int(toks[vintage_idx])
    except ValueError:
        return None

    numerics = toks[vintage_idx + 1:]
    if len(numerics) == 12:
        # Part A + gross IRR: [multiple, net_irr, gross_irr, realized_gl] at tail
        # Indices: 0 commit, 1 contrib, 2 distrib, 3 cash_out+rv, 4 mgmt,
        # 5 other_fees, 6 carried, 7 other_to_gp, 8 multiple, 9 net_irr,
        # 10 gross_irr, 11 realized_gl
        commit, contrib, distrib, nav = numerics[0:4]
        multiple = numerics[8]
        net_irr = numerics[9]
    elif len(numerics) == 11:
        # Part A without gross IRR OR Part B: indices 8 multiple, 9 net_irr,
        # 10 realized_gl.
        commit, contrib, distrib, nav = numerics[0:4]
        multiple = numerics[8]
        net_irr = numerics[9]
    else:
        return None

    capital_committed = _parse_currency(commit)
    cash_in = _parse_currency(contrib)
    cash_out = _parse_currency(distrib)
    cash_out_plus_rv = _parse_currency(nav)
    net_irr_f = _parse_irr(net_irr)
    multiple_f = _parse_multiple(multiple)

    # Final sanity: committed should be positive.
    if pd.isna(capital_committed) or capital_committed <= 0:
        return None

    return {
        "fund_name": fund_name[:200],
        "vintage_year": vintage,
        "capital_committed": capital_committed,
        "cash_in": cash_in,
        "cash_out": cash_out,
        "cash_out_plus_remaining_value": cash_out_plus_rv,
        "net_irr": net_irr_f,
        "investment_multiple": multiple_f,
        "lp_name": _LP_NAME,
    }


def parse_calstrs_text(text: str) -> list[dict[str, Any]]:
    """Walk line-by-line; keep the ones that parse as data rows."""
    rows: list[dict[str, Any]] = []
    for raw in text.splitlines():
        parsed = _parse_data_line(raw)
        if parsed is not None:
            rows.append(parsed)
    return rows


def parse_calstrs_pdf(pdf_bytes: bytes) -> list[dict[str, Any]]:
    try:
        import pdfplumber
    except ImportError:
        print("[calstrs] pdfplumber not installed", file=sys.stderr)
        return []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            full_text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception as e:
        print(f"[calstrs] pdfplumber open failed: {e}", file=sys.stderr)
        return []
    return parse_calstrs_text(full_text)


class CalSTRSScraper(Scraper):
    name = "calstrs"
    lp_name = _LP_NAME

    _RAW_SUBDIR = Path("backend/data/_raw/calstrs")

    def scrape(self) -> pd.DataFrame:
        # Prefer local cached PDF (CalSTRS occasionally drops the URL).
        if self._RAW_SUBDIR.is_dir():
            for pdf in sorted(self._RAW_SUBDIR.glob("*.pdf")):
                try:
                    rows = parse_calstrs_pdf(pdf.read_bytes())
                    if rows:
                        print(
                            f"[calstrs] parsed {len(rows)} rows from local {pdf.name}",
                            file=sys.stderr,
                        )
                        return pd.DataFrame(rows, columns=_COLUMNS)
                except Exception as e:
                    print(f"[calstrs] local parse failed for {pdf.name}: {e}", file=sys.stderr)

        # Fallback: HTTP fetch.
        try:
            cfg = yaml.safe_load(_CONFIG_PATH.read_text()).get("pensions", {}).get("calstrs", {})
        except Exception:
            cfg = {}
        url = cfg.get("url")
        if url:
            try:
                r = get(url)
                rows = parse_calstrs_pdf(r.content)
                if rows:
                    return pd.DataFrame(rows, columns=_COLUMNS)
            except Exception as e:
                print(f"[calstrs] HTTP fetch failed: {e}", file=sys.stderr)
        return pd.DataFrame(columns=_COLUMNS)

    def contract(self) -> ScrapeContract:
        # AB 2833 publishes ~400 funds (Part A ~200, Part B ~200). Give
        # generous bounds so a single-year report with missing Part B
        # doesn't fail the build.
        return ScrapeContract(
            source_name="CalSTRS_AB2833",
            expected_min_rows=0,
            expected_max_rows=1200,
        )
