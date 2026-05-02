"""Extract strategy / sector / geography / fund-sequence signals from fund names.

Our pension scrapers (NYSCRF, WSIB, CalPERS, Florida SBA) only disclose
fund name + LP commitment + vintage. Target-size, strategy, sector, and
geography are never in the source PDFs. Before this enricher, every fund
got the build-time defaults (Buyout / Diversified / US / seq 1), which
collapses the recommender's candidate space and makes every card look
identical in the UI.

The enricher parses the fund name with pattern-matching rules and
overwrites those default fields when it finds a clear signal. When it
doesn't, the default is kept — we never invent data.

Usage:
    from backend.data_pipeline.enrich_funds import enrich_funds_df
    funds = pd.read_csv("backend/data/public/funds.csv")
    funds = enrich_funds_df(funds)

or via CLI:
    python -m backend.data_pipeline.enrich_funds backend/data/public/funds.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


# ── Strategy dictionary (ordered by priority — first hit wins) ──────────────
_STRATEGY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Mezzanine",       re.compile(r"\bmezzanine\b",                 re.I)),
    ("Distressed",      re.compile(r"\bdistressed\b",                re.I)),
    ("Credit",          re.compile(r"\bcredit\b|\bprivate\s+debt\b", re.I)),
    ("Real Estate",     re.compile(r"\breal\s+estate\b|\bproperty\b",re.I)),
    ("Infrastructure",  re.compile(r"\binfrastructure\b",            re.I)),
    ("Secondary",       re.compile(r"\bsecondar(y|ies)\b",           re.I)),
    ("Co-Investment",   re.compile(r"\bco-?investment\b",            re.I)),
    ("Fund of Funds",   re.compile(r"\bfund of funds\b|\bfof\b",     re.I)),
    ("Venture",         re.compile(r"\bventure(\s+capital)?\b|\bVC\b", re.I)),
    ("Growth",          re.compile(r"\bgrowth\b",                    re.I)),
    ("Special Sits",    re.compile(r"\bspecial\s+situations?\b|\bopportunit",re.I)),
    ("Buyout",          re.compile(r"\bbuyout\b",                    re.I)),
]

# ── Sector dictionary ──────────────────────────────────────────────────────
_SECTOR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Energy",          re.compile(r"\benergy\b|\boil\b|\bgas\b|\bpower\b", re.I)),
    ("Healthcare",      re.compile(r"\bhealthcare\b|\bhealth\b|\bbiotech\b|\bpharma\b|\bmedical\b|\blife\s+scienc", re.I)),
    ("Technology",      re.compile(r"\btech(nology)?\b|\bsoftware\b|\bdigital\b|\binternet\b|\bdata\b", re.I)),
    ("Real Estate",     re.compile(r"\breal\s+estate\b|\bproperty\b",        re.I)),
    ("Communications",  re.compile(r"\bcommunications?\b|\bmedia\b|\btelecom", re.I)),
    ("Consumer",        re.compile(r"\bconsumer\b|\bretail\b|\bfood\b|\bbeverage", re.I)),
    ("Financial",       re.compile(r"\bfinanc(e|ial)\b|\bfintech\b|\bbank", re.I)),
    ("Industrials",     re.compile(r"\bindustrial", re.I)),
    ("Infrastructure",  re.compile(r"\binfrastructure\b", re.I)),
]

# ── Geography dictionary ───────────────────────────────────────────────────
_GEOGRAPHY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Asia",            re.compile(r"\basia(n)?\b|\bchina\b|\bindia\b|\bjapan\b|\bkorea\b|\bsoutheast\b|\bpan-?asia\b|\bapac\b", re.I)),
    ("Europe",          re.compile(r"\beurope(an)?\b|\beuro\b|\buk\b|\bgermany\b|\bfrance\b|\bnordic\b|\bemea\b", re.I)),
    ("Latin America",   re.compile(r"\blatin\s*america\b|\blatam\b|\bmexico\b|\bbrazil\b", re.I)),
    ("Global",          re.compile(r"\bglobal\b|\bworldwide\b|\binternational\b", re.I)),
    ("US",              re.compile(r"\bnorth\s+america\b|\bUSA?\b|\bAmerican\b|\bNorth\s+American\b", re.I)),
]

# ── Fund sequence (Roman or Arabic), looked up after stripping common suffixes ──
_ROMAN = {
    "I":1,"II":2,"III":3,"IV":4,"V":5,"VI":6,"VII":7,"VIII":8,"IX":9,"X":10,"XI":11,
    "XII":12,"XIII":13,"XIV":14,"XV":15,
}
# Catches "... Fund IV", "... Partners V, L.P.", "Fund of Funds VIII", "Fund II-B"
_SEQ_RE = re.compile(
    r"\b(?:Fund|Partners?|Capital|Ventures?|Opportunities?|Equity|Partnership)\s+"
    r"(?P<rom>X{0,3}(?:IX|IV|V?I{0,3}))(?:-[A-Z])?\b|"
    r"\b(?:Fund|Partners?|Ventures?)\s+(?P<arab>\d{1,2})\b",
    re.I,
)

# ── GP firm name extraction ────────────────────────────────────────────────
# Best-effort: take everything before "Fund"/"Partners"/"Capital"/"Ventures"
# or up to the first comma, drop trailing punctuation.
_GP_STOPWORDS = re.compile(
    r"\s+(Fund(?:s)?|Partners?|Capital|Ventures?|Equity|Opportunities?|Growth|Buyout|Mezzanine|"
    r"Secondary|Secondaries|Co[-\s]?investment|Credit|Infrastructure|Energy|Real\s+Estate|"
    r"Distressed|Industrial|Tech|European|Asian?|Global|International|Latin|North).*",
    re.I,
)


def _pick(name: str, table: list[tuple[str, re.Pattern[str]]]) -> str | None:
    for label, pat in table:
        if pat.search(name):
            return label
    return None


def _extract_sequence(name: str) -> int | None:
    """Return the fund sequence number (I, II, ..., 1, 2, ...) or None."""
    # Scan ALL matches and take the last — "TPG Asia V" should yield 5, not
    # whatever's matched earlier if there's a noisy number like a year.
    last: int | None = None
    for m in _SEQ_RE.finditer(name):
        rom = (m.group("rom") or "").upper()
        arab = m.group("arab")
        if rom and rom in _ROMAN:
            last = _ROMAN[rom]
        elif arab:
            try:
                v = int(arab)
                if 1 <= v <= 30:
                    last = v
            except ValueError:
                pass
    return last


def _extract_gp(name: str) -> str | None:
    """Best-effort GP firm name extractor.

    Rules applied in order:
      1. Strip " (CalPERS)" / "(NYSCRF)" etc. — artifacts from some pension filings
      2. Cut everything from the first stopword onward
      3. Strip trailing punctuation / whitespace
      4. Reject 1-char or 1-word results that are just numeric
    """
    s = re.sub(r"\s*\([A-Z]{2,6}\)\s*", " ", name).strip()
    # Cut at first stopword match
    m = _GP_STOPWORDS.search(s)
    candidate = s[:m.start()].strip() if m else s
    candidate = re.sub(r"[,\.\s]+$", "", candidate)
    # Reject two-letter stubs (e.g. "FS") — scraper artifacts ambiguous across
    # multiple firms. Use <= 2 so both 1-char and 2-char stubs are suppressed.
    if not candidate or len(candidate) <= 2:
        return None
    if candidate.isdigit():
        return None
    return candidate[:80]


def enrich_funds_df(
    funds: pd.DataFrame,
    interactions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a copy of `funds` with strategy / sector / geography / fund
    sequence / gp_firm_name overwritten from name-based signals when those
    signals are clearly present. Fields without a match keep their
    existing value.

    If `interactions` is provided, target_size_usd_millions is synthesized
    from disclosed LP commitments. Public pensions typically commit 1-5%
    of a fund's total size, so the sum of our four public LPs' commitments
    × a bounded multiplier is a reasonable lower-bound proxy.
    """
    out = funds.copy()
    names = out["name"].astype(str)

    # Extract each signal once
    extracted_strategy = names.map(lambda n: _pick(n, _STRATEGY_PATTERNS))
    extracted_sector = names.map(lambda n: _pick(n, _SECTOR_PATTERNS))
    extracted_geo = names.map(lambda n: _pick(n, _GEOGRAPHY_PATTERNS))
    extracted_seq = names.map(_extract_sequence)
    extracted_gp = names.map(_extract_gp)

    # Only overwrite when we have a signal — otherwise preserve existing
    out["strategy"] = [e if e else s for e, s in zip(extracted_strategy, out["strategy"])]
    out["sector"] = [e if e else s for e, s in zip(extracted_sector, out["sector"])]
    out["geography"] = [e if e else s for e, s in zip(extracted_geo, out["geography"])]
    def _to_int(v: object, default: int = 1) -> int:
        try:
            if v is None or pd.isna(v):
                return default
            return int(v)
        except (TypeError, ValueError):
            return default
    out["fund_sequence_number"] = [
        _to_int(e) if (e is not None and not pd.isna(e)) else _to_int(s, default=1)
        for e, s in zip(extracted_seq, out["fund_sequence_number"])
    ]
    # GP firm: only replace if extracted is longer than current (current is
    # the first-whitespace-split which is often just one word).
    new_gp = []
    for e, s in zip(extracted_gp, out["gp_firm_name"]):
        cur = str(s) if s is not None else ""
        if e and len(str(e)) > len(cur):
            new_gp.append(str(e))
        else:
            new_gp.append(cur)
    out["gp_firm_name"] = new_gp

    # Target-size proxy from LP commitments.
    #
    # A single big commitment usually means a co-investment vehicle where the
    # fund size is approximately the commitment itself (few LPs, often just
    # one). A scatter of smaller commitments from multiple LPs means a
    # traditional fund where our four public pensions represent a slice of
    # the base — we scale up accordingly.
    #
    # Tiered estimator (conservative; always capped at $30B to avoid fabricating
    # a super-fund):
    #   - max_commit ≥ $500M → likely co-invest: size ≈ max × 1.5
    #   - $100M ≤ max < $500M → traditional:    size ≈ total × 5
    #   - max < $100M          → small fund:     size ≈ total × 8
    #
    # The output is rounded coarsely ($100M < $5B, $500M otherwise) so it
    # doesn't *look* more precise than it actually is.
    if interactions is not None and not interactions.empty \
            and "fund_id" in interactions.columns \
            and "commitment_usd_millions" in interactions.columns:
        total_commit = interactions.groupby("fund_id")["commitment_usd_millions"].sum()
        max_commit = interactions.groupby("fund_id")["commitment_usd_millions"].max()

        def _proxy(fid: int) -> float:
            tc = float(total_commit.get(fid, 0.0) or 0.0)
            mc = float(max_commit.get(fid, 0.0) or 0.0)
            if mc <= 0:
                return 0.0
            if mc >= 500:
                est = mc * 1.5           # co-investment vehicle
            elif mc >= 100:
                est = tc * 5.0           # typical public-pension LP slice
            else:
                est = tc * 8.0           # small/early fund with partial disclosure
            return min(est, 30_000.0)    # cap at realistic mega-fund ceiling

        out["_size_proxy"] = out["fund_id"].map(_proxy).astype(float)

        def _round_coarse(v: float) -> float:
            if v <= 0:
                return 0.0
            # Coarser bucket for big numbers so the UI doesn't imply $50M
            # precision on a rough estimate
            if v >= 5_000:
                return round(v / 500.0) * 500.0
            return round(v / 100.0) * 100.0

        existing = out["target_size_usd_millions"].astype(float).fillna(0.0)
        proxy_vals = out["_size_proxy"].fillna(0.0)
        out["target_size_usd_millions"] = [
            _round_coarse(proxy_v) if (cur <= 0 and proxy_v > 0) else cur
            for cur, proxy_v in zip(existing, proxy_vals)
        ]
        out.drop(columns=["_size_proxy"], inplace=True)
        # Mark rows that came from the proxy so the UI can label them
        existing_mask = existing > 0
        out["target_size_estimated"] = ~existing_mask & (out["target_size_usd_millions"] > 0)

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("funds_csv", type=Path)
    ap.add_argument("--interactions", type=Path, default=None,
                    help="optional interactions.csv for target-size proxy")
    ap.add_argument("--dry-run", action="store_true", help="print stats, don't write")
    args = ap.parse_args()

    funds = pd.read_csv(args.funds_csv)
    interactions = pd.read_csv(args.interactions) if args.interactions else None
    enriched = enrich_funds_df(funds, interactions=interactions)

    def dist(label: str, col: str) -> None:
        before = funds[col].value_counts().head(8).to_dict()
        after = enriched[col].value_counts().head(8).to_dict()
        print(f"\n== {label} ({col}) ==", file=sys.stderr)
        print(f"  before: {before}", file=sys.stderr)
        print(f"  after : {after}", file=sys.stderr)

    for label, col in (
        ("Strategy", "strategy"),
        ("Sector", "sector"),
        ("Geography", "geography"),
    ):
        dist(label, col)
    print(f"\n== Fund sequence ==", file=sys.stderr)
    print(f"  before: {funds['fund_sequence_number'].value_counts().sort_index().to_dict()}", file=sys.stderr)
    print(f"  after : {enriched['fund_sequence_number'].value_counts().sort_index().head(12).to_dict()}", file=sys.stderr)

    if not args.dry_run:
        enriched.to_csv(args.funds_csv, index=False)
        print(f"\nwrote {args.funds_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
