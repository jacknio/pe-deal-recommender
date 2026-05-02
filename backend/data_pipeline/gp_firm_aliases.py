"""Canonicalize `gp_firm_name` strings so that fund-family variants
("Blackstone Tactical Opportunities Fund III" vs "Blackstone Capital Partners VIII")
collapse to a single parent GP. Fixes the first-word heuristic in
`build_dataset.py:319` which splits real firms across dozens of fake
`gp_firm_id`s and breaks the GP-relationship boost signal.

Usage (from repo root):
    python -m backend.data_pipeline.gp_firm_aliases --profile public

Import form:
    from backend.data_pipeline.gp_firm_aliases import canonical_gp_firm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


# Curated seed list of parent PE firms → canonical form.
# Ordering matters: longer prefixes listed first so "Thoma Bravo" beats "Thoma".
_GP_PARENTS: list[tuple[str, str]] = [
    # Multi-word prefixes FIRST so they match before their single-word form
    ("Hellman & Friedman", "Hellman & Friedman"),
    ("Hellman and Friedman", "Hellman & Friedman"),
    # Targeted rescue: "NB Co-Investment Fund III, LLC" -> "NB" stem gets
    # rejected by _extract_gp's 2-char filter. Match the multi-word form
    # explicitly so Neuberger Berman funds canonicalize. Never loosen the
    # base 2-char filter — too ambiguous across firms.
    ("NB Co-Investment", "Neuberger Berman"),
    ("Neuberger Berman", "Neuberger Berman"),
    # Bare "NB" stem — _extract_gp's 2-char filter rejects "NB" because
    # the stopword "Co-Investment" appears right after it, so the crude
    # first-word survives as "NB". Only Neuberger Berman funds use this
    # stem in the current dataset; verified via Top-40 gp_firm_name
    # frequency. If a future scraper introduces another NB* firm, add a
    # more specific alias ABOVE this line.
    ("NB", "Neuberger Berman"),
    # Round 2 additions — same targeted-rescue pattern.
    ("The Veritas",    "Veritas Capital"),  # seeded under "Veritas Capital"
    ("GSO",            "Blackstone"),       # Blackstone Credit subsidiary
    ("BC Partners",    "BC Partners"),
    ("BC",             "BC Partners"),      # 2-char rescue; BC Partners only BC* firm in data
    ("FS Investments", "FS Investments"),
    ("FS Equity",      "FS Investments"),
    ("FS",             "FS Investments"),   # 2-char rescue; FS Investments only FS* firm in data
    ("GI Partners",    "GI Partners"),
    ("GI",             "GI Partners"),      # 2-char rescue; GI Partners only GI* firm in data
    ("Thoma Bravo", "Thoma Bravo"),
    ("Silver Lake", "Silver Lake"),
    ("Francisco Partners", "Francisco Partners"),
    ("New Mountain", "New Mountain"),
    ("Warburg Pincus", "Warburg Pincus"),
    ("Providence Equity", "Providence Equity"),
    ("General Atlantic", "General Atlantic"),
    ("General Catalyst", "General Catalyst"),
    ("Accel-KKR", "Accel-KKR"),
    ("American Industrial", "American Industrial Partners"),
    ("Clayton Dubilier", "Clayton Dubilier & Rice"),
    ("Clayton, Dubilier", "Clayton Dubilier & Rice"),
    ("Veritas Capital", "Veritas Capital"),
    ("Vista Equity", "Vista Equity Partners"),
    ("Bain Capital", "Bain Capital"),
    ("Berkshire Partners", "Berkshire Partners"),
    ("Ares Management", "Ares Management"),
    ("Ares Capital", "Ares Management"),
    ("Apollo Investment", "Apollo"),
    ("Apollo Accord", "Apollo"),
    ("Apollo Natural", "Apollo"),
    ("Apollo Hybrid", "Apollo"),
    ("Apollo Strategic", "Apollo"),
    ("Blackstone Tactical", "Blackstone"),
    ("Blackstone Capital", "Blackstone"),
    ("Blackstone Core", "Blackstone"),
    ("Blackstone Energy", "Blackstone"),
    ("Blackstone Infrastructure", "Blackstone"),
    ("Blackstone Real", "Blackstone"),
    ("Blackstone Credit", "Blackstone"),
    ("Blackstone Growth", "Blackstone"),
    ("Blackstone Life", "Blackstone"),
    ("Blackstone GSO", "Blackstone"),
    # Single-word firms — match anything that *starts with* the token,
    # intended for "TPG", "TPG Growth", "TPG Partners", etc.
    ("TPG", "TPG"),
    ("EQT", "EQT"),
    ("KKR", "KKR"),
    ("CVC", "CVC"),
    ("Carlyle", "Carlyle"),
    ("Apollo", "Apollo"),
    ("Blackstone", "Blackstone"),
    ("Advent", "Advent International"),
    ("Insight", "Insight Partners"),
    ("Lexington", "Lexington Partners"),
    ("Bridgepoint", "Bridgepoint"),
    ("Cerberus", "Cerberus"),
    ("Oaktree", "Oaktree"),
    ("Permira", "Permira"),
    ("Charlesbank", "Charlesbank"),
    ("Nordic", "Nordic Capital"),
    ("Platinum", "Platinum Equity"),
    ("Cinven", "Cinven"),
    ("GTCR", "GTCR"),
    ("Leonard Green", "Leonard Green & Partners"),
    ("Leonard Green & Partners", "Leonard Green & Partners"),
    ("Green Equity", "Leonard Green & Partners"),
    ("Bain", "Bain Capital"),
    ("Summit Partners", "Summit Partners"),
    ("Summit", "Summit Partners"),
    ("Welsh Carson", "Welsh Carson Anderson & Stowe"),
    ("Welsh, Carson", "Welsh Carson Anderson & Stowe"),
    ("Hellman", "Hellman & Friedman"),
    ("Thoma", "Thoma Bravo"),
    ("Silver", "Silver Lake"),
]


def canonical_gp_firm(name: object) -> str:
    """Return the canonical parent firm for a raw gp_firm_name string.

    Unknown names fall through unchanged (stripped). Matching is case-insensitive
    and uses "starts-with" semantics on the raw string."""
    if not isinstance(name, str):
        return ""
    s = name.strip()
    if not s:
        return ""
    s_lower = s.lower()
    for prefix, canon in _GP_PARENTS:
        p = prefix.lower()
        # prefix match — name starts with this parent, followed by space,
        # punctuation, or EOL. Avoids "Black" matching a firm starting with "Blackhawk".
        if s_lower == p or s_lower.startswith(p + " ") or s_lower.startswith(p + ","):
            return canon
    return s


def rewrite_funds(funds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rewrite funds['gp_firm_name'] to its canonical form and regenerate
    gp_firm_id (dense int 0..N) consistent with the new unique names.
    Returns (new_funds_df, stats_dict).
    """
    out = funds.copy()
    out["gp_firm_name"] = out["gp_firm_name"].map(canonical_gp_firm)
    # Dense re-encode gp_firm_id so it matches the new unique-name cardinality.
    names_sorted = sorted(out["gp_firm_name"].unique())
    id_map = {name: i for i, name in enumerate(names_sorted)}
    out["gp_firm_id"] = out["gp_firm_name"].map(id_map).astype(int)
    stats = {
        "unique_firms_before": int(funds["gp_firm_name"].nunique()),
        "unique_firms_after": int(out["gp_firm_name"].nunique()),
    }
    return out, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    args = ap.parse_args()

    funds_path = Path(args.data_root) / args.profile / "funds.csv"
    if not funds_path.exists():
        print(f"missing {funds_path}", file=sys.stderr)
        return 1

    funds = pd.read_csv(funds_path)
    new_funds, stats = rewrite_funds(funds)
    new_funds.to_csv(funds_path, index=False)
    print(f"[gp_firm_aliases] unique firms: {stats['unique_firms_before']} -> {stats['unique_firms_after']}")
    print(f"[gp_firm_aliases] wrote {funds_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
