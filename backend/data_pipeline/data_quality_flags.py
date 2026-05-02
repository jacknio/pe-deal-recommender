"""Post-hoc data-quality flagging for the public profile.

The scrapers in `backend/data_pipeline/` do not uniformly populate
`strategy`, `sector`, `geography` on fund rows, nor do they always
observe a true `commitment_date`. `build_dataset.py` fills the gaps
with constants (Buyout / Diversified / US and Jan-1-vintage_year
respectively). Those defaults then flow into LGBM as if they were
observed labels, which pollutes categorical splits and derived
date features.

Raw scrapes are gitignored so we cannot rebuild from source; this
module detects default-ness post-hoc from the CSVs themselves and
writes companion columns. The public-profile CSVs are mutated in
place by `apply_flags_to_public_profile` -- run once per dataset
refresh.

Detection rules are conservative: we only mark a column as `default`
when the signature is strongly collective (strategy+sector+geography
all match their sentinel values simultaneously, which is the actual
fall-through path in `build_dataset._build_funds`). A single-column
match is left as `observed` because the sentinel value could be
genuine for a given fund.

For interactions, `commit_date_is_synthetic=1` when the commitment
date is Jan-1 of the fund's vintage_year (the synthesiser's default),
or when the date is unparseable / vintage_year is the 0 sentinel.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Sentinel values that `build_dataset._build_funds` assigns when a column
# is unobserved from the scrape. Keep these in sync with that function.
_FUND_DEFAULTS = {
    "strategy": "Buyout",
    "sector": "Diversified",
    "geography": "US",
}


def flag_fund_defaults(funds: pd.DataFrame) -> pd.DataFrame:
    """Add `strategy_source`, `sector_source`, `geography_source` columns.

    A row gets `default` on all three columns iff all three values match
    their sentinels simultaneously (the fall-through signature of
    `_build_funds`). Otherwise each column stays `observed` -- a single
    match could still be a genuine value (plenty of real PE funds are
    US Buyouts labelled Diversified).
    """
    out = funds.copy()
    strat = out["strategy"].astype(str) == _FUND_DEFAULTS["strategy"]
    sect = out["sector"].astype(str) == _FUND_DEFAULTS["sector"]
    geo = out["geography"].astype(str) == _FUND_DEFAULTS["geography"]
    full_default = strat & sect & geo
    out["strategy_source"] = np.where(full_default, "default", "observed")
    out["sector_source"] = np.where(full_default, "default", "observed")
    out["geography_source"] = np.where(full_default, "default", "observed")
    return out


def flag_synthetic_commit_dates(
    interactions: pd.DataFrame, funds: pd.DataFrame,
) -> pd.DataFrame:
    """Add `commit_date_is_synthetic` (0/1) to interactions.

    Marked synthetic=1 when:
    - commitment_date is NaN or unparseable
    - fund vintage_year is 0 (sentinel -- date must have been invented)
    - commitment_date exactly equals Jan-1 of the fund's vintage_year
      (the synthesiser's fallback)

    Mismatch between commit year and vintage year is treated as observed
    (synthetic=0); those rows genuinely have a date the scraper recovered.
    """
    out = interactions.copy()
    vintage = funds.set_index("fund_id")["vintage_year"].to_dict()

    commit_dt = pd.to_datetime(out["commitment_date"], errors="coerce")

    vy = out["fund_id"].map(vintage)
    # NaN vintage_year guard -- treat as synthetic (unable to verify)
    vy_missing = vy.isna()
    vy_filled = vy.fillna(0).astype(int)

    date_missing = commit_dt.isna()
    zero_sentinel = vy_filled == 0

    # Does the parsed date equal Jan-1 of vintage_year?
    is_jan1_of_vintage = (
        (commit_dt.dt.month == 1)
        & (commit_dt.dt.day == 1)
        & (commit_dt.dt.year == vy_filled)
    ).fillna(False)

    synthetic = date_missing | zero_sentinel | vy_missing | is_jan1_of_vintage
    out["commit_date_is_synthetic"] = synthetic.astype(int)
    return out


def apply_flags_to_public_profile(data_dir: Path) -> dict[str, int]:
    """Mutate funds.csv and interactions.csv in place with the new flag columns.

    Idempotent -- safe to re-run; columns are overwritten if present.
    Returns counts for logging.
    """
    funds_path = data_dir / "funds.csv"
    inter_path = data_dir / "interactions.csv"
    funds = pd.read_csv(funds_path)
    interactions = pd.read_csv(inter_path)

    funds = flag_fund_defaults(funds)
    interactions = flag_synthetic_commit_dates(interactions, funds)

    funds.to_csv(funds_path, index=False)
    interactions.to_csv(inter_path, index=False)

    return {
        "n_funds": len(funds),
        "n_funds_default_triple": int((funds["strategy_source"] == "default").sum()),
        "n_interactions": len(interactions),
        "n_interactions_synthetic_date": int(interactions["commit_date_is_synthetic"].sum()),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", type=Path, default=Path("backend/data"))
    args = ap.parse_args()
    stats = apply_flags_to_public_profile(args.data_root / args.profile)
    print(f"[data_quality_flags] {stats}")
