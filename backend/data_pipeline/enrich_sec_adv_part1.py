"""SEC Form ADV Part 1 fetcher via sec-api.io.

Pulls firm-level fields from Form ADV Part 1A (AUM, HQ country, founded
year — the metadata IAPD's HTML hides behind painful JS) and writes
`backend/data/<profile>/_enrich/sec_adv_part1.csv` in the shape
`merge_enrichments.py::_apply_adv_part1` already consumes.

Auth: set `SEC_API_IO_TOKEN` env var. The free tier gives 100 one-shot
calls total — enough for a smoke test. Full coverage needs a paid tier
($49/mo annual for unlimited).

Usage:
    export SEC_API_IO_TOKEN=...
    # from funds.csv unique gp_firm_name values:
    python -m backend.data_pipeline.enrich_sec_adv_part1 --profile public

    # or an explicit shortlist:
    python -m backend.data_pipeline.enrich_sec_adv_part1 --firms KKR "Blackstone" Carlyle

The client honours a simple per-call timeout. It does not implement
rate-limiting — sec-api.io allows 20 req/s on the Personal tier, well
above what this script emits.

Key fields mapped (per sec-api.io docs as of 2026-04-22):
    Info.FirmCrdNb          -> cik placeholder (we use CRD, not CIK)
    Info.FirmName           -> firm_name (kept for audit)
    Q5F2C                   -> aum_usd_millions (Regulatory AUM, USD)
    MainAddr.Cntry          -> hq_country (ISO-2 or "United States")
    FormInfo.FirstFormDate  -> founded_year (first ADV filing year;
                               proxy, NOT actual founding year)

Caveat on founded_year: ADV Part 1 doesn't disclose the firm's founding
date directly. We approximate with the earliest ADV filing year, which
for a firm registered since SEC ADV inception (ca. 2011) may be off by
decades. Downstream consumers should treat this as a *proxy* and
prefer actual founding dates when available.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx


_SEC_API_BASE = "https://api.sec-api.io"
_ENV_TOKEN = "SEC_API_IO_TOKEN"


@dataclass
class FirmAdvPart1:
    firm_name: str
    cik: str
    aum_usd_millions: float | None
    founded_year: int | None
    hq_country: str | None


class SecApiClient:
    """Thin wrapper around sec-api.io's `/form-adv/firm` endpoint."""

    def __init__(
        self,
        token: str | None = None,
        base_url: str = _SEC_API_BASE,
        client: httpx.Client | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.token = token or os.environ.get(_ENV_TOKEN)
        if not self.token:
            raise RuntimeError(
                f"sec-api.io token missing. Set {_ENV_TOKEN} or pass token="
            )
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s)

    def __enter__(self) -> "SecApiClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._owns_client:
            self._client.close()

    def search_firm(self, query: str, size: int = 1) -> dict[str, Any]:
        """POST /form-adv/firm with a query expression.

        `query` is the sec-api.io Lucene-style filter, e.g.
            'Info.FirmName:"KKR"'
            'Info.FirmCrdNb:361'
        """
        url = f"{self.base_url}/form-adv/firm"
        resp = self._client.post(
            url,
            headers={"Authorization": self.token},
            json={"query": query, "from": "0", "size": str(size)},
        )
        resp.raise_for_status()
        return resp.json()


def _escape_lucene(value: str) -> str:
    """Escape quotes and backslashes for a Lucene phrase query."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _extract_part1_fields(hit: dict[str, Any], firm_name: str) -> FirmAdvPart1:
    info = hit.get("Info") or {}
    q5 = hit.get("Q5") or {}
    main_addr = hit.get("MainAddr") or {}
    form_info = hit.get("FormInfo") or {}

    crd = info.get("FirmCrdNb") or ""

    # Q5F2C is the total US dollar amount of regulatory AUM.
    # Surprisingly it is sometimes spelled "Q5F2C" and sometimes nested
    # inside Q5 — check both shapes.
    aum_raw = hit.get("Q5F2C") or q5.get("F2C")
    aum_usd_millions: float | None = None
    if aum_raw not in (None, ""):
        try:
            aum_usd_millions = round(float(aum_raw) / 1_000_000.0, 2)
        except (TypeError, ValueError):
            aum_usd_millions = None

    hq_country = main_addr.get("Cntry") or None

    founded_year: int | None = None
    first_form_date = form_info.get("FirstFormDate") or form_info.get("FirstFilingDate")
    if isinstance(first_form_date, str) and len(first_form_date) >= 4:
        try:
            founded_year = int(first_form_date[:4])
        except ValueError:
            founded_year = None

    return FirmAdvPart1(
        firm_name=firm_name, cik=str(crd),
        aum_usd_millions=aum_usd_millions,
        founded_year=founded_year,
        hq_country=hq_country,
    )


def fetch_firm_adv(
    client: SecApiClient, firm_name: str,
) -> FirmAdvPart1 | None:
    """Look up a firm by name, return Part 1 fields. None if not found."""
    q = f'Info.FirmName:"{_escape_lucene(firm_name)}"'
    try:
        resp = client.search_firm(q, size=1)
    except httpx.HTTPError:
        return None
    hits = resp.get("hits") or resp.get("filings") or []
    if not hits:
        return None
    return _extract_part1_fields(hits[0], firm_name=firm_name)


def run(
    firm_names: Iterable[str],
    out_dir: Path,
    client: SecApiClient | None = None,
    sleep_s: float = 0.05,
) -> dict[str, Any]:
    """Fetch Part 1 for each firm, write sec_adv_part1.csv + manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[FirmAdvPart1] = []
    misses: list[str] = []

    owns = client is None
    if owns:
        client = SecApiClient()

    try:
        for firm in firm_names:
            r = fetch_firm_adv(client, firm)
            if r is None:
                misses.append(firm)
                continue
            rows.append(r)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        if owns:
            client.__exit__(None, None, None)

    csv_path = out_dir / "sec_adv_part1.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "cik", "firm_name",
            "aum_usd_millions", "founded_year", "hq_country",
        ])
        for r in rows:
            w.writerow([
                r.cik, r.firm_name,
                r.aum_usd_millions if r.aum_usd_millions is not None else "",
                r.founded_year if r.founded_year is not None else "",
                r.hq_country or "",
            ])

    manifest = {
        "source": "sec_adv_part1",
        "source_api": "sec-api.io",
        "row_count": len(rows),
        "miss_count": len(misses),
        "misses": misses[:50],
    }
    (out_dir / "sec_adv_part1_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument(
        "--firms", nargs="*",
        help=(
            "firm names to look up. If omitted, uses funds.csv unique "
            "gp_firm_name values for the given profile."
        ),
    )
    args = ap.parse_args()

    profile_dir = Path(args.data_root) / args.profile
    out_dir = profile_dir / "_enrich"

    if args.firms:
        firms = args.firms
    else:
        import pandas as pd  # lazy — don't require pandas if --firms is given

        funds = pd.read_csv(profile_dir / "funds.csv")
        firms = sorted(set(funds["gp_firm_name"].dropna().astype(str)))

    manifest = run(firms, out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
