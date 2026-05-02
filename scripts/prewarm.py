"""Pre-warm the TwoTower-text cache so the first `uvicorn web.app:app`
doesn't silently hang on a 1.3 GB HuggingFace download of bge-large.

Usage (from repo root):
    python scripts/prewarm.py                   # active/public profile
    python scripts/prewarm.py --profile public

Behavior:
  1. If backend/models/<profile>/tt_text/text_emb.pkl exists AND its cache
     key matches the current CSVs, exit immediately — nothing to do.
  2. Otherwise, pre-download BAAI/bge-large-en-v1.5 via snapshot_download
     (streams progress; resumable) and rebuild the cache by running
     backend.train.train_tt._build_text_lookups.

Runs CPU-only — GPU is not required.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

# Allow running as `python scripts/prewarm.py` from the repo root by
# putting the repo root on sys.path ahead of the script's own directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="public")
    ap.add_argument("--data-root", default="backend/data")
    ap.add_argument("--models-root", default="backend/models")
    args = ap.parse_args()

    data_dir = Path(args.data_root) / args.profile
    inv_csv = data_dir / "investors.csv"
    funds_csv = data_dir / "funds.csv"
    cache_path = Path(args.models_root) / args.profile / "tt_text" / "text_emb.pkl"

    if not inv_csv.exists() or not funds_csv.exists():
        print(f"profile {args.profile!r} has no CSVs at {data_dir} — run build_dataset first", flush=True)
        return 1

    investors = pd.read_csv(inv_csv)
    funds = pd.read_csv(funds_csv)
    want_key = {
        "profile": args.profile,
        "n_investors": len(investors),
        "n_funds": len(funds),
        "encoder": "bge-large-en-v1.5",
    }

    if cache_path.exists():
        with open(cache_path, "rb") as fh:
            cached = pickle.load(fh)
        if cached.get("key") == want_key:
            print(f"cache hit at {cache_path} — nothing to do", flush=True)
            return 0
        print(f"cache exists but key mismatch; rebuilding.\n  want: {want_key}\n  have: {cached.get('key')}", flush=True)

    print("downloading BAAI/bge-large-en-v1.5 (~1.3 GB, resumable)...", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download("BAAI/bge-large-en-v1.5")

    print("encoding LP + fund descriptions...", flush=True)
    from backend.train.train_tt import _build_text_lookups
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _build_text_lookups(args.profile, investors, funds, cache_path, force=True)
    print(f"wrote cache to {cache_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
