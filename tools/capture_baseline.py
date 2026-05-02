import json
from pathlib import Path
import pandas as pd

profile_dir = Path("backend/data/public")
inv = pd.read_csv(profile_dir / "investors.csv")
funds = pd.read_csv(profile_dir / "funds.csv")
interactions = pd.read_csv(profile_dir / "interactions.csv")

snapshot = {
    "baseline_captured_at": "2026-04-20",
    "investors": int(len(inv)),
    "funds": int(len(funds)),
    "interactions": int(len(interactions)),
    "investor_names": sorted(inv["name"].tolist()),
    "fund_ids_for_baseline_lps": {
        name: int(interactions[interactions["investor_id"] == inv.loc[inv["name"] == name, "investor_id"].iloc[0]].shape[0])
        for name in inv["name"].tolist()
    },
}
Path("backend/data/public/_baseline_snapshot.json").write_text(json.dumps(snapshot, indent=2))
print(snapshot)
