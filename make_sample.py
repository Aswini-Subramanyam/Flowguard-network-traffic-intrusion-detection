"""Build data/flowguard_sample.csv from your feature-engineered CSV + metadata CSV.

    python make_sample.py --features path/CICIDS_2017_combined_FE.csv \
                          --metadata path/CICIDS_2017_combined_metadata.csv --n 100000

Random sample (so overall attack share stays realistic) with a small floor per label so
rare attack types still appear. Row order of the two files must match (as in the notebook).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEEP_META = ["Label", "Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port"]

ap = argparse.ArgumentParser()
ap.add_argument("--features", required=True)
ap.add_argument("--metadata", required=True)
ap.add_argument("--n", type=int, default=100_000)
ap.add_argument("--min-per-label", type=int, default=100)
ap.add_argument("--out", default="data/flowguard_sample.csv")
a = ap.parse_args()

feats = json.loads((Path(__file__).parent / "artifacts" / "feature_order.json").read_text())
X = pd.read_csv(a.features)
M = pd.read_csv(a.metadata)
assert len(X) == len(M), "features and metadata must have the same number of rows"
X = X[feats]
meta = M[[c for c in KEEP_META if c in M.columns]]
full = pd.concat([meta, X], axis=1)
if "Flow ID" not in full.columns:
    full.insert(0, "Flow ID", full.index)       # original row number

info = {"total_rows": int(len(full)),
        "label_counts": {str(k): int(v) for k, v in full["Label"].value_counts().items()}}
rng = np.random.default_rng(42)
pick = set(rng.choice(len(full), min(a.n, len(full)), replace=False).tolist())
for _, g in full.groupby("Label"):                      # guarantee rare labels
    have = [i for i in g.index if i in pick]
    need = min(len(g), a.min_per_label) - len(have)
    if need > 0:
        extra = rng.choice([i for i in g.index if i not in pick], need, replace=False)
        pick.update(extra.tolist())
out = full.loc[sorted(pick)]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
(Path(a.out).parent / "dataset_info.json").write_text(json.dumps(info, indent=2))   # full-dataset size for the app cards
print(f"wrote {a.out}: {len(out):,} rows, {out.shape[1]} columns; columns kept from metadata: "
      f"{[c for c in KEEP_META if c in M.columns]}")
