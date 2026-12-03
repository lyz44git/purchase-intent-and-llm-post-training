"""Share of buyers among the top-scored test rows, at a grid of shares, for each model: over all test rows and over
the rows of visitors who had never bought.

Descriptive only; added after the registered analysis (design/deviations.md). Reads the scores written by train.py and
reruns no model. Writes results/purchase_intent/capture_curves.json.
"""
import json
import numpy as np, pandas as pd

from paths import OUT, TMP

SHARES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
MODELS = ["logit", "lgbm", "gru", "transformer"]
p = pd.read_parquet(TMP / "preds.parquet")
snap = pd.read_parquet(TMP / "snapshots.parquet", columns=["visitor", "T", "split", "never_bought"])
te = snap[snap.split == "test"].reset_index(drop=True)
assert np.array_equal(te.visitor.to_numpy(), p.visitor.to_numpy()) and np.array_equal(te["T"].to_numpy(), p["T"].to_numpy())


def curve(y, s):
    o = np.argsort(-s)
    return [float(y[o[:int(len(y) * f)]].sum() / y.sum()) for f in SHARES]


res = {"shares": SHARES}
for name, keep in (("all", np.ones(len(p), bool)), ("never_bought", te.never_bought.to_numpy() == 1)):
    y = p.y.to_numpy()[keep]
    res[name] = {"rows": int(keep.sum()), "buyers": int(y.sum()), **{m: curve(y, p[m].to_numpy()[keep]) for m in MODELS}}
json.dump(res, open(OUT / "capture_curves.json", "w"), indent=1)
print(json.dumps(res, indent=1))
