"""Feature baselines for 14-day purchase prediction: logistic regression and LightGBM.

Writes tmp/purchase_intent/base_preds.npz, which train.py reads."""
from pathlib import Path
import json, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from paths import TMP

DAY = 86_400_000
L = 64
snap = pd.read_parquet(TMP / "snapshots.parquet")
tr, va, te = (snap[snap.split == s].reset_index(drop=True) for s in ("train", "val", "test"))

RF = [f"{a}_{b}" for b in ("7", "28", "all") for a in ("view", "cart", "txn")]
F1 = RF + ["days_since_last", "days_since_txn", "never_bought"]
F2 = F1 + ["sessions", "items", "active_days", "n_hist"] + [f"hour_share_{b}" for b in range(4)]


def X1(d):
    x = d[F1].to_numpy(float).copy()
    x[:, :len(RF)] = np.log1p(x[:, :len(RF)])
    return x


preds = {}
# 1. recency-frequency logistic
sc = StandardScaler().fit(X1(tr))
lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X1(tr)), tr.y)
preds["logit"] = {k: lr.predict_proba(sc.transform(X1(d)))[:, 1] for k, d in (("val", va), ("test", te))}
# 2. LightGBM
gb = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
gb.fit(tr[F2], tr.y, eval_set=[(va[F2], va.y)], eval_metric="average_precision",
       callbacks=[lgb.early_stopping(100, verbose=False)])
preds["lgbm"] = {k: gb.predict_proba(d[F2])[:, 1] for k, d in (("val", va), ("test", te))}
print("lgbm best iter", gb.best_iteration_, flush=True)


np.savez(TMP / "base_preds.npz", **{f"{m}_{k}": v for m, d in preds.items() for k, v in d.items()}, lgbm_best_iter=gb.best_iteration_)
