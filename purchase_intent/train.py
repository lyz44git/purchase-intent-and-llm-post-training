"""Sequence models (GRU, Transformer) for 14-day purchase prediction, and the test metrics of all four models.

Reads the baselines' scores from baselines.py. Writes tmp/purchase_intent/preds.parquet and
results/purchase_intent/results.json."""
from pathlib import Path
import json, sys, time
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from paths import OUT, TMP

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
DAY = 86_400_000
L = 64
snap = pd.read_parquet(TMP / "snapshots.parquet")
E = np.load(TMP / "events.npz")
ts, ety, item = E["ts"], E["e"].astype(np.int64), (E["item"] % 65536) + 1
tr, va, te = (snap[snap.split == s].reset_index(drop=True) for s in ("train", "val", "test"))

RF = [f"{a}_{b}" for b in ("7", "28", "all") for a in ("view", "cart", "txn")]
F1 = RF + ["days_since_last", "days_since_txn", "never_bought"]
F2 = F1 + ["sessions", "items", "active_days", "n_hist"] + [f"hour_share_{b}" for b in range(4)]


def X1(d):
    x = d[F1].to_numpy(float).copy()
    x[:, :len(RF)] = np.log1p(x[:, :len(RF)])
    return x


_b = np.load(TMP / "base_preds.npz")
preds = {m: {k: _b[f"{m}_{k}"] for k in ("val", "test")} for m in ("logit", "lgbm")}

# 3/4. sequence models
def batch(end, n_hist, T):
    """Build right-padded sequences of the last L events before T."""
    n = np.minimum(n_hist, L)
    idx = (end - n)[:, None] + np.arange(L)[None, :]
    mask = np.arange(L)[None, :] < n[:, None]
    idx = np.where(mask, idx, 0)
    t = ts[idx]
    nxt = np.where(np.arange(L)[None, :] + 1 < n[:, None], ts[np.minimum(idx + 1, len(ts) - 1)], T[:, None])
    gap = np.log1p(np.maximum(nxt - t, 0) / 60_000.0)
    age = np.log1p(np.maximum(T[:, None] - t, 0) / 3_600_000.0)
    f = lambda a, dt: torch.as_tensor(np.where(mask, a, 0), dtype=dt)
    return (f(ety[idx] + 1, torch.long), f(item[idx], torch.long), f(gap, torch.float32), f(age, torch.float32),
            torch.as_tensor(n, dtype=torch.long))


class Seq(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.et = nn.Embedding(4, 8, padding_idx=0); self.it = nn.Embedding(65537, 48, padding_idx=0)
        self.inp = nn.Linear(8 + 48 + 2, 128)
        if kind == "gru":
            self.core = nn.GRU(128, 128, batch_first=True)
        else:
            self.pos = nn.Embedding(L, 128)
            layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0.1, batch_first=True)
            self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(128, 1)

    def forward(self, et, it, gap, age, n):
        x = torch.relu(self.inp(torch.cat([self.et(et), self.it(it), gap[..., None], age[..., None]], -1)))
        ar = torch.arange(x.shape[0], device=x.device)
        if self.kind == "gru":
            h, _ = self.core(x)
        else:
            pad = torch.arange(L, device=x.device)[None, :] >= n[:, None]
            h = self.core(x + self.pos(torch.arange(L, device=x.device))[None], src_key_padding_mask=pad)
        return self.out(h[ar, n - 1]).squeeze(-1)


@torch.no_grad()
def predict(m, d, bs=8192):
    m.eval(); out = []
    end, nh, T = d.end.to_numpy(), d.n_hist.to_numpy(), d["T"].to_numpy()
    for i in range(0, len(d), bs):
        b = [x.to(DEV) for x in batch(end[i:i + bs], nh[i:i + bs], T[i:i + bs])]
        out.append(m(*b).float().cpu().numpy())
    return np.concatenate(out)


def fit(kind, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    pos = np.flatnonzero(tr.y.to_numpy() == 1)
    neg_parts = []
    for T, g in tr.groupby("T"):
        ng = g.index[g.y == 0].to_numpy(); k = min(len(ng), 10 * int((g.y == 1).sum()))
        neg_parts.append(rng.choice(ng, k, replace=False))
    neg = np.concatenate(neg_parts)
    rate = len(neg) / int((tr.y == 0).sum())                 # negative sampling fraction
    ids = np.concatenate([pos, neg]); yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    end, nh, T = tr.end.to_numpy(), tr.n_hist.to_numpy(), tr["T"].to_numpy()
    m = Seq(kind).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_sd, bad = -1, None, 0
    for ep in range(15):
        m.train(); order = rng.permutation(len(ids))
        for i in range(0, len(order), 256):
            j = order[i:i + 256]
            b = [x.to(DEV) for x in batch(end[ids[j]], nh[ids[j]], T[ids[j]])]
            loss = nn.functional.binary_cross_entropy_with_logits(m(*b), torch.as_tensor(yy[j], dtype=torch.float32, device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        ap = average_precision_score(va.y, predict(m, va))
        print(kind, seed, "epoch", ep, "val PR-AUC", round(ap, 4), flush=True)
        if ap > best:
            best, bad, best_sd = ap, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    m.load_state_dict(best_sd)
    off = np.log(rate)                                        # prior-odds intercept correction
    return {k: 1 / (1 + np.exp(-(predict(m, d) + off))) for k, d in (("val", va), ("test", te))}, best


t0 = time.time()
info = {}
for kind in ("gru", "transformer"):
    cache = TMP / f"seq_{kind}.npz"
    if cache.exists():
        z = np.load(cache); preds[kind] = {"val": z["val"], "test": z["test"]}; info[kind + "_val_prauc_by_seed"] = z["best"].tolist()
        continue
    runs = [fit(kind, s) for s in (0, 1, 2)]
    preds[kind] = {k: np.mean([r[0][k] for r in runs], 0) for k in ("val", "test")}
    info[kind + "_val_prauc_by_seed"] = [float(r[1]) for r in runs]
    np.savez(cache, val=preds[kind]["val"], test=preds[kind]["test"], best=np.array(info[kind + "_val_prauc_by_seed"]))
info["seq_seconds"] = time.time() - t0

# Platt calibration on validation, metrics on test
def platt(pv, yv, pt):
    lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    c = LogisticRegression(C=1e6, max_iter=1000).fit(lg(pv)[:, None], yv)
    return c.predict_proba(lg(pt)[:, None])[:, 1]


def ece(p, y, bins=10):
    q = np.argsort(p); parts = np.array_split(q, bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in parts))


y = te.y.to_numpy()
res = {"n_test": int(len(te)), "test_buyers": int(y.sum()), "test_visitors": int(te.visitor.nunique()),
       "n_train": int(len(tr)), "train_buyers": int(tr.y.sum()), "n_val": int(len(va)), "val_buyers": int(va.y.sum()),
       "base_rate_test": float(y.mean()), "models": {}, "info": {**info, "lgbm_best_iter": int(_b["lgbm_best_iter"])}, "device": DEV}
cal = {}
nb = te.never_bought.to_numpy() == 1
for k, p in preds.items():
    pc = platt(p["val"], va.y.to_numpy(), p["test"]); cal[k] = pc
    o = np.argsort(-p["test"])
    top = lambda f: float(y[o[:int(len(y) * f)]].sum() / y.sum())
    res["models"][k] = {"pr_auc": float(average_precision_score(y, p["test"])), "roc_auc": float(roc_auc_score(y, p["test"])),
                        "capture_top1pct": top(0.01), "capture_top5pct": top(0.05),
                        "pred_over_actual": float(pc.sum() / y.sum()), "ece": ece(pc, y),
                        "pr_auc_first_purchase": float(average_precision_score(y[nb], p["test"][nb])),
                        "roc_auc_first_purchase": float(roc_auc_score(y[nb], p["test"][nb]))}
res["first_purchase_subgroup"] = {"rows": int(nb.sum()), "buyers": int(y[nb].sum())}

# visitor bootstrap for PR-AUC differences vs LightGBM
rng = np.random.default_rng(0)
uv, inv = np.unique(te.visitor.to_numpy(), return_inverse=True)
diffs = {k: [] for k in ("gru", "transformer", "logit")}
for _ in range(1000):
    w = rng.poisson(1.0, len(uv))[inv].astype(float)
    base = average_precision_score(y, preds["lgbm"]["test"], sample_weight=w)
    for k in diffs:
        diffs[k].append(average_precision_score(y, preds[k]["test"], sample_weight=w) - base)
for k, d in diffs.items():
    lo, hi = np.percentile(d, [2.5, 97.5])
    res["models"][k]["pr_auc_diff_vs_lgbm"] = {"observed": res["models"][k]["pr_auc"] - res["models"]["lgbm"]["pr_auc"],
                                               "ci95": [float(lo), float(hi)], "beats": bool(lo > 0)}
pd.DataFrame({"visitor": te.visitor, "T": te["T"], "y": y, **{k: v["test"] for k, v in preds.items()},
              **{k + "_cal": v for k, v in cal.items()}}).to_parquet(TMP / "preds.parquet")
json.dump(res, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(res["models"], indent=1))
