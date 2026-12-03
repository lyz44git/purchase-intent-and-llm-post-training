"""Round 2 (design/analysis_plan_a_round2.md): does the order of a visitor's events add to counts of them?

One network with a count branch, fitted without a sequence branch (M0), with a GRU branch (M1), with a Transformer
branch (M2), and with a GRU branch whose event encoder was first trained to predict the next event (M3).

Reads the round 1 snapshots and events (build.py) and the round 1 baseline scores (baselines.py). Writes
results/purchase_intent/results_round2.json. Round 1 outputs are not changed."""
import json, time
import duckdb, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from paths import OUT, RAW, TMP

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
DAY = 86_400_000
L = 64
NEG_PER_POS = 100
SEEDS = (0, 1, 2)
snap = pd.read_parquet(TMP / "snapshots.parquet")
E = np.load(TMP / "events.npz")
ts, ety, item = E["ts"], E["e"].astype(np.int64), (E["item"] % 65536) + 1
tr, va, te = (snap[snap.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
T_VAL = int(va["T"].iloc[0])

RF = [f"{a}_{b}" for b in ("7", "28", "all") for a in ("view", "cart", "txn")]
F2 = RF + ["days_since_last", "days_since_txn", "never_bought", "sessions", "items", "active_days", "n_hist"] + \
     [f"hour_share_{b}" for b in range(4)]
LOGGED = RF + ["sessions", "items", "active_days", "n_hist"]


def raw_counts(d):
    x = d[F2].astype(float).fillna(0.0).copy()
    x[LOGGED] = np.log1p(x[LOGGED])
    return x.to_numpy(np.float32)


_mu, _sd = raw_counts(tr).mean(0), raw_counts(tr).std(0) + 1e-6
XC = {k: (raw_counts(d) - _mu) / _sd for k, d in (("train", tr), ("val", va), ("test", te))}


def batch(end, n_hist, T):
    """Right-padded sequences of the last L events up to T (as in round 1)."""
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


class Encoder(nn.Module):
    """Round 1 event encoding and sequence core; returns one state per position."""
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

    def forward(self, et, it, gap, age, n):
        x = torch.relu(self.inp(torch.cat([self.et(et), self.it(it), gap[..., None], age[..., None]], -1)))
        if self.kind == "gru":
            h, _ = self.core(x)
        else:
            pad = torch.arange(L, device=x.device)[None, :] >= n[:, None]
            h = self.core(x + self.pos(torch.arange(L, device=x.device))[None], src_key_padding_mask=pad)
        return h


class Net(nn.Module):
    """Count branch, with or without a sequence branch (kind: none, gru, transformer)."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.cnt = nn.Sequential(nn.Linear(len(F2), 128), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1))
        self.enc = None if kind == "none" else Encoder(kind)
        self.head = nn.Sequential(nn.Linear(128 if kind == "none" else 256, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, xc, seq):
        z = self.cnt(xc)
        if self.enc is not None:
            h = self.enc(*seq)
            z = torch.cat([z, h[torch.arange(h.shape[0], device=h.device), seq[4] - 1]], -1)
        return self.head(z).squeeze(-1)


@torch.no_grad()
def predict(m, d, xc, bs=8192):
    m.eval(); out = []
    end, nh, T = d.end.to_numpy(), d.n_hist.to_numpy(), d["T"].to_numpy()
    for i in range(0, len(d), bs):
        seq = None if m.enc is None else [x.to(DEV) for x in batch(end[i:i + bs], nh[i:i + bs], T[i:i + bs])]
        out.append(m(torch.as_tensor(xc[i:i + bs], device=DEV), seq).float().cpu().numpy())
    return np.concatenate(out)


POS = np.flatnonzero(tr.y.to_numpy() == 1)
NEG_BY_T = [(g.index[g.y == 0].to_numpy(), int((g.y == 1).sum())) for _, g in tr.groupby("T")]
N_NEG_EPOCH = sum(min(len(ng), NEG_PER_POS * k) for ng, k in NEG_BY_T)
RATE = N_NEG_EPOCH / int((tr.y == 0).sum())


def epoch_rows(seed, ep):
    """All positive rows and 100 negatives per positive within each training cutoff, drawn anew each epoch.
    The draw depends on (seed, epoch) only, so every model sees the same rows."""
    rng = np.random.default_rng([seed, ep])
    neg = np.concatenate([rng.choice(ng, min(len(ng), NEG_PER_POS * k), replace=False) for ng, k in NEG_BY_T])
    ids = np.concatenate([POS, neg]); yy = np.r_[np.ones(len(POS)), np.zeros(len(neg))]
    o = rng.permutation(len(ids))
    return ids[o], yy[o]


# ---------------------------------------------------------------- pretraining of the GRU encoder (M3)
def pretrain_pointers():
    """End pointer, number of events and last timestamp of every visitor's events dated before the validation
    cutoff, for visitors with at least two such events."""
    v = duckdb.sql(f"select visitorid v, timestamp ts from read_csv('{RAW}') order by v, ts").df()
    assert np.array_equal(v.ts.to_numpy(), ts), "raw events do not line up with events.npz"
    vv = v.v.to_numpy()
    starts = np.flatnonzero(np.r_[True, vv[1:] != vv[:-1]])
    cnt = np.add.reduceat((ts < T_VAL).astype(np.int64), starts)
    keep = cnt >= 2
    end = (starts + cnt)[keep]
    return end, cnt[keep], ts[end - 1]


class Pre(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder("gru"); self.typ = nn.Linear(128, 3); self.itm = nn.Linear(128, 65537)


def pretrain(seed):
    cache = TMP / f"r2_pretrain_s{seed}.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu")
    torch.manual_seed(seed); rng = np.random.default_rng([seed, 999])
    end, nh, T = pretrain_pointers()
    m = Pre().to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    log = []
    for ep in range(3):
        m.train(); order = rng.permutation(len(end)); tot = cnt = 0.0
        for i in range(0, len(order), 512):
            j = order[i:i + 512]
            et, it, gap, age, n = [x.to(DEV) for x in batch(end[j], nh[j], T[j])]
            h = m.enc(et, it, gap, age, n)[:, :-1]
            tgt = (torch.arange(L - 1, device=DEV)[None, :] + 1) < n[:, None]      # position i predicts event i+1
            lt = nn.functional.cross_entropy(m.typ(h[tgt]), et[:, 1:][tgt] - 1)
            li = nn.functional.cross_entropy(m.itm(h[tgt]), it[:, 1:][tgt])
            loss = lt + li
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * int(tgt.sum()); cnt += int(tgt.sum())
        log.append(tot / cnt); print("pretrain", seed, "epoch", ep, "loss", round(log[-1], 4), flush=True)
    sd = {k: v.detach().cpu() for k, v in m.enc.state_dict().items()}
    torch.save({"enc": sd, "loss_by_epoch": log, "sequences": int(len(end))}, cache)
    return torch.load(cache, map_location="cpu")


# ---------------------------------------------------------------- fitting
def fit(name, kind, seed, pre=None):
    cache = TMP / f"r2_{name}_s{seed}.npz"
    if cache.exists():
        z = np.load(cache)
        return {"val": z["val"], "test": z["test"]}, float(z["best"]), int(z["epochs"])
    torch.manual_seed(seed)
    m = Net(kind).to(DEV)
    if pre is not None:
        m.enc.load_state_dict(pre["enc"])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    end, nh, T = tr.end.to_numpy(), tr.n_hist.to_numpy(), tr["T"].to_numpy()
    best, best_sd, bad, ep_run = -1.0, None, 0, 0
    for ep in range(15):
        m.train(); ids, yy = epoch_rows(seed, ep); ep_run = ep + 1
        for i in range(0, len(ids), 1024):
            j = ids[i:i + 1024]
            seq = None if m.enc is None else [x.to(DEV) for x in batch(end[j], nh[j], T[j])]
            out = m(torch.as_tensor(XC["train"][j], device=DEV), seq)
            loss = nn.functional.binary_cross_entropy_with_logits(
                out, torch.as_tensor(yy[i:i + 1024], dtype=torch.float32, device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        ap = average_precision_score(va.y, predict(m, va, XC["val"]))
        print(name, seed, "epoch", ep, "val PR-AUC", round(ap, 4), flush=True)
        if ap > best:
            best, bad, best_sd = ap, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    m.load_state_dict(best_sd)
    off = np.log(RATE)                                        # intercept correction for the negative sampling
    p = {k: 1 / (1 + np.exp(-(predict(m, d, XC[k]) + off))) for k, d in (("val", va), ("test", te))}
    np.savez(cache, val=p["val"], test=p["test"], best=best, epochs=ep_run)
    return p, best, ep_run


MODELS = {"m0_counts": "none", "m1_gru": "gru", "m2_transformer": "transformer", "m3_gru_pretrained": "gru"}
t0 = time.time()
preds, info = {}, {"neg_per_pos": NEG_PER_POS, "rows_per_epoch": int(len(POS) + N_NEG_EPOCH), "seeds": list(SEEDS)}
for name, kind in MODELS.items():
    runs = []
    for s in SEEDS:
        pre = pretrain(s) if name == "m3_gru_pretrained" else None
        if pre is not None:
            info.setdefault("pretrain_sequences", pre["sequences"])
            info.setdefault("pretrain_loss_by_epoch", {})[str(s)] = [float(x) for x in pre["loss_by_epoch"]]
        runs.append(fit(name, kind, s, pre))
    preds[name] = {k: np.mean([r[0][k] for r in runs], 0) for k in ("val", "test")}
    info[name] = {"val_pr_auc_by_seed": [r[1] for r in runs], "epochs_by_seed": [r[2] for r in runs]}
info["seconds"] = time.time() - t0
_b = np.load(TMP / "base_preds.npz")
for k, nm in (("logit", "round1_logit"), ("lgbm", "round1_lgbm")):
    preds[nm] = {"val": _b[f"{k}_val"], "test": _b[f"{k}_test"]}


def platt(pv, yv, pt):
    lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    c = LogisticRegression(C=1e6, max_iter=1000).fit(lg(pv)[:, None], yv)
    return c.predict_proba(lg(pt)[:, None])[:, 1]


y = te.y.to_numpy()
nb = te.never_bought.to_numpy() == 1
six = te.n_hist.to_numpy() >= 6
res = {"plan": "design/analysis_plan_a_round2.md", "n_test": int(len(te)), "test_buyers": int(y.sum()),
       "six_or_more_events": {"rows": int(six.sum()), "buyers": int(y[six].sum())},
       "first_purchase_subgroup": {"rows": int(nb.sum()), "buyers": int(y[nb].sum())},
       "models": {}, "differences": {}, "info": info, "device": DEV}
for k, p in preds.items():
    pc = platt(p["val"], va.y.to_numpy(), p["test"])
    o = np.argsort(-p["test"])
    top = lambda f: float(y[o[:int(len(y) * f)]].sum() / y.sum())
    res["models"][k] = {"pr_auc": float(average_precision_score(y, p["test"])),
                        "roc_auc": float(roc_auc_score(y, p["test"])),
                        "capture_top1pct": top(0.01), "capture_top5pct": top(0.05),
                        "pred_over_actual": float(pc.sum() / y.sum()),
                        "pr_auc_six_or_more_events": float(average_precision_score(y[six], p["test"][six])),
                        "pr_auc_first_purchase": float(average_precision_score(y[nb], p["test"][nb])),
                        "roc_auc_first_purchase": float(roc_auc_score(y[nb], p["test"][nb]))}

# paired bootstrap of visitors for differences in PR-AUC
PAIRS = [("m1_gru", "m0_counts", "all", "primary"), ("m1_gru", "m0_counts", "six_or_more_events", "secondary"),
         ("m2_transformer", "m0_counts", "all", "secondary"), ("m3_gru_pretrained", "m1_gru", "all", "secondary"),
         ("m0_counts", "round1_lgbm", "all", "context"), ("m1_gru", "round1_lgbm", "all", "context"),
         ("m0_counts", "round1_logit", "all", "context"), ("m1_gru", "round1_logit", "all", "context")]
rng = np.random.default_rng(0)
uv, inv = np.unique(te.visitor.to_numpy(), return_inverse=True)
draws = {i: [] for i in range(len(PAIRS))}
for _ in range(1000):
    w = rng.poisson(1.0, len(uv))[inv].astype(float)
    for i, (a, b, grp, _) in enumerate(PAIRS):
        s = six if grp == "six_or_more_events" else slice(None)
        if w[s][y[s] == 1].sum() == 0:
            continue
        draws[i].append(average_precision_score(y[s], preds[a]["test"][s], sample_weight=w[s])
                        - average_precision_score(y[s], preds[b]["test"][s], sample_weight=w[s]))
for i, (a, b, grp, role) in enumerate(PAIRS):
    s = six if grp == "six_or_more_events" else slice(None)
    obs = average_precision_score(y[s], preds[a]["test"][s]) - average_precision_score(y[s], preds[b]["test"][s])
    lo, hi = np.percentile(draws[i], [2.5, 97.5])
    res["differences"][f"{a}_minus_{b}__{grp}"] = {"role": role, "observed": float(obs), "ci95": [float(lo), float(hi)],
                                                   "above_zero": bool(lo > 0)}
res["rule_met"] = res["differences"]["m1_gru_minus_m0_counts__all"]["above_zero"]
json.dump(res, open(OUT / "results_round2.json", "w"), indent=1)
print(json.dumps({"models": res["models"], "differences": res["differences"], "rule_met": res["rule_met"]}, indent=1))
