"""Pool out-of-fold outputs and compute the registered metrics. Writes results/llm_post_training/results.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score
from common import CATS, CODES, MISSING, OUT, TMP, load, reward, to_vec

METHODS = {"sft": None, "dpo": "dpo_out.json", "grpo": "grpo_out.json", "grporm": "grporm_out.json"}
lab, txt = load()
folds_done = sorted(int(p.name[4:]) for p in TMP.glob("fold*") if (p / "grporm_out.json").exists())
if len(sys.argv) > 1:
    folds_done = [int(x) for x in sys.argv[1].split(",")]
print("folds", folds_done)

greedy = {m: {} for m in METHODS}
pairs, rm_s, ll_s, info = [], {}, {}, {"folds": folds_done, "per_fold": {}}
for k in folds_done:
    fd = TMP / f"fold{k}"
    cand = json.load(open(fd / "cand.json"))
    greedy["sft"].update({d: v["greedy"] for d, v in cand["test"].items()})
    for m, f in METHODS.items():
        if f:
            greedy[m].update(json.load(open(fd / f))["greedy"])
    for p in cand["pairs_test"]:
        sc = cand["test"][p["doc"]]["cands"]
        pairs.append({**p, "sa": sc[p["chosen"]], "sb": sc[p["rejected"]]})
    rm = json.load(open(fd / "rm_eval.json"))
    for r in rm["scores"]:
        rm_s[(r["doc"], r["cand"])] = r
    for r in json.load(open(fd / "test_ll.json")):
        ll_s[(r["doc"], r["cand"])] = r["sft_ll"]
    info["per_fold"][k] = {
        "n_pairs_train": len(cand["pairs_train"]), "n_pairs_test": len(cand["pairs_test"]),
        "sft_seconds": json.load(open(fd / "sft_info.json"))["seconds"], "rm_seconds": rm["seconds"],
        "dpo_seconds": json.load(open(fd / "dpo_out.json"))["seconds"],
        "grpo_seconds": json.load(open(fd / "grpo_out.json"))["seconds"],
        "grporm_seconds": json.load(open(fd / "grporm_out.json"))["seconds"],
        "grpo_reward_first": json.load(open(fd / "grpo_out.json"))["reward_first"],
        "grpo_reward_last": json.load(open(fd / "grpo_out.json"))["reward_last"],
        "grporm_reward_first": json.load(open(fd / "grporm_out.json"))["reward_first"],
        "grporm_reward_last": json.load(open(fd / "grporm_out.json"))["reward_last"]}

docs = sorted(greedy["sft"])
Y = lab.loc[docs, CODES].to_numpy()


def preds(m):
    v = [to_vec(greedy[m][d]) for d in docs]
    return np.array([x[0] for x in v]), np.array([x[1] for x in v])


def macro(P, idx):
    ks, fs, per = [], [], {}
    for j, c in enumerate(CODES):
        obs = Y[idx, j] != MISSING
        y, p = Y[idx, j][obs], P[idx, j][obs]
        if len(set(y)) < 2 and len(set(p)) < 2:
            continue
        k = cohen_kappa_score(y, p) if (len(set(y)) > 1 or len(set(p)) > 1) else np.nan
        f = f1_score(y, p, zero_division=0)
        if not np.isnan(k):
            ks.append(k); fs.append(f); per[c] = {"kappa": float(k), "f1": float(f), "n": int(obs.sum()), "pos": int(y.sum())}
    return float(np.mean(ks)), float(np.mean(fs)), per


res = {"n_docs": len(docs), "methods": {}}
P, V = {}, {}
all_idx = np.arange(len(docs))
for m in METHODS:
    V[m], P[m] = preds(m)
    mk, mf, per = macro(P[m], all_idx)
    rw = [reward(greedy[m][d], lab.loc[d])["total"] for d in docs]
    res["methods"][m] = {"macro_kappa": mk, "macro_f1": mf, "valid_rate": float(V[m].mean()),
                         "mean_rubric_reward": float(np.mean(rw)), "per_code": per}

rng = np.random.default_rng(0)
B = 2000
boot = {m: [] for m in METHODS if m != "sft"}
for _ in range(B):
    idx = rng.integers(0, len(docs), len(docs))
    base = macro(P["sft"], idx)[0]
    for m in boot:
        boot[m].append(macro(P[m], idx)[0] - base)
for m in boot:
    lo, hi = np.percentile(boot[m], [2.5, 97.5])
    res["methods"][m]["diff_vs_sft"] = {"observed": res["methods"][m]["macro_kappa"] - res["methods"]["sft"]["macro_kappa"],
                                        "ci95": [float(lo), float(hi)], "improves": bool(lo > 0)}

# ---- reward model on held-out pairs
def acc(pairs_, key, score):
    ok = []
    for p in pairs_:
        a, b = score[(p["doc"], p["chosen"])], score[(p["doc"], p["rejected"])]
        if key == "total":
            ok.append((p["doc"], float(a > b) if a != b else 0.5))
        else:
            if p["sa"][key] == p["sb"][key]:
                continue
            want = p["sa"][key] > p["sb"][key]
            ok.append((p["doc"], float((a > b) == want) if a != b else 0.5))
    return ok


rm_tot = {k: v["total"] for k, v in rm_s.items()}
out = {"n_pairs_test": len(pairs)}
a_rm, a_ll = acc(pairs, "total", rm_tot), acc(pairs, "total", ll_s)
out["total"] = {"rm_acc": float(np.mean([x for _, x in a_rm])), "sft_loglik_acc": float(np.mean([x for _, x in a_ll]))}
dl = sorted(set(d for d, _ in a_rm))
by = {d: ([x for dd, x in a_rm if dd == d], [x for dd, x in a_ll if dd == d]) for d in dl}
bd = []
for _ in range(B):
    s = rng.choice(dl, len(dl))
    r = np.concatenate([by[d][0] for d in s]); l = np.concatenate([by[d][1] for d in s])
    bd.append(r.mean() - l.mean())
lo, hi = np.percentile(bd, [2.5, 97.5])
out["total"]["diff"] = out["total"]["rm_acc"] - out["total"]["sft_loglik_acc"]
out["total"]["diff_ci95"] = [float(lo), float(hi)]; out["total"]["works"] = bool(lo > 0)
for c in CATS:
    sc = {k: v[c] for k, v in rm_s.items()}
    a1, a2 = acc(pairs, c, sc), acc(pairs, c, ll_s)
    out[c] = {"n": len(a1), "rm_acc": float(np.mean([x for _, x in a1])) if a1 else None,
              "sft_loglik_acc": float(np.mean([x for _, x in a2])) if a2 else None}
keys = sorted(rm_s)
rub = []
for k_ in folds_done:
    cand = json.load(open(TMP / f"fold{k_}" / "cand.json"))
    for d, v in cand["test"].items():
        for c, s in v["cands"].items():
            rub.append(((d, c), s["total"]))
rk = [k for k, _ in rub]
out["spearman_rm"] = float(spearmanr([rm_tot[k] for k in rk], [v for _, v in rub]).statistic)
out["spearman_sft_loglik"] = float(spearmanr([ll_s[k] for k in rk], [v for _, v in rub]).statistic)
out["n_test_candidates"] = len(rk)
res["reward_model"] = out
res["info"] = info
OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / "results.json", "w"), indent=1)
for m, v in res["methods"].items():
    print(m, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "per_code"})
print(json.dumps(out, indent=1))
