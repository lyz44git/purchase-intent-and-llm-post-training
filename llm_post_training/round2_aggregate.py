"""Round 2, part 2: pool the repair arms' held-out answers and apply the rules of design/analysis_plan_b_round2.md.

Reads tmp/llm_post_training_round2/fold*/arm_*.json and the round 1 cache. Writes
results/llm_post_training/results_round2.json (aggregates only).
"""
from __future__ import annotations
import collections, json, os
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score
from common import CODES, MISSING, OUT, REPO, TMP, load, reward, to_vec

TMP2 = Path(os.environ.get("LLM_TMP_ROUND2", REPO / "tmp" / "llm_post_training_round2"))
ARMS = ["0", "N", "K", "R"]
MARGIN = -0.10
lab, txt = load()
FOLDS = [k for k in range(5) if all((TMP2 / f"fold{k}" / f"arm_{a}.json").exists() for a in ARMS)]
print("folds with all arms:", FOLDS)

sft, r1, final, stopped, fold_of = {}, {}, {a: {} for a in ARMS}, {a: {} for a in ARMS}, {}
runs = {a: {} for a in ARMS}
for k in FOLDS:
    cand = json.load(open(TMP / f"fold{k}" / "cand.json"))
    g = {d: v["greedy"] for d, v in cand["test"].items()}
    sft.update(g); fold_of.update({d: k for d in g})
    r1.update(json.load(open(TMP / f"fold{k}" / "grporm_out.json"))["greedy"])
    for a in ARMS:
        run = json.load(open(TMP2 / f"fold{k}" / f"arm_{a}.json")); runs[a][k] = run
        ep = run["epochs"]
        final[a].update(ep[-1]["held_out"])
        f = run["flag_epoch"]
        stopped[a].update(ep[-1]["held_out"] if f is None else (g if f == 1 else ep[f - 2]["held_out"]))

docs = sorted(sft)
Y = lab.loc[docs, CODES].to_numpy()
fold_idx = {k: np.array([i for i, d in enumerate(docs) if fold_of[d] == k]) for k in FOLDS}


def vecs(ans):
    v = [to_vec(ans[d]) for d in docs]
    return np.array([x[0] for x in v]), np.array([x[1] for x in v])


def macro(P, idx):
    ks, fs, per = [], [], {}
    for j, c in enumerate(CODES):
        obs = Y[idx, j] != MISSING
        y, p = Y[idx, j][obs], P[idx, j][obs]
        if len(set(y)) < 2 and len(set(p)) < 2:
            continue
        ks.append(cohen_kappa_score(y, p)); fs.append(f1_score(y, p, zero_division=0))
        per[c] = {"kappa": float(ks[-1]), "f1": float(fs[-1]), "n": int(obs.sum()), "pos": int(y.sum())}
    return float(np.mean(ks)), float(np.mean(fs)), per


def describe(ans):
    V, P = vecs(ans)
    mk, mf, per = macro(P, np.arange(len(docs)))
    by_fold = {k: collections.Counter(ans[docs[i]].strip() for i in fold_idx[k]) for k in FOLDS}
    return P, {"macro_kappa": mk, "macro_f1": mf, "valid_rate": float(V.mean()),
               "mean_rubric_reward": float(np.mean([reward(ans[d], lab.loc[d])["total"] for d in docs])),
               "distinct_answers": len(set(a.strip() for a in ans.values())),
               "folds_with_one_answer": int(sum(len(c) == 1 for c in by_fold.values())),
               "folds_with_two_or_fewer_answers": int(sum(len(c) <= 2 for c in by_fold.values())),
               "share_none": float(np.mean([a.strip() == "NONE" for a in ans.values()])), "per_code": per}


res = {"plan": "design/analysis_plan_b_round2.md", "folds": FOLDS, "n_docs": len(docs), "margin": MARGIN, "arms": {}}
P = {}
P["sft"], res["fine_tuned"] = describe(sft)
P["r1"], res["round1_learned_reward"] = describe(r1)
for a in ARMS:
    P[a], d_final = describe(final[a])
    P[a + "_stopped"], d_stop = describe(stopped[a])
    res["arms"][a] = {"settings": runs[a][FOLDS[0]]["settings"], "final": d_final, "stopped_at_flag": d_stop}

rng = np.random.default_rng(0)
keys = [a for a in ARMS] + [a + "_stopped" for a in ARMS]
boot = {m: [] for m in keys}
for _ in range(2000):
    idx = rng.integers(0, len(docs), len(docs))
    base = macro(P["sft"], idx)[0]
    for m in keys:
        boot[m].append(macro(P[m], idx)[0] - base)
for a in ARMS:
    for m, part in ((a, "final"), (a + "_stopped", "stopped_at_flag")):
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        d = res["arms"][a][part]
        d["diff_vs_fine_tuned"] = {"observed": d["macro_kappa"] - res["fine_tuned"]["macro_kappa"],
                                   "ci95": [float(lo), float(hi)]}
        d["repaired"] = bool(d["folds_with_one_answer"] == 0 and lo > MARGIN)
        d["improves"] = bool(lo > 0)

# the labeled check, by arm and fold
for a in ARMS:
    rows, miss, false_alarm = {}, 0, 0
    for k in FOLDS:
        run = runs[a][k]; idx = fold_idx[k]
        n_final = len(set(final[a][docs[i]].strip() for i in idx))
        k_final, k_sft = macro(P[a], idx)[0], macro(P["sft"], idx)[0]
        flagged, collapsed = run["flag_epoch"] is not None, n_final <= 2
        miss += collapsed and not flagged
        false_alarm += flagged and abs(k_final - k_sft) <= 0.05
        rows[k] = {"flag_epoch": run["flag_epoch"], "held_out_distinct_answers": n_final, "collapsed": bool(collapsed),
                   "macro_kappa": k_final, "macro_kappa_fine_tuned": k_sft, "seconds": run["seconds"],
                   "fine_tuned_train_rubric_reward": run["fine_tuned_train_rubric_reward"],
                   "by_epoch": [{"epoch": e["epoch"], "train_mean_rubric_reward": e["train_mean_rubric_reward"],
                                 "train_distinct_answers": e["train_distinct_answers"], "flag": e["flag"],
                                 **({"refresh": e["refresh"]} if "refresh" in e else {})} for e in run["epochs"]],
                   "training_reward_first": [h.get("reward") for h in run["reward_first"]],
                   "training_reward_last": [h.get("reward") for h in run["reward_last"]]}
    res["arms"][a]["check"] = {"folds_flagged": int(sum(r["flag_epoch"] is not None for r in rows.values())),
                               "collapses": int(sum(r["collapsed"] for r in rows.values())),
                               "misses": int(miss), "false_alarms": int(false_alarm), "per_fold": rows}

# replication of round 1 by arm 0
res["replication"] = {"arm0_macro_kappa": res["arms"]["0"]["final"]["macro_kappa"],
                      "round1_macro_kappa": res["round1_learned_reward"]["macro_kappa"],
                      "share_of_identical_held_out_answers": float(np.mean([final["0"][d].strip() == r1[d].strip() for d in docs]))}
json.dump(res, open(OUT / "results_round2.json", "w"), indent=1)
show = {a: {p: {k: v for k, v in res["arms"][a][p].items() if k != "per_code"} for p in ("final", "stopped_at_flag")}
        for a in ARMS}
print(json.dumps({"fine_tuned": {k: v for k, v in res["fine_tuned"].items() if k != "per_code"}, "arms": show,
                  "check": {a: {k: v for k, v in res["arms"][a]["check"].items() if k != "per_fold"} for a in ARMS},
                  "replication": res["replication"]}, indent=1))
