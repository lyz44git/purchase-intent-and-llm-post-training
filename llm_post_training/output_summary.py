"""Describe the answers each method gives on held-out questions: the number of distinct answers and the share of the
most common one, by fold and pooled.

Descriptive only; added after the registered analysis (design/deviations.md). Reads the cached out-of-fold answers and
reruns no model. Writes results/llm_post_training/output_summary.json.
"""
from __future__ import annotations
import collections, json
from common import OUT, TMP

METHODS = {"sft": None, "dpo": "dpo_out.json", "grpo": "grpo_out.json", "grporm": "grporm_out.json"}


def describe(counter):
    n = sum(counter.values())
    top, n_top = counter.most_common(1)[0]
    return {"n": n, "distinct_answers": len(counter), "most_common": top, "most_common_share": n_top / n,
            "share_none": counter.get("NONE", 0) / n}


folds_done = sorted(int(p.name[4:]) for p in TMP.glob("fold*") if (p / "grporm_out.json").exists())
res = {"folds": folds_done, "per_fold": {}, "pooled": {}, "folds_with_one_answer": {}}
pooled = {m: collections.Counter() for m in METHODS}
for k in folds_done:
    fd = TMP / f"fold{k}"
    greedy = {"sft": {d: v["greedy"] for d, v in json.load(open(fd / "cand.json"))["test"].items()}}
    for m, f in METHODS.items():
        if f:
            greedy[m] = json.load(open(fd / f))["greedy"]
    res["per_fold"][k] = {}
    for m in METHODS:
        c = collections.Counter(a.strip() for a in greedy[m].values())
        res["per_fold"][k][m] = describe(c)
        pooled[m].update(c)
for m in METHODS:
    res["pooled"][m] = describe(pooled[m])
    res["folds_with_one_answer"][m] = sum(v[m]["distinct_answers"] == 1 for v in res["per_fold"].values())
OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / "output_summary.json", "w"), indent=1)
print(json.dumps({"pooled": res["pooled"], "folds_with_one_answer": res["folds_with_one_answer"]}, indent=1))
