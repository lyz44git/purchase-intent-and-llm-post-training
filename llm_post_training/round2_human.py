"""Round 2, part 3 (design/analysis_plan_b_round2.md): the author's codes for 100 of the 240 questions.

Reports the kappa between the author and the coders' consensus by code, with bootstrap intervals, and the kappa of
supervised fine-tuning, GRPO with the rubric reward and each round 2 arm against the author's codes on these
questions. Codes whose author-to-consensus kappa is below 0.60 are listed as not reliably labeled, and a second macro
kappa without them is shown beside the primary one.

Reads the author's coding sheet (AUTHOR_CODES: a doc_id column and the ten 0/1 code columns; when EV is 0 the other
codes may be left blank and count as 0), the coded sample, the round 1 cache and the round 2 arm outputs. Adds the key
"part3_human_coding" to results/llm_post_training/results_round2.json, so run it after round2_aggregate.py.
Writes aggregates only: no question ids, texts or labels.
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from common import CODES, MISSING, OUT, REPO, TMP, load, to_vec

TMP2 = Path(os.environ.get("LLM_TMP_ROUND2", REPO / "tmp" / "llm_post_training_round2"))
SHEET = Path(os.environ.get("AUTHOR_CODES", REPO / "data_raw" / "author_codes_100.csv"))
ARMS = ["0", "N", "K", "R"]
RELIABLE = 0.60
B = 2000

lab, _ = load()
sheet = pd.read_csv(SHEET, dtype={"doc_id": str}).set_index("doc_id")
author = sheet[CODES].copy()
assert len(author) == 100 and author.index.is_unique and author.index.isin(lab.index).all()
assert author.EV.isin([0, 1]).all()
author.loc[author.EV == 0, CODES[1:]] = author.loc[author.EV == 0, CODES[1:]].fillna(0)
assert author.notna().all().all() and author.isin([0, 1]).all().all()
assert (author.loc[author.EV == 0, CODES[1:]] == 0).all().all()
author = author.astype(int)
docs = list(author.index)
A = author.loc[docs, CODES].to_numpy()
C = lab.loc[docs, CODES].to_numpy()                 # consensus; MISSING where the two coders disagree

# held-out answers of each method, from the fold in which the question was held out
ans = {"fine_tuned": {}, "grpo_rubric": {}}
ans.update({f"arm_{a}_final": {} for a in ARMS})
ans.update({f"arm_{a}_stopped_at_flag": {} for a in ARMS})
for k in range(5):
    g = {d: v["greedy"] for d, v in json.load(open(TMP / f"fold{k}" / "cand.json"))["test"].items()}
    ans["fine_tuned"].update(g)
    ans["grpo_rubric"].update(json.load(open(TMP / f"fold{k}" / "grpo_out.json"))["greedy"])
    for a in ARMS:
        run = json.load(open(TMP2 / f"fold{k}" / f"arm_{a}.json"))
        ep, f = run["epochs"], run["flag_epoch"]
        ans[f"arm_{a}_final"].update(ep[-1]["held_out"])
        ans[f"arm_{a}_stopped_at_flag"].update(ep[-1]["held_out"] if f is None else (g if f == 1 else ep[f - 2]["held_out"]))
have = [d for d in docs if all(d in v for v in ans.values())]
P = {m: np.array([to_vec(v[d])[1] for d in docs]) for m, v in ans.items()}


def kappas(Y, Pm, idx, codes=CODES):
    """Kappa by code over the questions in idx where Y is observed; codes with one value in both are skipped."""
    out = {}
    for c in codes:
        j = CODES.index(c)
        obs = Y[idx, j] != MISSING
        y, p = Y[idx, j][obs], Pm[idx, j][obs]
        if len(set(y)) < 2 and len(set(p)) < 2:
            continue
        out[c] = float(cohen_kappa_score(y, p))
    return out


def ci(vals):
    v = np.array(vals, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


rng = np.random.default_rng(0)
all_idx = np.arange(len(docs))
draws = [rng.integers(0, len(docs), len(docs)) for _ in range(B)]

# 1. the author against the coders' consensus
agree = kappas(C, A, all_idx)
boot = {c: [] for c in CODES}
boot_macro = []
for idx in draws:
    kb = kappas(C, A, idx)
    for c in CODES:
        boot[c].append(kb.get(c, np.nan))
    boot_macro.append(np.mean(list(kb.values())))
by_code = {}
for c in CODES:
    j = CODES.index(c)
    obs = C[:, j] != MISSING
    by_code[c] = {"kappa": agree.get(c), "ci95": ci(boot[c]) if c in agree else None, "n": int(obs.sum()),
                  "author_positive": int(A[obs, j].sum()), "consensus_positive": int(C[obs, j].sum()),
                  "raw_agreement": float((A[obs, j] == C[obs, j]).mean())}
unreliable = [c for c in CODES if agree.get(c) is not None and agree[c] < RELIABLE]
reliable = [c for c in CODES if c not in unreliable]

# 2. each method against the author's codes, and against the consensus on the same questions
methods = {}
for m in ans:
    ka, kc = kappas(A, P[m], all_idx), kappas(C, P[m], all_idx)
    kr = kappas(A, P[m], all_idx, reliable)
    bm = [np.mean(list(kappas(A, P[m], idx).values())) for idx in draws[:1000]]
    methods[m] = {"macro_kappa_vs_author": float(np.mean(list(ka.values()))), "ci95_vs_author": ci(bm),
                  "macro_kappa_vs_author_reliable_codes": float(np.mean(list(kr.values()))),
                  "macro_kappa_vs_consensus_same_questions": float(np.mean(list(kc.values()))),
                  "kappa_by_code_vs_author": ka}

res = json.load(open(OUT / "results_round2.json"))
res["part3_human_coding"] = {
    "n_questions": len(docs), "n_with_all_answers": len(have),
    "author_ev_positive": int(A[:, 0].sum()),
    "author_vs_consensus": {"by_code": by_code, "macro_kappa": float(np.mean(list(agree.values()))),
                            "macro_ci95": ci(boot_macro)},
    "reliability_threshold": RELIABLE, "codes_not_reliably_labeled": unreliable,
    "methods": methods,
    "notes": "Bootstrap: 2,000 resamples of the 100 questions for the author-consensus kappas, the first 1,000 of them "
             "for the methods. Model answers are each question's held-out answer from round 1 or round 2."}
json.dump(res, open(OUT / "results_round2.json", "w"), indent=1)
show = {k: v for k, v in res["part3_human_coding"].items() if k != "methods"}
show["methods"] = {m: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != "kappa_by_code_vs_author"}
                   for m, d in methods.items()}
print(json.dumps(show, indent=1))
