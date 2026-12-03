"""Round 2, part 1 (design/analysis_plan_b_round2.md): diagnosis from the cached round 1 outputs. No training.

1. scale of the reward model's three heads and each head's share of the variance of the total reward
2. whether the reward model prefers a collapsed policy's answer to the fine-tuned model's answer
3. how often the collapsed answers occur among the answers the reward model was trained on
4. DPO: kinds of malformed answers, and the make-up of its training pairs
5. metrics on the held-out questions about EV charging only

Reads tmp/llm_post_training/fold*/ (round 1 cache). Writes results/llm_post_training/round2_diagnosis.json.
"""
from __future__ import annotations
import collections, json
import numpy as np
from sklearn.metrics import cohen_kappa_score

from common import CATS, CODES, MISSING, OUT, SUB, TMP, W, load, parse, prompt, reward, target, to_vec

METHODS = {"sft": None, "dpo": "dpo_out.json", "grpo": "grpo_out.json", "grporm": "grporm_out.json"}
lab, txt = load()
FOLDS = sorted(int(p.name[4:]) for p in TMP.glob("fold*") if (p / "grporm_out.json").exists())
wv = np.array([W[c] for c in CATS])
res = {"plan": "design/analysis_plan_b_round2.md", "folds": FOLDS}


def cached(k):
    fd = TMP / f"fold{k}"
    cand = json.load(open(fd / "cand.json"))
    g = {"sft": {d: v["greedy"] for d, v in cand["test"].items()}}
    for m, f in METHODS.items():
        if f:
            g[m] = json.load(open(fd / f))["greedy"]
    return fd, cand, g


# ---- 1. head scales
heads = {}
for k in FOLDS:
    fd, _, _ = cached(k)
    S = np.array([[r[c] for c in CATS] for r in json.load(open(fd / "rm_eval.json"))["scores"]])
    tot = S @ wv
    heads[k] = {c: {"mean": float(S[:, j].mean()), "sd": float(S[:, j].std()), "rubric_weight": W[c],
                    "share_of_total_variance": float(np.cov(wv[j] * S[:, j], tot)[0, 1] / tot.var(ddof=1))}
                for j, c in enumerate(CATS)}
    heads[k]["n_candidates"] = int(len(S))
res["head_scales"] = heads

# ---- 2 and 3. the collapsed answers
from pipeline import rm_load, rm_score, tok_load      # noqa: E402  (loads torch)

collapse = {}
for k in FOLDS:
    fd, cand, g = cached(k)
    cnt = collections.Counter(g["grporm"].values())
    if len(cnt) > 2:
        continue
    ans, n_ans = cnt.most_common(1)[0]
    docs = sorted(g["grporm"])
    rm, tk = rm_load(fd), tok_load()
    ps = [prompt(txt[d]) for d in docs]
    s_col = rm_score(rm, tk, ps, [ans] * len(docs)) @ wv
    s_sft = rm_score(rm, tk, ps, [g["sft"][d] for d in docs]) @ wv
    r_col = np.array([reward(ans, lab.loc[d])["total"] for d in docs])
    r_sft = np.array([reward(g["sft"][d], lab.loc[d])["total"] for d in docs])
    differs = np.array([g["sft"][d].strip() != ans.strip() for d in docs])
    tr_docs = list(cand["train"])
    in_cands = np.mean([ans in cand["train"][d]["cands"] for d in tr_docs])
    chosen = sum(p["chosen"] == ans for p in cand["pairs_train"])
    rejected = sum(p["rejected"] == ans for p in cand["pairs_train"])
    collapse[k] = {
        "answer": ans.strip(), "share_of_held_out_answers": n_ans / len(docs), "distinct_answers": len(cnt),
        "held_out_questions": len(docs), "questions_where_fine_tuned_answer_differs": int(differs.sum()),
        "reward_model_prefers_collapsed_answer": float((s_col > s_sft)[differs].mean()),
        "rubric_prefers_collapsed_answer": float((r_col > r_sft)[differs].mean()),
        "rubric_prefers_fine_tuned_answer": float((r_col < r_sft)[differs].mean()),
        "mean_rubric_reward_collapsed": float(r_col.mean()), "mean_rubric_reward_fine_tuned": float(r_sft.mean()),
        "share_of_training_questions_with_answer_among_candidates": float(in_cands),
        "training_pairs": len(cand["pairs_train"]), "pairs_with_answer_chosen": int(chosen),
        "pairs_with_answer_rejected": int(rejected)}
    del rm
res["collapsed_answers"] = collapse


# ---- 4. DPO
def malformed_kind(a):
    toks = a.replace("<|endoftext|>", "").strip().split("\n")[0].strip().split()
    if not toks:
        return "empty"
    if any(t not in CODES and t != "NONE" for t in toks):
        return "unknown word"
    if "NONE" in toks:
        return "NONE with other codes"
    if len(set(toks)) != len(toks):
        return "repeated code"
    return "code without EV"


kinds, n_dpo, pairs_n, rej_bad, cho_bad, cho_target = collections.Counter(), 0, 0, 0, 0, 0
for k in FOLDS:
    fd, cand, g = cached(k)
    for d, a in g["dpo"].items():
        n_dpo += 1
        if not parse(a)[0]:
            kinds[malformed_kind(a)] += 1
    for p in cand["pairs_train"]:
        pairs_n += 1
        rej_bad += not parse(p["rejected"])[0]
        cho_bad += not parse(p["chosen"])[0]
        cho_target += p["chosen"] == target(lab.loc[p["doc"]].replace(MISSING, 0))
res["dpo"] = {"held_out_answers": n_dpo, "malformed": int(sum(kinds.values())), "malformed_by_kind": dict(kinds),
              "training_pairs": pairs_n, "share_rejected_malformed": rej_bad / pairs_n,
              "share_chosen_malformed": cho_bad / pairs_n, "share_chosen_is_consensus_target": cho_target / pairs_n}

# ---- 5. questions about EV charging only
greedy = {m: {} for m in METHODS}
for k in FOLDS:
    _, _, g = cached(k)
    for m in METHODS:
        greedy[m].update(g[m])
docs = [d for d in sorted(greedy["sft"]) if lab.loc[d, "EV"] == 1]
Y = lab.loc[docs, SUB].to_numpy()
ev_only = {"questions": len(docs)}
for m in METHODS:
    P = np.array([to_vec(greedy[m][d])[1][1:] for d in docs])
    ks = []
    for j in range(len(SUB)):
        obs = Y[:, j] != MISSING
        y, p = Y[obs, j], P[obs, j]
        if len(set(y)) < 2 and len(set(p)) < 2:
            continue
        ks.append(cohen_kappa_score(y, p))
    ev_only[m] = {"macro_kappa_nine_obstacle_codes": float(np.mean(ks)), "codes_with_defined_kappa": len(ks),
                  "mean_codes_score": float(np.mean([reward(greedy[m][d], lab.loc[d])["codes"] for d in docs])),
                  "valid_rate": float(np.mean([parse(greedy[m][d])[0] for d in docs]))}
res["ev_questions_only"] = ev_only

json.dump(res, open(OUT / "round2_diagnosis.json", "w"), indent=1)
print(json.dumps(res, indent=1))
