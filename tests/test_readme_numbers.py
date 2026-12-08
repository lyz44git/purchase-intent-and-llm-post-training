"""Every number in the README's tables, and the numbers its text leans on, must equal the value in the result files."""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text()
FLAT = " ".join(README.split())          # line breaks and spacing do not matter
A = json.load(open(REPO / "results" / "purchase_intent" / "results.json"))
BUILD = json.load(open(REPO / "results" / "purchase_intent" / "build_summary.json"))
CHECK = (REPO / "results" / "purchase_intent" / "data_check.txt").read_text()
B = json.load(open(REPO / "results" / "llm_post_training" / "results.json"))
ANSWERS = json.load(open(REPO / "results" / "llm_post_training" / "output_summary.json"))
CORPUS = json.load(open(REPO / "design" / "corpus_meta.json"))
AGREE = {r["code"]: r for r in csv.DictReader(open(REPO / "design" / "coder_agreement.csv"))}


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def ci(d):
    return f"{signed(d['observed'])} ({f3(d['ci95'][0])} to {f3(d['ci95'][1])})"


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def has(text):
    text = " ".join(text.split())
    assert text in FLAT, f"not in README: {text}"


def test_purchase_intent_table():
    names = {"logit": "| Logistic regression on recency and frequency counts |",
             "lgbm": "| LightGBM, the same counts plus sessions, items, active days and hour of day |",
             "gru": "| GRU over the last 64 events (3 seeds) |",
             "transformer": "| Transformer over the last 64 events (3 seeds) |"}
    for k, name in names.items():
        m = A["models"][k]
        diff = ci(m["pr_auc_diff_vs_lgbm"]) if k != "lgbm" else ""
        has(f"{name} {f3(m['pr_auc'])} | {diff} | {f3(m['roc_auc'])} | {pct(m['capture_top1pct'])} | "
            f"{pct(m['capture_top5pct'])} | {m['pred_over_actual']:.2f} |".replace("|  |", "| |"))
    assert not any(m.get("pr_auc_diff_vs_lgbm", {}).get("beats") for m in A["models"].values())


def test_purchase_intent_text():
    m = A["models"]
    has(f"286 of the {A['n_test']:,} test rows ({pct(A['base_rate_test'], 2)})")
    assert A["test_buyers"] == 286
    has(f"the logistic regression scores {f3(m['logit']['pr_auc'])}, LightGBM {f3(m['lgbm']['pr_auc'])}, "
        f"the Transformer {f3(m['transformer']['pr_auc'])} and the GRU\n{f3(m['gru']['pr_auc'])}")
    has(f"The difference is {ci(m['gru']['pr_auc_diff_vs_lgbm'])}, and for the\n"
        f"Transformer {ci(m['transformer']['pr_auc_diff_vs_lgbm'])}")
    roc = [v["roc_auc"] for v in m.values()]
    has(f"ROC-AUC runs from {f3(min(roc))} to {f3(max(roc))} with the GRU highest")
    assert max(m, key=lambda k: m[k]["roc_auc"]) == "gru"
    top5 = [v["capture_top5pct"] for v in m.values()]
    has(f"holds {pct(min(top5))} to {pct(max(top5))} of buyers")
    ratio = [v["pred_over_actual"] for v in m.values()]
    has(f"is {min(ratio):.2f} to {max(ratio):.2f}\ntimes the number of purchases")
    has(f"placed {pct(m['logit']['capture_top1pct'])} of buyers in its top 1% of scores")
    has(f"the difference in PR-AUC was {signed(m['gru']['pr_auc_diff_vs_lgbm']['observed'])} (95% CI "
        f"{f3(m['gru']['pr_auc_diff_vs_lgbm']['ci95'][0])} to {f3(m['gru']['pr_auc_diff_vs_lgbm']['ci95'][1])})")
    has(f"a random ranking has a PR-AUC of about {A['base_rate_test']:.4f}")
    assert all(not (v["pr_auc_diff_vs_lgbm"]["ci95"][0] > 0 or v["pr_auc_diff_vs_lgbm"]["ci95"][1] < 0)
               for k, v in m.items() if k != "lgbm")      # "all three intervals against LightGBM include zero"


def test_earlier_buyers_split():
    sub = A["first_purchase_subgroup"]
    rows, buyers = A["n_test"] - sub["rows"], A["test_buyers"] - sub["buyers"]
    has(f"are {pct(rows / A['n_test'])} of\nthe test rows ({rows:,}) and {pct(buyers / A['test_buyers'], 0)} of the "
        f"buyers ({buyers} of {A['test_buyers']})")
    has(f"{pct(buyers / rows)} of them are followed by a purchase, against {pct(sub['buyers'] / sub['rows'], 2)} of")
    first = [v["pr_auc_first_purchase"] for v in A["models"].values()]
    assert max(first) < 0.011
    first_roc = sorted(f"{v['roc_auc_first_purchase']:.2f}" for v in A["models"].values())
    has(f"ROC-AUC is {first_roc[0]} to {first_roc[-1]}")


def test_purchase_intent_methods_and_data():
    by = {r["split"]: r for r in BUILD["summary"]}
    has(f"({by['train']['rows']:,} rows, {by['train']['buyers']:,} followed by a purchase)")
    has(f"({by['val']['rows']:,} rows, {by['val']['buyers']})")
    has(f"({by['test']['rows']:,} rows of {by['test']['visitors']:,} visitors)")
    assert (len(BUILD["cutoffs"]["train"]), BUILD["cutoffs"]["train"][0], BUILD["cutoffs"]["train"][-1]) == \
        (9, "2015-06-01", "2015-07-27")
    assert BUILD["cutoffs"]["val"] == ["2015-08-10"] and BUILD["cutoffs"]["test"] == ["2015-08-24", "2015-08-31"]
    assert (by["train"]["buyers"], by["val"]["buyers"]) == (A["train_buyers"], A["val_buyers"]) == (1616, 159)
    has(f"{BUILD['events']:,} events (2,664,312 views, 69,332 add-to-carts, 22,457 transactions) of "
        f"{BUILD['visitors']:,} visitors on 235,061 items")
    for token in ("rows 2756101", "visitors 1407580", "items 235061", "view 2664312, addtocart 69332, transaction 22457",
                  "2015-05-03..2015-09-18"):
        assert token in CHECK
    assert A["info"]["seq_seconds"] / 60 < 6.5          # "about six minutes"


def test_llm_table():
    names = {"sft": "| Supervised fine-tuning (LoRA) |", "dpo": "| DPO on preference pairs |",
             "grpo": "| GRPO, rubric reward |", "grporm": "| GRPO, learned reward model |"}
    for k, name in names.items():
        m = B["methods"][k]
        diff = ci(m["diff_vs_sft"]) if k != "sft" else ""
        valid = "100%" if m["valid_rate"] == 1 else pct(m["valid_rate"])
        has(f"{name} {f3(m['macro_kappa'])} | {diff} | {f3(m['macro_f1'])} | {valid} | "
            f"{f3(m['mean_rubric_reward'])} |".replace("|  |", "| |"))
    assert not any(m.get("diff_vs_sft", {}).get("improves") for m in B["methods"].values())


def test_llm_text_and_kappa_by_code():
    sft, grpo = B["methods"]["sft"], B["methods"]["grpo"]
    assert B["n_docs"] == 235 and CORPUS["coding"] == 240
    has(f"reaches a macro kappa of {f3(sft['macro_kappa'])}")
    has(f"format for {pct(1 - B['methods']['dpo']['valid_rate'])} of questions")
    ev = sft["per_code"]["EV"]
    has(f"(kappa {f3(ev['kappa'])}; the two coders agree with each other at {AGREE['EV']['kappa']})")
    has(f"code and safety ({f3(sft['per_code']['CODE']['kappa'])}) and electrical capacity "
        f"({f3(sft['per_code']['CAPACITY']['kappa'])})")
    has(f"({f3(sft['per_code']['SHARE']['kappa'])} and\n{f3(sft['per_code']['ROUTE']['kappa'])})")
    rare = [c for c, v in sft["per_code"].items() if v["pos"] <= 23]
    assert len(rare) == 5 and min(sft["per_code"][c]["pos"] for c in rare) == 2
    assert max(sft["per_code"][c]["kappa"] for c in rare) < 0.1445
    has(f"{ev['n'] - ev['pos']} of the {ev['n']} questions are not about EV charging")
    title = {"EV": "About home EV charging", "CAPACITY": "Not enough electrical capacity",
             "SHARE": "Reuse or share an existing circuit", "ROUTE": "Wiring route or distance",
             "CODE": "Code, safety or equipment specification", "OLDHOME": "Older home or legacy equipment",
             "SHARED": "Shared or rented property", "COST": "Cost", "LOWPOWER": "Reduced-power workaround",
             "NOGARAGE": "Outdoor or no-garage parking"}
    for c, name in title.items():
        s, g = sft["per_code"][c], grpo["per_code"][c]
        pos = f"{s['pos']} of {s['n']}" if c == "EV" else str(s["pos"])
        has(f"| `{c}` {name} | {pos} | {f3(s['kappa'])} | {f3(g['kappa'])} | {AGREE[c]['kappa']} |")
    kappas = [float(r["kappa"]) for r in AGREE.values()]
    has(f"their kappa by code is {min(kappas):.2f} to {max(kappas):.2f}")
    assert AGREE["EV"]["n"] == "240" and all(r["n"] == "100" for c, r in AGREE.items() if c != "EV")


def test_reward_model_text():
    rm = B["reward_model"]
    pairs_train = sum(v["n_pairs_train"] for v in B["info"]["per_fold"].values())
    has(f"trained on {pairs_train:,} preference pairs")
    t = rm["total"]
    has(f"On {rm['n_pairs_test']} held-out pairs it prefers the better answer {pct(t['rm_acc'])} of the time")
    has(f"does so {pct(t['sft_loglik_acc'])} of the time (difference\n{f3(t['diff'])}, "
        f"{f3(t['diff_ci95'][0])} to {f3(t['diff_ci95'][1])})")
    assert t["works"] is False
    has(f"Pooled over the {rm['n_test_candidates']:,} held-out candidate answers")
    has(f"is {rm['spearman_rm']:.2f} for\nthe reward model and {rm['spearman_sft_loglik']:.2f} for the log-likelihood")
    has(f"An\naccuracy of {pct(t['rm_acc'])} on those pairs")
    m = B["methods"]
    has(f"the macro kappa fell from {f3(m['sft']['macro_kappa'])} to {f3(m['grporm']['macro_kappa'])} and the mean "
        f"rubric reward from {f3(m['sft']['mean_rubric_reward'])}\nto {f3(m['grporm']['mean_rubric_reward'])}")
    assert m["grporm"]["valid_rate"] == 1.0


def test_training_reward_rose_under_the_learned_reward():
    rises = []
    for v in B["info"]["per_fold"].values():
        first = np.mean([x["reward"] for x in v["grporm_reward_first"]])
        last = np.mean([x["reward"] for x in v["grporm_reward_last"]])
        rises.append(last - first)
    assert len(rises) == 5 and min(rises) > 0
    has(f"by {min(rises):.1f} to {max(rises):.1f} on the reward model's scale")


def test_answer_counts_table():
    names = {"sft": "| Supervised fine-tuning (LoRA) |", "dpo": "| DPO on preference pairs |",
             "grpo": "| GRPO, rubric reward |", "grporm": "| GRPO, learned reward model |"}
    for k, name in names.items():
        p = ANSWERS["pooled"][k]
        assert p["n"] == B["n_docs"]
        has(f"{name} {p['distinct_answers']} | {ANSWERS['folds_with_one_answer'][k]} of 5 | {pct(p['share_none'])} |")
    rm = [v["grporm"] for v in ANSWERS["per_fold"].values()]
    one = [v for v in rm if v["distinct_answers"] == 1]
    assert len(one) == 4 and sum(v["most_common"] == "NONE" for v in one) == 1
    lists = [len(v["most_common"].split()) for v in one if v["most_common"] != "NONE"]
    assert (min(lists), max(lists)) == (3, 6)
    assert sorted(v["distinct_answers"] for v in rm) == [1, 1, 1, 1, 2]
    ev = B["methods"]["sft"]["per_code"]["EV"]
    has(f"{pct(1 - ev['pos'] / ev['n'])} of the questions are not about EV charging")
    has(f"gives {ANSWERS['pooled']['grpo']['distinct_answers']} different answers and answers `NONE` to "
        f"{pct(ANSWERS['pooled']['grpo']['share_none'])}")


def test_corpus_counts():
    has(f"{CORPUS['unique_questions']} unique questions matching two tags (`electric-vehicle`, `evse`) or eight "
        f"search phrases; a seeded sample of {CORPUS['sample']}, of which {CORPUS['development']} were used to write "
        f"the codebook and {CORPUS['coding']} were coded")
    rules = [r["rule"] for r in CORPUS["rules"]]
    assert sum(r.startswith("tag:") for r in rules) == 2 and sum(r.startswith("search:") for r in rules) == 8
    assert CORPUS["pulled_utc"].startswith("2026-11-13")


def test_capture_curves_match_the_reported_shares():
    curves = json.load(open(REPO / "results" / "purchase_intent" / "capture_curves.json"))
    sh = curves["shares"]
    for k, m in A["models"].items():
        assert curves["all"][k][sh.index(0.01)] == m["capture_top1pct"]
        assert curves["all"][k][sh.index(0.05)] == m["capture_top5pct"]
    sub = A["first_purchase_subgroup"]
    assert (curves["all"]["rows"], curves["all"]["buyers"]) == (A["n_test"], A["test_buyers"])
    assert (curves["never_bought"]["rows"], curves["never_bought"]["buyers"]) == (sub["rows"], sub["buyers"])
    for group in ("all", "never_bought"):
        for k in A["models"]:
            c = curves[group][k]
            assert c == sorted(c) and c[-1] == 1.0
    i = sh.index(0.01)
    first = [curves["never_bought"][k][i] for k in A["models"]]
    everyone = [curves["all"][k][i] for k in A["models"]]
    has(f"the top 1% of those rows holds {pct(min(first))} to {pct(max(first))} of first-time\n"
        f"buyers, against {pct(min(everyone))} to {pct(max(everyone))} of all buyers")


def test_purchase_intent_round2():
    R2 = json.load(open(REPO / "results" / "purchase_intent" / "results_round2.json"))
    m, d = R2["models"], R2["differences"]
    names = {"m0_counts": "| Counts only (the 20 inputs LightGBM used in round 1) |",
             "m1_gru": "| Counts and a GRU branch over the last 64 events |",
             "m2_transformer": "| Counts and a Transformer branch |",
             "m3_gru_pretrained": "| Counts and a GRU branch pretrained to predict the next event |"}
    for k, name in names.items():
        x = m[k]
        has(f"{name} {f3(x['pr_auc'])} | {f3(x['roc_auc'])} | {pct(x['capture_top1pct'])} | "
            f"{pct(x['capture_top5pct'])} | {x['pred_over_actual']:.2f} | {f3(x['pr_auc_six_or_more_events'])} |")
    assert not R2["rule_met"]
    has(f"The difference is {ci(d['m1_gru_minus_m0_counts__all'])}. The rule\nwas not met.")
    six = R2["six_or_more_events"]
    has(f"Among the {six['rows']:,} rows with six or\nmore events ({pct(six['rows'] / R2['n_test'])} of test rows, "
        f"holding {six['buyers']} of the {R2['test_buyers']} buyers)")
    for key in ("m1_gru_minus_m0_counts__six_or_more_events", "m2_transformer_minus_m0_counts__all",
                "m3_gru_pretrained_minus_m1_gru__all", "m0_counts_minus_round1_lgbm__all",
                "m0_counts_minus_round1_logit__all"):
        assert ci(d[key]).replace(" ", "") in README.replace("\n", "").replace(" ", ""), key
    assert f"{R2['info']['pretrain_sequences']:,} visitors" in README
    secondary = [v for v in d.values() if v["role"] == "secondary"]
    assert not any(v["above_zero"] for v in secondary)


def test_llm_round2():
    R = json.load(open(REPO / "results" / "llm_post_training" / "results_round2.json"))
    D = json.load(open(REPO / "results" / "llm_post_training" / "round2_diagnosis.json"))
    change = {"0": "None (a rerun)", "N": "Each head's score bounded by a logistic function",
              "K": "KL penalty 0.04 toward the fine-tuned model",
              "R": "As N, and the reward model retrained on the policy's own answers after epochs 1 and 2"}
    for a, d in R["arms"].items():
        f, c = d["final"], d["check"]
        has(f"| {a} | {change[a]} | {f3(f['macro_kappa'])} | {ci(f['diff_vs_fine_tuned'])} | "
            f"{f['folds_with_one_answer']} of 5 | {c['folds_flagged']} of 5 |")
        assert not f["repaired"] and not f["improves"] and c["misses"] == 0
    assert R["replication"]["share_of_identical_held_out_answers"] == 1.0
    lost = [-R["arms"][a]["final"]["diff_vs_fine_tuned"]["observed"] for a in R["arms"]]
    has(f"lost {f3(min(lost))} to {f3(max(lost))} in macro")
    runs = [r for d in R["arms"].values() for r in d["check"]["per_fold"].values()]
    assert len(runs) == 20 and sum(r["flag_epoch"] == 1 for r in runs) == 18
    assert sum(d["check"]["false_alarms"] for d in R["arms"].values()) == 1
    stop = [d["stopped_at_flag"]["macro_kappa"] for d in R["arms"].values()]
    has(f"gives a macro kappa of {f3(min(stop))} to {f3(max(stop))}")
    col = D["collapsed_answers"].values()
    rm = [v["reward_model_prefers_collapsed_answer"] for v in col]
    ru = [v["rubric_prefers_collapsed_answer"] for v in col]
    has(f"{100 * min(rm):.1f}% to {100 * max(rm):.0f}% of questions per fold")
    has(f"the rubric does so on {100 * min(ru):.1f}% to {100 * max(ru):.1f}%")
    f0 = D["collapsed_answers"]["0"]
    n0 = f0["questions_where_fine_tuned_answer_differs"]
    assert f0["reward_model_prefers_collapsed_answer"] == 1.0
    has(f"({n0} of {n0} in the first fold)")
    assert sum(v["share_of_training_questions_with_answer_among_candidates"] == 0 for v in col) == 1
    fmt = [h["format"]["share_of_total_variance"] for h in D["head_scales"].values()]
    has(f"carries {100 * min(fmt):.0f}% to {100 * max(fmt):.0f}% of the")
    H = R["part3_human_coding"]
    av = H["author_vs_consensus"]
    has(f"kappa of {f3(av['macro_kappa'])} ({f3(av['macro_ci95'][0])} to {f3(av['macro_ci95'][1])})")
    ks = {c: d["kappa"] for c, d in av["by_code"].items()}
    has(f"from {f3(min(ks.values()))} for cost to 1.000 for four codes")
    assert min(ks, key=ks.get) == "COST" and sum(v == 1.0 for v in ks.values()) == 4
    assert H["codes_not_reliably_labeled"] == [] and H["n_questions"] == 100
    has(f"at a macro kappa of {f3(av['macro_kappa'])}")
    M = H["methods"]
    for m in ("fine_tuned", "grpo_rubric"):
        has(f"{f3(M[m]['macro_kappa_vs_author'])} ({f3(M[m]['ci95_vs_author'][0])} to {f3(M[m]['ci95_vs_author'][1])})")
    arms = [M[f"arm_{a}_final"]["macro_kappa_vs_author"] for a in R["arms"]]
    cons = [M[f"arm_{a}_final"]["macro_kappa_vs_consensus_same_questions"] for a in R["arms"]]
    has(f"four learned-reward arms of section 3 {f3(min(arms))} to {f3(max(arms))}")
    has(f"score {f3(M['fine_tuned']['macro_kappa_vs_consensus_same_questions'])}, "
        f"{f3(M['grpo_rubric']['macro_kappa_vs_consensus_same_questions'])} and {f3(min(cons))} to {f3(max(cons))}")


def test_llm_round2_details():
    """Statements added with Figures 5 to 7: the check's two conditions, arm R's refreshes, the labels' support."""
    R = json.load(open(REPO / "results" / "llm_post_training" / "results_round2.json"))
    D = json.load(open(REPO / "results" / "llm_post_training" / "round2_diagnosis.json"))
    runs = [r for d in R["arms"].values() for r in d["check"]["per_fold"].values()]
    first = [r["by_epoch"][r["flag_epoch"] - 1] for r in runs]
    answers = sum(e["train_distinct_answers"] < 3 for e in first)
    reward = sum(e["train_mean_rubric_reward"] < r["fine_tuned_train_rubric_reward"] - 0.05 for e, r in zip(first, runs))
    assert answers == 20
    has(f"Every first flag met the distinct-answer condition, and {reward} also met the rubric-reward condition")
    assert sum(r["held_out_distinct_answers"] == 1 for r in runs) == 17 and max(r["held_out_distinct_answers"] for r in runs) == 2
    alarm = [(a, k) for a, d in R["arms"].items() for k, r in d["check"]["per_fold"].items()
             if abs(r["macro_kappa"] - r["macro_kappa_fine_tuned"]) <= 0.05]
    assert alarm == [("N", "3")]                     # shown as fold 4
    has("arm N, fold 4, which ended with two answers")
    assert R["arms"]["N"]["check"]["per_fold"]["3"]["held_out_distinct_answers"] == 2
    refresh = [e["refresh"]["new_pairs"] for r in R["arms"]["R"]["check"]["per_fold"].values()
               for e in r["by_epoch"] if "refresh" in e]
    has(f"in {sum(n == 0 for n in refresh)} of its {len(refresh)} refreshes the policy's samples gave no new pair")
    H = R["part3_human_coding"]
    bc = H["author_vs_consensus"]["by_code"]
    has(f"(shared property {bc['SHARED']['consensus_positive']}, reduced power {bc['LOWPOWER']['consensus_positive']})")
    assert bc["SHARED"]["kappa"] == bc["LOWPOWER"]["kappa"] == 1.0
    low = sorted(c for c, v in bc.items() if v["ci95"][0] < H["reliability_threshold"])
    assert low == ["COST", "SHARE"]                  # "the intervals for cost and sharing a circuit reach below it"
    M = H["methods"]
    for label in ("macro_kappa_vs_author", "macro_kappa_vs_consensus_same_questions"):
        order = sorted(M, key=lambda m: -M[m][label])
        finals = [m for m in order if m.endswith("final") or m in ("fine_tuned", "grpo_rubric")]
        assert set(finals[:2]) == {"fine_tuned", "grpo_rubric"}
    a, c = "macro_kappa_vs_author", "macro_kappa_vs_consensus_same_questions"
    assert (M["arm_0_final"][a] < M["arm_R_final"][a]) != (M["arm_0_final"][c] < M["arm_R_final"][c])   # they swap
    ev = D["ev_questions_only"]
    has(f"On the {ev['questions']} held-out questions about EV charging, macro kappa over the nine obstacle codes "
        f"alone is {f3(ev['sft']['macro_kappa_nine_obstacle_codes'])} for supervised fine-tuning and "
        f"{f3(ev['grpo']['macro_kappa_nine_obstacle_codes'])} for GRPO")
    dpo = D["dpo"]
    has(f"{dpo['malformed_by_kind']['NONE with other codes']} of its {dpo['malformed']} malformed answers put `NONE`")
    has(f"{pct(dpo['share_rejected_malformed'])} of the rejected answers were malformed")
    assert dpo["share_chosen_malformed"] == 0


def test_capture_counts_in_figure3():
    curves = json.load(open(REPO / "results" / "purchase_intent" / "capture_curves.json"))
    i = curves["shares"].index(0.01)
    assert round(curves["all"]["logit"][i] * curves["all"]["buyers"]) == 133
    has(f"ranked among themselves ({curves['never_bought']['buyers']} buyers)")
