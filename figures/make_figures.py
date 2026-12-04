"""Draw Figures 1 to 7 from the result files in results/ and design/. No data are needed.

Usage: python figures/make_figures.py        (set FIGURES_OUT to write somewhere else)
Colours: navy = the simpler method each test starts from; blue = the heavier methods; grey = a reference;
orange = the learned reward model.

1 overview of both studies          2 the two purchase comparisons     3 buyers found among the top-scored rows
4 kappa by code                     5 the author's codes               6 the two scorers on the collapsed answers
7 the training check in round 2
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FIGURES_OUT", REPO / "figures"))
NAVY, BLUE, PALE, GREY, ORANGE, INK, MUTED = "#1f3b5c", "#3f78b0", "#8fb3d9", "#9aa3ad", "#e07b39", "#1d232a", "#586371"
RULE, GRID = "#dedfe1", "#e8ebee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 190, "savefig.facecolor": "white"})


def load(*parts):
    return json.loads(REPO.joinpath(*parts).read_text())


A = load("results", "purchase_intent", "results.json")
A2 = load("results", "purchase_intent", "results_round2.json")
CURVES = load("results", "purchase_intent", "capture_curves.json")
B = load("results", "llm_post_training", "results.json")
B2 = load("results", "llm_post_training", "results_round2.json")
DIAG = load("results", "llm_post_training", "round2_diagnosis.json")
ANSWERS = load("results", "llm_post_training", "output_summary.json")
AGREE = {r["code"]: float(r["kappa"]) for r in csv.DictReader(open(REPO / "design" / "coder_agreement.csv"))}


def signed(v):
    return f"{v:+.3f}".replace("-", "−")


def interval(d, metric):
    lo, hi = d["ci95"]
    return f"Δ {metric}  {signed(d['observed'])}   [{signed(lo)}, {signed(hi)}]"


def save(fig, name, **kw):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.2, **kw)
    plt.close(fig)


def figure1():
    """Overview: one headline number per study, then each study's comparisons."""
    fig = plt.figure(figsize=(11, 5.4))
    fig.text(.045, .915, "Neither study established a gain over its baseline", fontsize=20, weight="bold", color=INK)
    left, right = .045, .525
    fig.add_artist(Line2D([.488, .488], [.135, .813], transform=fig.transFigure, lw=.85, color="#d7dee2"))
    for x, head in ((left, "14-day purchase prediction"), (right, "Coding home EV-charging questions")):
        fig.text(x, .80, head, fontsize=13, weight="bold", color=INK)
    fig.text(left, .65, f"{A['models']['logit']['capture_top1pct']:.1%}", fontsize=39, weight="bold", color=NAVY)
    one, folds = ANSWERS["folds_with_one_answer"]["grporm"], len(ANSWERS["folds"])
    fig.text(right, .65, f"{one} of {folds}", fontsize=39, weight="bold", color=ORANGE)
    fig.text(left, .535, "of the test rows followed by a purchase fell in\nthe top 1% of logistic-regression scores.",
             fontsize=12, color=INK, linespacing=1.45)
    fig.text(right, .535, "folds in which GRPO on a learned reward gave\none answer to every held-out question.",
             fontsize=12, color=INK, linespacing=1.45)
    for x in (left, right):
        fig.add_artist(Rectangle((x, .473), .412, .002, transform=fig.transFigure, color="#d7dee2", linewidth=0))
    repairs = [B2["arms"][a]["final"]["repaired"] for a in ("N", "K", "R")]
    entries = [(left, .397, "Round 1  ·  GRU vs LightGBM (the rule)", interval(A["models"]["gru"]["pr_auc_diff_vs_lgbm"], "PR-AUC")),
               (left, .224, "Round 2  ·  adding a GRU branch to the counts",
                interval(A2["differences"]["m1_gru_minus_m0_counts__all"], "PR-AUC")),
               (right, .397, "Best post-training method  ·  rubric GRPO vs SFT",
                interval(B["methods"]["grpo"]["diff_vs_sft"], "κ")),
               (right, .224, "Round 2  ·  three changes to the learned reward",
                f"{sum(repairs)} of {len(repairs)} met the repair rule")]
    for x, y, label, value in entries:
        fig.text(x, y, label, fontsize=10, color=MUTED)
        fig.text(x, y - .062, value, fontsize=13, weight="bold", color=INK)
    fig.text(left, .05, "Brackets: paired 95% intervals. PR-AUC = average precision. κ = macro kappa. "
             "SFT = supervised fine-tuning.", fontsize=9.3, color=MUTED)
    save(fig, "figure1.png")


def figure2():
    """The primary purchase comparison of each round on one axis."""
    first, second = A["models"]["gru"]["pr_auc_diff_vs_lgbm"], A2["differences"]["m1_gru_minus_m0_counts__all"]
    assert second["role"] == "primary" and A["n_test"] == A2["n_test"]
    fig = plt.figure(figsize=(10.4, 3.9))
    ax = fig.add_axes([0.31, 0.34, 0.50, 0.385])
    fig.text(0.035, 0.88, f"The 95% interval for adding a GRU branch to the counts ends at {signed(second['ci95'][1])}",
             fontsize=17, weight="bold", color=INK)
    fig.text(0.035, 0.79, f"Both comparisons are on the same test rows ({A['test_buyers']} followed by a purchase, "
             f"of {A['n_test']:,}).", fontsize=11, color=MUTED)
    ax.set(xlim=(-0.082, 0.022), ylim=(-0.62, 1.48), yticks=[])
    ax.set_xticks([-0.08, -0.06, -0.04, -0.02, 0.0, 0.02])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.2f}".replace("-", "−") if v else "0"))
    ax.tick_params(axis="x", length=0, pad=6, labelsize=10, colors=MUTED)
    ax.spines[:].set_visible(False); ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color("#c9ced4")
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.axvline(0, color=GREY, linewidth=1.8)
    ax.set_xlabel("Difference in PR-AUC on the test rows", fontsize=11, color=INK, labelpad=7)
    rows = [(1, first, "Round 1  ·  raw events", "GRU versus LightGBM"),
            (0, second, "Round 2  ·  added branch", "Counts and GRU branch versus counts only")]
    for y, d, name, comparison in rows:
        lo, hi = d["ci95"]
        ax.hlines(y, lo, hi, color=BLUE, linewidth=2.7, zorder=3)
        ax.vlines([lo, hi], y - 0.075, y + 0.075, color=BLUE, linewidth=1.6, zorder=3)
        ax.scatter(d["observed"], y, s=100, color=BLUE, edgecolor="white", linewidth=1.4, zorder=4)
        yf = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        fig.text(0.035, yf + 0.015, name, fontsize=12, va="bottom", weight="bold", color=NAVY)
        fig.text(0.035, yf - 0.012, comparison, fontsize=10, va="top", color=INK)
        fig.text(0.845, yf + 0.008, signed(d["observed"]), fontsize=13, weight="bold", color=BLUE)
        fig.text(0.845, yf - 0.045, f"[{signed(lo)}, {signed(hi)}]", fontsize=10, color=MUTED)
    fig.text(0.035, 0.12, "Paired 95% intervals from 1,000 bootstrap resamples that give each visitor one weight across "
             "both test cutoffs and both models. Positive differences favor the GRU.", color=MUTED, fontsize=9)
    fig.text(0.035, 0.058, "The rule fixed in advance required the whole interval to lie above zero. "
             "It was not met in either round.", color=MUTED, fontsize=9)
    save(fig, "figure2.png")


def figure3():
    """Capture curves: the share of all buyers that falls among the top-scored rows."""
    sh = CURVES["shares"]; i = sh.index(0.01)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"wspace": 0.2})
    lines = [("lgbm", "LightGBM", GREY, 1.2, "s"), ("gru", "GRU", BLUE, 1.2, "^"),
             ("transformer", "Transformer", PALE, 1.2, "D"), ("logit", "Logistic regression", NAVY, 2.6, "o")]
    for ax, key in ((axs[0], "all"), (axs[1], "never_bought")):
        g = CURVES[key]
        ax.plot(sh, sh, color=GREY, ls="--", lw=1, zorder=1)
        ax.text(0.0035, 0.075, "rows chosen at random", color=MUTED, fontsize=8, ha="left", va="center")
        ax.axvline(0.01, color="#c9ced4", lw=0.9, zorder=0)
        for k, lab, col, lw, mk in lines:
            ax.plot(sh, g[k], color=col, lw=lw, marker=mk, ms=4.8 if lw > 2 else 3.2, mec="white", mew=0.7, label=lab,
                    zorder=4 if lw > 2 else 3, alpha=1 if lw > 2 else 0.85)
        top = g["logit"][i]
        ax.annotate(f"logistic regression:\n{round(top * g['buyers'])} of {g['buyers']} ({100 * top:.1f}%)", (0.01, top),
                    xytext=(0.0011, top + 0.22), fontsize=8.6, color=NAVY, weight="bold",
                    arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
        ax.set_xscale("log"); ax.set_xticks([0.001, 0.01, 0.1, 1.0])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Share of rows selected, highest scores first (log scale)", color=MUTED)
        ax.grid(axis="y", color="#eef0f2", lw=0.8); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color("#c9ced4"); ax.tick_params(length=0)
    lo, hi = min(CURVES["never_bought"][k][i] for k, *_ in lines), max(CURVES["never_bought"][k][i] for k, *_ in lines)
    axs[0].set_title(f"A   All test rows: {CURVES['all']['buyers']} buyers in {CURVES['all']['rows']:,} rows",
                     loc="left", fontweight="bold", color=INK, pad=10, fontsize=10)
    axs[1].set_title(f"B   No earlier purchase: {100 * lo:.1f}% to {100 * hi:.1f}% of buyers in the top 1%",
                     loc="left", fontweight="bold", color=INK, pad=10, fontsize=10)
    axs[0].set_ylabel("Share of all buyers captured", color=MUTED)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], frameon=False, fontsize=8.6, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07),
               columnspacing=2.2, handlelength=2.6)
    save(fig, "figure3.png")


def figure4():
    """Kappa by code for the two leading methods, with the coders' agreement as a reference."""
    name = {"EV": "About home EV charging", "CODE": "Code and safety", "ROUTE": "Wiring route", "CAPACITY": "Electrical capacity",
            "SHARE": "Shares an existing circuit", "COST": "Cost", "OLDHOME": "Older home", "NOGARAGE": "Outdoor parking",
            "LOWPOWER": "Reduced-power workaround", "SHARED": "Shared or rented property"}
    sft, grpo = B["methods"]["sft"]["per_code"], B["methods"]["grpo"]["per_code"]
    codes = sorted(sft, key=lambda c: -sft[c]["pos"])
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    n = len(codes)
    for i, c in enumerate(codes):
        y = n - 1 - i
        ax.scatter([AGREE[c]], [y], s=58, marker="D", facecolor="white", edgecolor=GREY, linewidth=1.6, zorder=2)
        ax.scatter([grpo[c]["kappa"]], [y - 0.14], s=46, color=BLUE, edgecolor="white", linewidth=1.0, zorder=3)
        ax.scatter([sft[c]["kappa"]], [y + 0.14], s=60, color=NAVY, edgecolor="white", linewidth=1.2, zorder=4)
        ax.annotate(f"{sft[c]['kappa']:.2f}".replace("-", "−"), (1.06, y), va="center", ha="left", fontsize=8.6,
                    fontweight="bold", color=NAVY, annotation_clip=False)
        ax.annotate(f"{grpo[c]['kappa']:.2f}".replace("-", "−"), (1.15, y), va="center", ha="left", fontsize=8.6,
                    color=BLUE, annotation_clip=False)
    ax.annotate("SFT", (1.06, n - 0.3), va="center", ha="left", fontsize=7.6, color=MUTED, annotation_clip=False)
    ax.annotate("GRPO", (1.15, n - 0.3), va="center", ha="left", fontsize=7.6, color=MUTED, annotation_clip=False)
    rare = sum(sft[c]["pos"] > 23 for c in codes)
    ax.axhline(n - rare - 0.5, color="#c9ced4", lw=0.8, ls=(0, (3, 3)))
    ax.annotate("below: codes with 23 or fewer positive questions", (0.42, n - rare - 0.58), fontsize=7.6, color=MUTED,
                va="top")
    ax.set_yticks(range(n)); ax.set_yticklabels([f"{name[c]}  ({sft[c]['pos']})" for c in codes][::-1])
    ax.set_ylim(-0.7, n - 0.1); ax.set_xlim(-0.06, 1.03); ax.axvline(0, color=INK, lw=0.9, zorder=0)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.grid(axis="x", color="#ece9e3", lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel("Cohen's kappa against the consensus label on held-out questions (0 = chance); "
                  "in brackets, positive questions among 235", color=MUTED)
    for marker, kw, lab in (("o", dict(color=NAVY, s=60), "Supervised fine-tuning (SFT)"),
                            ("o", dict(color=BLUE, s=46), "GRPO, rubric reward"),
                            ("D", dict(facecolor="white", edgecolor=GREY, linewidth=1.6, s=58),
                             "Between the two coders (a reference, on its own sample)")):
        ax.scatter([], [], marker=marker, label=lab, **kw)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, columnspacing=1.6,
              handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("Relevance is coded almost as the coders do; the rare obstacles hardly at all", loc="left",
                 fontweight="bold", color=INK, pad=30, fontsize=10.5)
    save(fig, "figure4.png")


def figure5():
    """The author's codes for 100 questions: agreement by code, and the methods scored against both label sets."""
    H = B2["part3_human_coding"]
    av, codes, models = H["author_vs_consensus"], H["author_vs_consensus"]["by_code"], H["methods"]
    labels = {"EV": "EV relevance", "CODE": "Code and safety", "ROUTE": "Wiring route", "CAPACITY": "Capacity",
              "COST": "Cost", "SHARE": "Shared circuit", "OLDHOME": "Older home", "NOGARAGE": "Outdoor parking",
              "LOWPOWER": "Reduced power", "SHARED": "Shared property"}
    methods = {"grpo_rubric": ("GRPO · rubric", BLUE), "fine_tuned": ("Fine-tuned", NAVY),
               "arm_N_final": ("N · bounded heads", ORANGE), "arm_K_final": ("K · KL penalty", ORANGE),
               "arm_0_final": ("0 · rerun", ORANGE), "arm_R_final": ("R · refreshed", ORANGE)}

    def prepare(ax, ticks, label):
        ax.set_xticks(ticks, [f"{v:.1f}" for v in ticks]); ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(axis="both", length=0, labelcolor=MUTED); ax.set_xlabel(label, color=MUTED, labelpad=9)

    fig = plt.figure(figsize=(12.4, 6.65))
    fig.text(.035, .926, "Rubric GRPO and fine-tuning led under both label sets", fontsize=21, weight="bold", color=INK)
    lo, hi = av["macro_ci95"]
    fig.text(.035, .865, f"On {H['n_questions']} questions, the author and the two-model consensus agreed at "
             f"macro κ = {av['macro_kappa']:.3f} (95% CI {lo:.3f} to {hi:.3f}).", fontsize=11.7, color=MUTED)
    fig.add_artist(Line2D([.035, .97], [.822, .822], transform=fig.transFigure, color=GRID, linewidth=1.1))
    fig.text(.035, .754, "Where did the author and the coders agree?", fontsize=14, weight="bold", color=INK)
    fig.text(.035, .704, "Author-positive / observed questions beside each code.", fontsize=9.6, color=MUTED)
    fig.text(.535, .754, "How did the same answers score?", fontsize=14, weight="bold", color=INK)
    fig.text(.535, .704, "Final policies, sorted by their agreement with the consensus.", fontsize=9.6, color=MUTED)

    left = fig.add_axes([.222, .205, .246, .441])
    left.set_xlim(.455, 1.025); prepare(left, [.5, .6, .7, .8, .9, 1.], "Cohen's κ  ·  dot and 95% interval")
    order = sorted(codes, key=lambda c: -codes[c]["author_positive"])
    left.set_ylim(-.6, len(order) - .4); left.set_yticks([])
    left.axvline(H["reliability_threshold"], color=MUTED, linewidth=1, dashes=(3, 4))
    for y, c in zip(reversed(range(len(order))), order):
        r = codes[c]; clo, chi = r["ci95"]
        left.plot([clo, chi], [y, y], color=GREY, lw=2.5, solid_capstyle="round")
        left.plot(r["kappa"], y, "o", color=MUTED, markersize=5.5)
        left.text(-.76, y, labels[c], transform=left.get_yaxis_transform(), va="center", ha="left", fontsize=10.1,
                  color=INK)
        left.text(-.047, y, f"{r['author_positive']} / {r['n']}", transform=left.get_yaxis_transform(), ha="right",
                  va="center", color=MUTED, fontsize=9.4)

    right = fig.add_axes([.669, .206, .173, .437])
    right.set_xlim(-.022, .374); prepare(right, [0, .1, .2, .3], "Macro κ on the 100 questions")
    right.axvline(0, color=GREY, linewidth=.9); right.set_yticks([]); right.set_ylim(-.6, 5.6)
    rank = sorted(methods, key=lambda k: -models[k]["macro_kappa_vs_consensus_same_questions"])
    t = right.get_yaxis_transform()
    for x, lab in ((1.16, "Consensus"), (1.53, "Author")):
        right.text(x, 5.85, lab, transform=t, ha="center", color=MUTED, weight="bold", fontsize=9.5)
    for y, k in zip(range(5, -1, -1), rank):
        lab, col = methods[k]
        cons, auth = models[k]["macro_kappa_vs_consensus_same_questions"], models[k]["macro_kappa_vs_author"]
        right.plot([cons, auth], [y + .08, y - .08], color=col, lw=1.5)
        right.plot(cons, y + .08, "D", markersize=5.4, mfc="white", mec=col, mew=1.4)
        right.plot(auth, y - .08, "o", markersize=6.2, mfc=col, mec="white", mew=.65)
        right.text(-.77, y, lab, transform=t, va="center", fontsize=10.1, color=INK)
        right.text(1.16, y, f"{cons:.3f}".replace("-", "−"), transform=t, va="center", ha="center", fontsize=9.7,
                   color=MUTED)
        right.text(1.53, y, f"{auth:.3f}".replace("-", "−"), transform=t, va="center", ha="center", fontsize=9.7,
                   weight="bold", color=INK)
    fig.text(.035, .074, f"Dashed line: reliability line set in advance ({H['reliability_threshold']:.2f}). "
             "Shared property: one positive.", color=MUTED, fontsize=9.2)
    fig.text(.535, .074, "◇ against the consensus    ● against the author    ·    0 and R swap places.", color=MUTED,
             fontsize=9.2)
    save(fig, "figure5.png", dpi=200)


def figure6():
    """For each fold's collapsed answer: how often each scorer prefers it to the fine-tuned model's answer."""
    rows = DIAG["collapsed_answers"]; folds = sorted(rows, key=int)
    fig, ax = plt.subplots(figsize=(9.6, 4.7))
    fig.subplots_adjust(left=.22, right=.945, bottom=.28, top=.73)
    fig.text(.05, .92, "The learned reward favored the repeated answer in every fold", fontsize=17, weight="bold",
             color=INK)
    fig.text(.05, .845, "How often did each scorer prefer the policy's most common answer to the fine-tuned model's "
             "answer?", fontsize=10.5, color=MUTED)
    labels = []
    for i, f in enumerate(folds):
        r = rows[f]; y = len(folds) - i - 1
        labels.append(f"Fold {int(f) + 1}     n = {r['questions_where_fine_tuned_answer_differs']}")
        ru, rm = r["rubric_prefers_collapsed_answer"], r["reward_model_prefers_collapsed_answer"]
        ax.plot([ru, rm], [y, y], lw=2, color="#d9dddf", zorder=1)
        ax.scatter(ru, y, marker="D", s=57, facecolor="white", edgecolor=MUTED, zorder=2)
        ax.scatter(rm, y, s=72, color=ORANGE, edgecolor="white", zorder=2)
        for x, ha, dx in ((ru, "left", 9), (rm, "right", -9)):
            ax.annotate(f"{x:.1%}", (x, y), (dx, 5), textcoords="offset points", ha=ha, va="bottom", fontsize=9,
                        color=INK)
    ax.set_yticks(range(len(folds)), labels[::-1], color=INK)
    ax.set_xlim(-.018, 1.018); ax.set_ylim(-.45, len(folds) - .35); ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=6, labelsize=10); ax.set_axisbelow(True); ax.grid(axis="x", color="#eaedef", lw=.8)
    for s in ax.spines.values():
        s.set_visible(False)
    legend = [Line2D([], [], ls="", marker="D", markerfacecolor="white", markeredgecolor=MUTED, label="Rubric (labels)"),
              Line2D([], [], ls="", marker="o", color=ORANGE, label="Learned reward model")]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.045, .78), frameon=False, ncol=2, handlelength=1,
               columnspacing=2, fontsize=10)
    fig.text(.05, .115, "n: held-out questions on which the two answers differ. A tie counts in n only.", color=MUTED,
             fontsize=9)
    fig.text(.05, .065, "Round 1 outputs, no training. In fold 4 the policy gave two answers; the more common one is "
             "used.", color=MUTED, fontsize=9)
    save(fig, "figure6.png")


def figure7():
    """Round 2: the training check after each epoch, and the distinct held-out answers at the end, by arm and fold."""
    arm_labels = {"0": "Unchanged reward", "N": "Bounded heads", "K": "KL penalty", "R": "Bounded + refreshed"}
    arms, folds = B2["arms"], [str(f) for f in B2["folds"]]
    recs = [arms[a]["check"]["per_fold"][k] for a in arm_labels for k in folds]
    flagged = sum(r["flag_epoch"] is not None for r in recs)
    early = sum(r["flag_epoch"] == 1 for r in recs)
    single = sum(r["held_out_distinct_answers"] == 1 for r in recs)
    double = sum(r["held_out_distinct_answers"] == 2 for r in recs)
    false = sum(a["check"]["false_alarms"] for a in arms.values())
    fig = plt.figure(figsize=(11, 5.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 11), ylim=(0, 5.4)); ax.axis("off")

    def label(x, y, text, size=11, color=INK, weight="normal", ha="left"):
        ax.text(x, y, text, color=color, fontsize=size, fontweight=weight, ha=ha, va="center")

    head = f"All {flagged} runs triggered the training check" if flagged == len(recs) else \
        f"{flagged} of {len(recs)} runs triggered the training check"
    label(0.17, 5.05, head, 22, weight="bold")
    label(0.18, 4.64, f"{early} first flags after epoch 1. At the end of training, {single} runs gave one answer to every "
          f"held-out question and {double} gave two.", 12)
    first_x, width, offsets, end = 2.42, 1.70, (0.19, 0.49, 0.79), 1.25
    label(0.18, 3.85, "Learned-reward arm", 11, weight="bold")
    for j, f in enumerate(folds):
        lx = first_x + j * width
        label(lx + 0.72, 4.06, f"Fold {int(f) + 1}", 12, weight="bold", ha="center")
        for e, off in enumerate(offsets, 1):
            label(lx + off, 3.73, f"E{e}", 9.7, MUTED, ha="center")
        label(lx + end, 3.73, "End", 9.7, MUTED, ha="center")
        if j:
            ax.plot([lx - 0.11] * 2, [1.77, 4.21], color=RULE, lw=0.8)
    xs = (0.15, 10.84)
    ax.plot(xs, [3.51] * 2, color=GREY, lw=1)
    for i, (arm, name) in enumerate(arm_labels.items()):
        y = 3.27 - 0.48 * i
        label(0.18, y, arm, 11.5, weight="bold"); label(0.48, y, name, 11)
        for j, f in enumerate(folds):
            r = arms[arm]["check"]["per_fold"][f]; lx = first_x + j * width
            for e in r["by_epoch"]:
                on = e["flag"]
                ax.scatter(lx + offsets[e["epoch"] - 1], y, s=78, marker="o", facecolors=ORANGE if on else "white",
                           edgecolors=ORANGE if on else MUTED, linewidths=1.1)
            alarm = r["flag_epoch"] is not None and abs(r["macro_kappa"] - r["macro_kappa_fine_tuned"]) <= 0.05
            label(lx + end, y, f"{r['held_out_distinct_answers']}" + ("*" if alarm else ""), 13, weight="bold", ha="center")
        ax.plot(xs, [y - 0.24] * 2, color=RULE, lw=0.8)
    ax.scatter(0.25, 1.24, s=75, facecolors=ORANGE, edgecolors=ORANGE); label(0.41, 1.24, "Flag", 11)
    ax.scatter(1.23, 1.24, s=75, facecolors="white", edgecolors=MUTED); label(1.39, 1.24, "Clear", 11)
    label(2.36, 1.24, "E1–E3   training epochs", 11)
    label(5.40, 1.24, "End   distinct answers on the fold's held-out questions", 11, weight="bold")
    label(0.18, 0.83, "Flag: fewer than 3 distinct answers to the training questions, or a mean rubric reward on them "
          "more than 0.05 below the fine-tuned model's.", 10, MUTED)
    label(0.18, 0.52, f"*  {false} false alarm by the plan's definition (the fold's final macro κ within 0.05 of "
          "supervised fine-tuning).", 10, MUTED)
    label(0.18, 0.24, "Every run continued to the last epoch; the flag was recorded, not acted on.", 10, MUTED)
    fig.savefig(OUT / "figure7.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (figure1, figure2, figure3, figure4, figure5, figure6, figure7):
        draw()
    print("saved figures 1 to 7 in", OUT)
