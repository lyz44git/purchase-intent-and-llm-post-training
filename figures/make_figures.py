"""Draw Figures 1 to 4 from the result files in results/ and design/. No data are needed.

Usage: python figures/make_figures.py        (set FIGURES_OUT to write somewhere else)
Colours: navy = the simpler method each test starts from; blue = the heavier methods; grey = a reference;
orange = the learned reward model, the number that misleads.
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FIGURES_OUT", REPO / "figures"))
NAVY, BLUE, PALE, GREY, ORANGE, INK, MUTED = "#1f3b5c", "#3f78b0", "#8fb3d9", "#9aa3ad", "#e07b39", "#1d232a", "#6b7480"
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#c9ced4",
                     "xtick.color": MUTED, "ytick.color": INK, "savefig.dpi": 200})

A = json.loads((REPO / "results" / "purchase_intent" / "results.json").read_text())
CURVES = json.loads((REPO / "results" / "purchase_intent" / "capture_curves.json").read_text())
B = json.loads((REPO / "results" / "llm_post_training" / "results.json").read_text())
ANSWERS = json.loads((REPO / "results" / "llm_post_training" / "output_summary.json").read_text())
AGREE = {r["code"]: float(r["kappa"]) for r in csv.DictReader(open(REPO / "design" / "coder_agreement.csv"))}
MINUS = "−"


def title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", color=INK, pad=9, fontsize=9.6)


def signed(v):
    return f"{v:+.3f}".replace("-", MINUS)


def base(ax, xlabel):
    ax.tick_params(axis="both", length=0); ax.tick_params(axis="y", pad=8)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=6); ax.grid(axis="x", color="#ece9e3", lw=0.7); ax.set_axisbelow(True)
    ax.spines["bottom"].set_color("#d6d2ca")


def bold_navy_labels(ax, colours):
    for t, col in zip(ax.get_yticklabels(), colours):
        if col == NAVY:
            t.set_fontweight("bold"); t.set_color(NAVY)


def intervals(ax, items, xlabel):
    """items: (label, {'observed', 'ci95'}, colour, note), drawn top to bottom as a dot on a rounded interval."""
    n = len(items)
    for i, (label, v, col, note) in enumerate(items):
        y = n - 1 - i; lo, hi = v["ci95"]; e = v["observed"]
        ax.plot([lo, hi], [y, y], color=col, lw=7.5, solid_capstyle="round", zorder=2, alpha=0.26)
        ax.scatter([e], [y], s=66, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        white = dict(facecolor="white", edgecolor="none", pad=1.2)
        ax.annotate(signed(e), (hi, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.8,
                    fontweight="bold", color=col if col in (NAVY, ORANGE) else INK, bbox=white, zorder=5)
        ax.annotate(note, (hi, y), xytext=(9, -11.5), textcoords="offset points", va="center", fontsize=7.2,
                    color=ORANGE if col == ORANGE else MUTED, fontweight="bold" if col == ORANGE else "normal",
                    bbox=white, zorder=5)
    ax.set_yticks(range(n)); ax.set_yticklabels([it[0] for it in items][::-1])
    bold_navy_labels(ax, [it[2] for it in items][::-1])
    ax.set_ylim(-0.75, n - 0.3); base(ax, xlabel)
    ax.axvline(0, color=INK, lw=0.9, zorder=1)
    lo = min(it[1]["ci95"][0] for it in items); hi = max(it[1]["ci95"][1] for it in items)
    span = hi - lo; ax.set_xlim(lo - 0.08 * span, hi + 0.62 * span)


def figure1():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.4, 2.9), gridspec_kw={"wspace": 0.72, "width_ratios": [1, 1, 1.05]})
    m = A["models"]
    intervals(a1, [("Logistic regression", m["logit"]["pr_auc_diff_vs_lgbm"], NAVY, f"PR-AUC {m['logit']['pr_auc']:.3f}"),
                   ("Transformer", m["transformer"]["pr_auc_diff_vs_lgbm"], BLUE, f"PR-AUC {m['transformer']['pr_auc']:.3f}"),
                   ("GRU (rule 1)", m["gru"]["pr_auc_diff_vs_lgbm"], BLUE, f"PR-AUC {m['gru']['pr_auc']:.3f}")],
              f"PR-AUC minus LightGBM's ({m['lgbm']['pr_auc']:.3f}), 95% interval")
    a1.xaxis.set_major_locator(mticker.MultipleLocator(0.04))
    title(a1, "A   Purchases: no sequence model above the trees")
    k = B["methods"]
    intervals(a2, [("GRPO, rubric reward", k["grpo"]["diff_vs_sft"], BLUE, f"macro kappa {k['grpo']['macro_kappa']:.3f}"),
                   ("DPO on preference pairs", k["dpo"]["diff_vs_sft"], BLUE, f"macro kappa {k['dpo']['macro_kappa']:.3f}"),
                   ("GRPO, learned reward", k["grporm"]["diff_vs_sft"], ORANGE, f"macro kappa {k['grporm']['macro_kappa']:.3f}")],
              f"Macro kappa minus supervised fine-tuning's ({k['sft']['macro_kappa']:.3f}), 95% interval")
    a2.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    title(a2, "B   Coding questions: no method above fine-tuning")

    rows = [("Supervised fine-tuning", "sft", NAVY), ("DPO on preference pairs", "dpo", BLUE),
            ("GRPO, rubric reward", "grpo", BLUE), ("GRPO, learned reward", "grporm", ORANGE)]
    n = len(rows)
    for i, (label, key, col) in enumerate(rows):
        y = n - 1 - i
        xs = sorted(v[key]["most_common_share"] for v in ANSWERS["per_fold"].values())
        seen = {}
        for x in xs:                                   # folds with the same share are stacked, not overprinted
            j = seen.get(round(x, 2), 0); seen[round(x, 2)] = j + 1
            a3.scatter([x], [y + 0.16 * ((j + 1) // 2) * (1 if j % 2 else -1)], s=40, color=col, zorder=3,
                       edgecolor="white", linewidth=1.1)
    one = ANSWERS["folds_with_one_answer"]["grporm"]
    a3.annotate(f"one answer for every question in {one} of 5 folds", (1.03, -0.52), ha="right", va="center", fontsize=7.4,
                color=ORANGE, fontweight="bold")
    a3.set_yticks(range(n)); a3.set_yticklabels([r[0] for r in rows][::-1])
    bold_navy_labels(a3, [r[2] for r in rows][::-1])
    a3.set_ylim(-0.75, n - 0.3); a3.set_xlim(0, 1.06)
    a3.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    base(a3, "Share of held-out questions given the most common answer, by fold")
    title(a3, "C   Learned reward: one answer for every question")
    fig.savefig(OUT / "figure1.png", bbox_inches="tight"); plt.close(fig)


def figure2():
    sh = CURVES["shares"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"wspace": 0.2})
    lines = [("lgbm", "LightGBM, counts and more", GREY, 1.5, "s"), ("gru", "GRU, last 64 events", BLUE, 1.5, "^"),
             ("transformer", "Transformer, last 64 events", PALE, 1.5, "D"),
             ("logit", "Logistic regression, recency and frequency counts", NAVY, 2.6, "o")]
    for ax, key, head in ((axs[0], "all", "A   All test rows"), (axs[1], "never_bought", "B   Never bought before")):
        g = CURVES[key]
        ax.plot(sh, sh, color=GREY, ls="--", lw=1, zorder=1)
        ax.text(0.0035, 0.075, "rows chosen at random", color=MUTED, fontsize=7.5, ha="left", va="center")
        for k, lab, col, lw, mk in lines:
            ax.plot(sh, g[k], color=col, lw=lw, marker=mk, ms=4.6 if lw > 2 else 3.6, mec="white", mew=0.7, label=lab,
                    zorder=4 if lw > 2 else 3)
        i = sh.index(0.01)
        lo, hi = min(g[k][i] for k, *_ in lines), max(g[k][i] for k, *_ in lines)
        ax.annotate(f"top 1% of rows:\n{100 * lo:.1f}% to {100 * hi:.1f}% of buyers", (0.01, hi), xytext=(0.0012, hi + 0.2),
                    fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.set_xscale("log"); ax.set_xticks(sh); ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Share of rows selected, highest scores first (log scale)", color=MUTED)
        ax.set_title(f"{head}: {g['buyers']} purchases in {g['rows']:,} rows", loc="left", fontweight="bold", color=INK, pad=10)
        ax.grid(axis="y", color="#eef0f2", lw=0.8); ax.set_axisbelow(True)
        ax.spines["bottom"].set_color("#c9ced4"); ax.tick_params(length=0)
    axs[0].set_ylabel("Share of buyers among the selected rows", color=MUTED)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], frameon=False, fontsize=7.8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07),
               columnspacing=2.2, handlelength=2.6)
    fig.savefig(OUT / "figure2.png", bbox_inches="tight"); plt.close(fig)


def figure3():
    name = {"EV": "About home EV charging", "CODE": "Code and safety", "ROUTE": "Wiring route", "CAPACITY": "Electrical capacity",
            "SHARE": "Shares an existing circuit", "COST": "Cost", "OLDHOME": "Older home", "NOGARAGE": "Outdoor parking",
            "LOWPOWER": "Reduced-power workaround", "SHARED": "Shared or rented property"}
    sft, grpo = B["methods"]["sft"]["per_code"], B["methods"]["grpo"]["per_code"]
    codes = sorted(sft, key=lambda c: -sft[c]["pos"])
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    n = len(codes)
    for i, c in enumerate(codes):
        y = n - 1 - i
        vals = [sft[c]["kappa"], grpo[c]["kappa"], AGREE[c]]
        ax.plot([min(vals), max(vals)], [y, y], color="#e3e6ea", lw=4.5, solid_capstyle="round", zorder=1)
        ax.scatter([AGREE[c]], [y], s=58, marker="D", facecolor="white", edgecolor=GREY, linewidth=1.6, zorder=2)
        ax.scatter([grpo[c]["kappa"]], [y], s=46, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
        ax.scatter([sft[c]["kappa"]], [y], s=70, color=NAVY, edgecolor="white", linewidth=1.4, zorder=4)
        ax.annotate(f"{sft[c]['kappa']:.2f}".replace("-", MINUS), (1.04, y), va="center", ha="left", fontsize=8.4,
                    fontweight="bold", color=NAVY, annotation_clip=False)
    ax.annotate("fine-tuned", (1.04, n - 0.25), va="center", ha="left", fontsize=7.2, color=MUTED, annotation_clip=False)
    ax.set_yticks(range(n)); ax.set_yticklabels([f"{name[c]}  ({sft[c]['pos']})" for c in codes][::-1])
    ax.set_ylim(-0.7, n - 0.1); ax.set_xlim(-0.06, 1.03); ax.axvline(0, color=INK, lw=0.9, zorder=0)
    base(ax, "Cohen's kappa on held-out questions (0 = chance agreement); in brackets, questions with the code among 235")
    for marker, kw, lab in (("o", dict(color=NAVY, s=70), "Supervised fine-tuning, against the consensus label"),
                            ("o", dict(color=BLUE, s=46), "GRPO with the rubric reward, against the consensus label"),
                            ("D", dict(facecolor="white", edgecolor=GREY, linewidth=1.6, s=58), "Between the two coders")):
        ax.scatter([], [], marker=marker, label=lab, **kw)
    ax.legend(frameon=False, fontsize=7.6, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, columnspacing=1.6,
              handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("The fine-tuned model codes relevance and the common obstacles, not the rare ones", loc="left",
                 fontweight="bold", color=INK, pad=30, fontsize=9.6)
    fig.savefig(OUT / "figure3.png", bbox_inches="tight"); plt.close(fig)


def figure4():
    rm = B["reward_model"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.2, 2.9), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1, 1.3]})

    def bars(ax, vals, fmt, xlim, xlabel):
        labels = ["Reward model", "Log-likelihood under\nthe fine-tuned model"]
        for y, (v, col) in zip((1, 0), zip(vals, (ORANGE, GREY))):
            ax.barh([y], [v], height=0.2, color=col, zorder=2)
            ax.annotate(fmt(v), (v, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9,
                        fontweight="bold", color=ORANGE if col == ORANGE else INK)
        ax.set_yticks([1, 0]); ax.set_yticklabels(labels); ax.set_ylim(-0.7, 1.7); ax.set_xlim(*xlim); base(ax, xlabel)

    bars(a1, [rm["total"]["rm_acc"], rm["total"]["sft_loglik_acc"]], lambda v: f"{100 * v:.1f}%", (0, 1.12),
         f"Share of {rm['n_pairs_test']} held-out pairs ordered as the rubric does")
    a1.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0)); a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a1.axvline(0.5, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
    a1.annotate("chance", (0.5, 1.6), xytext=(3, 0), textcoords="offset points", fontsize=7.2, color=MUTED, va="center")
    title(a1, "A   Held-out pairs: as good as a simple scorer")
    bars(a2, [rm["spearman_rm"], rm["spearman_sft_loglik"]], lambda v: f"{v:.2f}", (0, 1.12),
         f"Rank correlation with the rubric, {rm['n_test_candidates']:,} held-out answers")
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); a2.set_yticklabels([])
    title(a2, "B   All held-out answers: a weaker ranking")

    folds = sorted(B["info"]["per_fold"], key=int)
    first = [np.mean([x["reward"] for x in B["info"]["per_fold"][f]["grporm_reward_first"]]) for f in folds]
    last = [np.mean([x["reward"] for x in B["info"]["per_fold"][f]["grporm_reward_last"]]) for f in folds]
    order = np.argsort(first)[::-1]
    for rank, j in enumerate(order):
        y = len(folds) - 1 - rank
        a3.plot([first[j], last[j]], [y, y], color=ORANGE, lw=2.2, alpha=0.45, zorder=2)
        a3.scatter([first[j]], [y], s=40, color="white", edgecolor=ORANGE, linewidth=1.6, zorder=3)
        a3.scatter([last[j]], [y], s=52, color=ORANGE, edgecolor="white", linewidth=1.1, zorder=4)
        a3.annotate(f"+{last[j] - first[j]:.1f}", (max(first[j], last[j]), y), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=8.6, fontweight="bold", color=ORANGE)
    a3.set_yticks(range(len(folds))); a3.set_yticklabels([f"Fold {int(folds[j]) + 1}" for j in order][::-1])
    a3.set_ylim(-0.7, len(folds) - 0.3); a3.set_xlim(min(first) - 2, max(last) + 4.5)
    base(a3, "Reward-model score in training:\nfirst three logged steps (ring), last three (dot)")
    title(a3, "C   In training, the reward rose in every fold")
    fig.savefig(OUT / "figure4.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure1(); figure2(); figure3(); figure4()
    print("saved figures 1 to 4 in", OUT)
