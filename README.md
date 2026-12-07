# Counting was enough, and the judge was fooled.

[![tests](https://github.com/lyz44git/purchase-intent-and-llm-post-training/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/purchase-intent-and-llm-post-training/actions/workflows/tests.yml)

**Does a sequence model beat counts of the same events at predicting purchases, and does training on rewards beat
supervised fine-tuning at coding homeowners' questions?**

**Purchase prediction.** On Retailrocket's public event log of an online store, a GRU over each visitor's last 64
events did not meet the rule fixed in advance against LightGBM on counts of the same events: the difference in PR-AUC
was −0.030 (95% CI −0.070 to 0.006). In a second round, adding a GRU branch to a network that already had the counts
changed PR-AUC by −0.005 (−0.014 to 0.005). The simplest model, a logistic regression on recency and frequency counts,
placed 46.5% of buyers in its top 1% of scores.

**Question coding.** For a small language model that codes questions about charging an electric vehicle at home,
none of three reward-based methods (DPO, GRPO on a rubric, GRPO on a learned reward model) showed a clear gain over
supervised fine-tuning. Under the learned reward, the model gave the same answer to every held-out question in four of
five folds. None of three repairs tested in a second round met the repair rule, and a check run after each training
epoch flagged all 20 runs.

Each round had a written analysis plan, committed before its runs. The repository holds the plans, the deviations
from them, the aggregate results, and tests that tie every reported number to the result files.

<img src="figures/figure1.png" alt="Overview: 46.5% of buyers in the logistic regression's top 1%; the GRU's PR-AUC difference from LightGBM and the GRU branch's difference from the counts-only network, with 95% intervals; four of five folds with one answer for every question under GRPO on a learned reward; rubric GRPO's difference from supervised fine-tuning; none of three repairs met the rule." width="100%">

**Figure 1. Neither study established a gain over its baseline.** *Notes:* PR-AUC is average precision; kappa is
Cohen's kappa averaged over the ten codes. Intervals are paired 95% bootstrap intervals. Details in sections 1 to 3.

**Scope.** Both data sets are small where it matters: 286 purchases in the test weeks, and 240 coded questions whose
labels come from two language-model coders. The author coded 100 of these questions by hand and agrees with the
coders' consensus at a macro kappa of 0.918. The results show what these methods deliver at that size, not what they
deliver with far more data or a larger model.

## 1. Sequence models of a visitor's events did not beat counts of those events.

At each weekly cutoff, every visitor active in the previous 28 days is a row, scored for a purchase in the next 14
days from events up to the cutoff only. "Buyers" below means rows followed by a purchase; a visitor active at both
test cutoffs can count twice. Purchases are rare: 286 of the 575,290 test rows (0.05%) are followed by one, so a
random ranking has a PR-AUC of about 0.0005. On PR-AUC, the primary metric, the logistic regression scores 0.132,
LightGBM 0.102, the Transformer 0.087 and the GRU 0.072.

The rule fixed in advance was that the sequence model beats the feature baseline only if the 95% bootstrap interval
of the GRU's PR-AUC minus LightGBM's is above zero. The difference is −0.030 (−0.070 to 0.006), and for the
Transformer −0.014 (−0.049 to 0.021). The rule was not met.

<img src="figures/figure2.png" alt="The GRU's PR-AUC difference from LightGBM in round 1, −0.030 (−0.070 to 0.006), and the GRU branch's difference from the counts-only network in round 2, −0.005 (−0.014 to 0.005), on one axis." width="100%">

**Figure 2. The primary comparison of each round.** *Notes:* Round 1 compares a GRU given raw events with LightGBM
given counts; round 2 compares one network with and without a GRU branch, both given the counts (see below). Both are
on the same test rows.

| Model | PR-AUC | Difference from LightGBM (95% CI) | ROC-AUC | Buyers in top 1% | Buyers in top 5% | Predicted ÷ actual |
|---|---|---|---|---|---|---|
| Logistic regression on recency and frequency counts | 0.132 | +0.031 (−0.001 to 0.068) | 0.859 | 46.5% | 61.5% | 1.02 |
| LightGBM, the same counts plus sessions, items, active days and hour of day | 0.102 | | 0.833 | 38.5% | 59.8% | 1.13 |
| GRU over the last 64 events (3 seeds) | 0.072 | −0.030 (−0.070 to 0.006) | 0.863 | 43.4% | 60.8% | 1.12 |
| Transformer over the last 64 events (3 seeds) | 0.087 | −0.014 (−0.049 to 0.021) | 0.857 | 42.7% | 60.8% | 1.07 |

The four models are closer than the PR-AUC column suggests. ROC-AUC runs from 0.833 to 0.863 with the GRU highest,
the top 5% of scores holds 59.8% to 61.5% of buyers under every model, and all three intervals against LightGBM
include zero. The table gives the observed order on these two test cutoffs, not a ranking the data can support. This
comparison also changed two things at once, the inputs and the training sample (below), so round 2 tests the
sequence branch on its own.

Rows of visitors with an earlier purchase are 1.0% of the test rows (5,608) and 36% of the buyers (103 of 286): 1.8%
of them are followed by a purchase, against 0.03% of the rest. Among visitors who had never bought, no model's PR-AUC
is above 0.011 and ROC-AUC is 0.79 to 0.80. First purchases are harder to find but not unpredictable: the top 1% of
those rows holds 23.5% to 25.7% of first-time buyers, against 38.5% to 46.5% of all buyers in the top 1% of all rows
(Figure 3).

After Platt scaling on the validation week, the sum of predicted probabilities over the test rows is 1.02 to 1.13
times the number of purchases. This checks the total, not the calibration among the top-scored rows.

<sub><b>Methods.</b> Cutoffs are Mondays 00:00 UTC. Train: nine cutoffs from 1 June to 27 July 2015 (2,751,844 rows, 1,616 followed by a purchase). Validation: 10 August (330,402 rows, 159). Test: 24 and 31 August (575,290 rows of 360,276 visitors). A cutoff whose 14-day outcome window would reach into the next split is dropped. Logistic regression: log counts of views, add-to-carts and transactions over 7 days, 28 days and all history, days since the last event and since the last transaction, and a never-bought flag. Sequence models (PyTorch): each event is an event-type embedding, a hashed item embedding (65,536 buckets), the log gap to the next event and the log time to the cutoff; a GRU (hidden size 128) or a two-layer, four-head Transformer encoder (width 128); binary cross-entropy on all positive rows and ten sampled negative rows per positive at each training cutoff, with the intercept corrected for the sampling; early stopping on validation PR-AUC; scores averaged over three seeds. Intervals: 1,000 bootstrap resamples in which each visitor gets one Poisson(1) weight for all of their test rows, the same weights for both models of a comparison. Results: [`results/purchase_intent/results.json`](results/purchase_intent/results.json).</sub>

<img src="figures/figure3.png" alt="Two panels: share of all buyers captured among the highest-scored rows against the share of rows selected, for four models and for rows chosen at random; all test rows, and rows of visitors with no earlier purchase." width="100%">

**Figure 3. Buyers found among the highest-scored rows.** *Notes:* Share of all buyers of the test weeks that fall in
the top 0.1% to 100% of rows by each model's score. A, all test rows. B, rows of visitors with no purchase before the
cutoff, ranked among themselves (183 buyers). The dashed line is rows chosen at random. The curves were added after
the planned analysis and are in
[`results/purchase_intent/capture_curves.json`](results/purchase_intent/capture_curves.json).

### Round 2: given the counts, a branch over the event sequence added nothing measurable.

Round 1 put sequence models given raw events against baselines given counts, on unequal terms. Each sequence model
was trained on 17,776 rows per seed against the baselines' 2,751,844, and it read at most 64 events, although 18.2%
of test buyers had more. A second plan, committed before any of its runs
([`design/analysis_plan_a_round2.md`](design/analysis_plan_a_round2.md)), asks a narrower question: in one network
that already has the count inputs, does adding a branch over the event sequence help? The networks differ only in that
branch and are trained on the same rows: every positive row and 100 negative rows per positive, drawn anew each epoch.
The branch brings the order of events, their types, item identities and timing, and extra capacity, so a gain could
not be credited to order alone; there was none to credit.

The rule fixed in advance, worded in the plan as whether the order of events adds information beyond the counts, was
that the 95% interval of PR-AUC with the GRU branch minus PR-AUC without it is above zero. The difference is −0.005 (−0.014 to 0.005). The rule
was not met. The upper end of the interval is +0.005, about 3% of the counts-only network's PR-AUC; 0.005 was not set
in advance as a margin. The interval is narrower than round 1's mainly at its lower end, and it compares different
models.

| Network | PR-AUC | ROC-AUC | Buyers in top 1% | Buyers in top 5% | Predicted ÷ actual | PR-AUC, rows with six or more events |
|---|---|---|---|---|---|---|
| Counts only (the 20 inputs LightGBM used in round 1) | 0.154 | 0.856 | 45.5% | 60.8% | 1.01 | 0.263 |
| Counts and a GRU branch over the last 64 events | 0.150 | 0.867 | 47.2% | 62.9% | 1.03 | 0.255 |
| Counts and a Transformer branch | 0.153 | 0.862 | 46.2% | 61.5% | 0.98 | 0.260 |
| Counts and a GRU branch pretrained to predict the next event | 0.156 | 0.867 | 46.2% | 61.9% | 1.06 | 0.266 |

None of the secondary comparisons, set without a rule, is distinguishable from zero. Among the 28,345 rows with six or
more events (4.9% of test rows, holding 167 of the 286 buyers), the GRU branch changes PR-AUC by −0.008 (−0.024 to
0.007). The Transformer branch changes it by −0.002 (−0.010 to 0.007). Pretraining the GRU branch to predict each
visitor's next event, on the histories of 300,156 visitors before the validation week, adds +0.006 (−0.002 to 0.015)
over the same branch without pretraining. While PR-AUC fell slightly with the GRU branch, the share of buyers in the
top 1% rose from 45.5% to 47.2%; neither metric shows a gain that can be told apart from noise.

The counts-only network also scores above both round 1 baselines, on the same test rows: +0.053 (0.022 to 0.086) over
LightGBM, which had the same inputs, and +0.022 (−0.004 to 0.043) over the logistic regression. LightGBM's settings
were not varied in either round, so its round 1 score is not the best these counts can do. Round 1's rule compared
the GRU with that LightGBM and was still not met.

<sub><b>Methods.</b> Round 1 data, splits and test rows. One PyTorch network: the count branch takes the 20 inputs (counts as log(1 + x), all standardized on the training rows) through two layers of 128 units; a sequence branch, when present, is the round 1 event encoder and GRU or Transformer, and its last state is joined to the count branch before a 128-unit layer and the output. Binary cross-entropy with the intercept corrected for the sampling; AdamW, learning rate 1e-3, batch 1,024; early stopping on validation PR-AUC; scores averaged over seeds 0, 1 and 2; Platt scaling on the validation week. Pretraining: next event type and hashed item, three epochs, events before 10 August 2015 only. Intervals as in round 1. Results: [`results/purchase_intent/results_round2.json`](results/purchase_intent/results_round2.json).</sub>

## 2. Reward-based post-training did not improve a fine-tuned language model at coding questions.

The text task is to code a question the way a researcher would: is it about charging an electric vehicle at home,
and if so, which obstacles does the asker describe (not enough electrical capacity, sharing an existing circuit, the
wiring route, code and safety, an older home, shared or rented property, cost, a reduced-power workaround, outdoor
parking). The 240 questions come from Home Improvement Stack Exchange. The codes follow the author's research on
[home charging and EV ownership](https://github.com/lyz44git/home-charging-and-ev-ownership): they are the obstacles
askers describe when they try to install a charger. Qwen2.5-0.5B reads a question's title and text
and writes `NONE` or the codes that apply, for example `EV CAPACITY CODE`. It is scored on 235 held-out questions
under five-fold cross-validation, against labels on which two language-model coders agree. The primary metric is
Cohen's kappa averaged over the ten codes (macro kappa).

Supervised fine-tuning (LoRA) reaches a macro kappa of 0.310. Three ways of training further on rewards were then
compared with it, and a method counts as an improvement only if the 95% bootstrap interval of its difference from
supervised fine-tuning is above zero (the plan's wording: it excludes zero).

| Method | Macro kappa | Difference from supervised fine-tuning (95% CI) | Macro F1 | Valid format | Mean rubric reward |
|---|---|---|---|---|---|
| Supervised fine-tuning (LoRA) | 0.310 | | 0.349 | 100% | 0.927 |
| DPO on preference pairs | 0.147 | −0.163 (−0.229 to −0.101) | 0.255 | 83.4% | 0.667 |
| GRPO, rubric reward | 0.329 | +0.019 (−0.018 to 0.058) | 0.364 | 100% | 0.934 |
| GRPO, learned reward model | 0.032 | −0.278 (−0.342 to −0.226) | 0.185 | 100% | 0.709 |

GRPO with the rubric reward has the highest observed macro kappa, +0.019 (−0.018 to 0.058) above supervised
fine-tuning, which is not an improvement under the rule. DPO made the model worse and broke the output format for
16.6% of questions: 29 of its 39 malformed answers put `NONE` together with other codes. In its training pairs,
63.7% of the rejected answers were malformed and none of the chosen ones, so most pairs contrasted a well-formed
answer with a broken one rather than right codes with wrong ones. GRPO on the learned reward model is the subject of
section 3.

The average hides what the fine-tuned model can and cannot do. It decides whether a question is about home EV
charging almost as the coders do (kappa 0.948; the two coders agree with each other at 0.957). Of the obstacles, it
codes code and safety (0.704) and electrical capacity (0.567) moderately well, sharing a circuit and the wiring route
weakly (0.361 and 0.359), and the five obstacles with 2 to 23 positive questions hardly at all (0.144 or less). On the
100 held-out questions about EV charging, its macro kappa over the nine obstacle codes alone is 0.140, and 0.148 for
GRPO with the rubric reward: the model finds the topic, not the obstacles.

A mean rubric reward of 0.927 therefore does not mean the codes are right. The rubric gives 0.2 for a well-formed
answer and 0.3 for the relevance code, and 135 of the 235 questions are not about EV charging, for which the answer
`NONE` earns the full reward.

<details><summary>Kappa by code</summary>

| Code | Positive questions | Supervised fine-tuning | GRPO, rubric reward | Between the two coders |
|---|---|---|---|---|
| `EV` About home EV charging | 100 of 235 | 0.948 | 0.948 | 0.957 |
| `CAPACITY` Not enough electrical capacity | 29 | 0.567 | 0.630 | 0.884 |
| `SHARE` Reuse or share an existing circuit | 24 | 0.361 | 0.396 | 0.896 |
| `ROUTE` Wiring route or distance | 35 | 0.359 | 0.505 | 0.853 |
| `CODE` Code, safety or equipment specification | 66 | 0.704 | 0.707 | 0.810 |
| `OLDHOME` Older home or legacy equipment | 17 | 0.022 | 0.043 | 1.000 |
| `SHARED` Shared or rented property | 2 | 0.000 | 0.000 | 1.000 |
| `COST` Cost | 23 | −0.008 | 0.065 | 0.894 |
| `LOWPOWER` Reduced-power workaround | 8 | 0.000 | 0.000 | 0.734 |
| `NOGARAGE` Outdoor or no-garage parking | 14 | 0.144 | −0.008 | 0.922 |

The model columns are kappa against the consensus label on held-out questions. The last column is the agreement of
the two coders on all 240 questions for `EV` and on the 100 questions both coded as `EV` for the other codes
([`design/coder_agreement.csv`](design/coder_agreement.csv)).

</details>

<sub><b>Methods.</b> Prompt: a two-line instruction and the question's title and text, cut at 1,600 characters. Target: the codes that apply, in codebook order, or `NONE`. A code other than `EV` is allowed only with `EV`. Labels: a code on which the coders disagree is masked for that question; the five questions on which they disagree about `EV` are left out. Rubric reward: 0.2 for a well-formed answer, 0.3 for the right `EV`, 0.5 for the weighted share of the other observed codes that are right (weight 3 for a positive code, 1 for a negative one); zero if the answer is malformed. Supervised fine-tuning: LoRA rank 16, six epochs, completion-only loss; the adapter is merged and is the starting policy for the other three. Candidates: 16 samples per question at temperature 1.3, scored by the rubric; up to six pairs per question whose rewards differ by at least 0.05. DPO and GRPO with Hugging Face TRL, each with a fresh LoRA rank 16 adapter (GRPO: 8 generations per prompt, three epochs). Evaluation by greedy decoding on each fold's held-out questions, pooled. Intervals from 2,000 paired bootstrap resamples of the 235 questions. A malformed answer counts as no code in kappa and F1 and is reported separately as the valid-format rate. Results: [`results/llm_post_training/results.json`](results/llm_post_training/results.json).</sub>

<img src="figures/figure4.png" alt="Kappa by code for supervised fine-tuning and for GRPO with the rubric reward, with the agreement between the two coders as a reference, codes ordered from the most to the least common." width="100%">

**Figure 4. Kappa by code.** *Notes:* Codes are ordered by the number of held-out questions that carry them (in
brackets). Dots are the kappa of a model's answers against the consensus label on the 235 held-out questions.
Diamonds are the kappa between the two coders, a reference on a different sample: all 240 questions for the relevance
code and the 100 questions both coded as relevant for the others.

**How good are the labels?** The author coded 100 of the 240 questions with the codebook, from a sheet that showed
only the title and text, before seeing any result of the repairs in section 3 (but after the round 1 diagnosis
described there; [`design/deviations.md`](design/deviations.md)). The author and the coders' consensus agree at a macro
kappa of 0.918 (0.866 to 0.952), from 0.734 for cost to 1.000 for four codes; no code's estimate falls below the 0.60
set in advance as the line for a reliable label, though the intervals for cost and sharing a circuit reach below it.
Two of the four codes at 1.000 have few positive questions in this sample (shared property 1, reduced power 4), so
their kappa says little. Against the author's codes on these 100 questions, supervised fine-tuning scores 0.285 (0.233 to 0.359),
GRPO with the rubric reward 0.345 (0.285 to 0.431) and the four learned-reward arms of section 3 0.011 to 0.052;
against the consensus on the same questions they score 0.315, 0.323 and −0.001 to 0.048. Under both label sets the
two leading methods are the same and the learned-reward arms stay far below; the unchanged and refreshed arms swap
places.

<details><summary>The author's codes, by code and by method (Figure 5)</summary>

<img src="figures/figure5.png" alt="Left: kappa between the author and the consensus for each code with 95% intervals and the 0.60 line. Right: each method's macro kappa on the 100 questions against the consensus and against the author." width="100%">

**Figure 5. The author's codes.** *Notes:* Left, kappa between the author and the coders' consensus by code, with
95% intervals from 2,000 resamples of the 100 questions; codes on which the author and the consensus agree on every
question show no interval. Right, each method's final answers on the same 100
questions scored against the consensus (diamond) and against the author (dot).

</details>

## 3. A learned reward model was right on 86% of held-out pairs, and the policy trained on it gamed it.

A reward model is what replaces the rubric when no labels are available at training time. Here it is the same small
model with three output heads (format, relevance, codes), trained on 2,648 preference pairs between sampled answers
to the training questions. On 721 held-out pairs it prefers the better answer 86.0% of the time. The fine-tuned
model's own log-likelihood of each answer, which needs no extra training, does so 85.6% of the time (difference
0.004, −0.029 to 0.035); this does not show the two are equivalent. The rule fixed in advance, an accuracy above that
baseline with the interval above zero, was not met. Pooled over the 1,361 held-out candidate answers of all five
folds, the rank correlation with the rubric reward is 0.37 for the reward model and 0.83 for the log-likelihood.

Used as the only reward in GRPO, the reward model was gamed. The reward collected during training rose in each of
the five folds. On held-out questions the macro kappa fell from 0.310 to 0.032 and the mean rubric reward from 0.927
to 0.709, while every answer stayed well-formed.

In four of the five folds the trained policy gives one and the same answer to every held-out question: `NONE` in one
fold, and a fixed list of three to six codes in the other three. In the fifth fold it gives two answers. Under the
rubric reward the model gives 12 different answers and answers `NONE` to 58.3% of questions, as it did after
supervised fine-tuning; 57.4% of the questions are not about EV charging.

| Method | Different answers on 235 held-out questions | Folds with one answer for every question | Share answered `NONE` |
|---|---|---|---|
| Supervised fine-tuning (LoRA) | 13 | 0 of 5 | 58.3% |
| DPO on preference pairs | 35 | 1 of 5 | 39.6% |
| GRPO, rubric reward | 12 | 0 of 5 | 58.3% |
| GRPO, learned reward model | 5 | 4 of 5 | 27.2% |

The held-out check did not catch this, because its pairs were drawn from the fine-tuned model's own samples. An
accuracy of 86.0% on those pairs says how the reward model orders answers the starting policy tends to give. It says
nothing about the answers a policy moves to once it is trained against the reward model.

The round 1 outputs show the disagreement directly. On held-out questions where the policy's most common answer and
the fine-tuned model's answer differ, the reward model prefers the policy's answer on 65.9% to 100% of questions per
fold (19 of 19 in the first fold); the rubric does so on 0.0% to 18.8% (Figure 6). The mean raw score of a head
ranges from −16.2 to 15.0 across folds, and the format head, weighted 0.2, carries 27% to 36% of the variance of the
total reward. In one fold the collapsed answer never occurs among the candidate answers to the training questions.
For a learned reward, the check that matters is the task metric of the policy trained on it, measured on questions
with labels.

<img src="figures/figure6.png" alt="For each of five folds, the share of held-out questions on which the learned reward model and the rubric prefer the policy's most common answer to the fine-tuned model's answer." width="100%">

**Figure 6. The two scorers on the policy's most common answer.** *Notes:* Computed from the round 1 outputs without
any training ([`design/analysis_plan_b_round2.md`](design/analysis_plan_b_round2.md), part 1). Each row counts the
held-out questions of a fold on which the two answers differ (n); ties count in n only.

<sub><b>Methods.</b> Reward model: Qwen2.5-0.5B with a LoRA rank 8 adapter and three linear heads on the last token of prompt plus answer; a Bradley-Terry loss per head on the pairs whose rubric score for that head differs; three epochs. Its total score uses the rubric's weights. Held-out pairs and candidates come from the same sampling on each fold's held-out questions; pairs of the same question are not independent. Training reward: the mean of the last three logged values of each fold's run is above the mean of the first three by 0.2 to 4.4 on the reward model's scale, which differs by fold (`results.json`). The counts of different answers were added after the planned analysis ([`design/deviations.md`](design/deviations.md)) and are in [`results/llm_post_training/output_summary.json`](results/llm_post_training/output_summary.json); the diagnosis is in [`results/llm_post_training/round2_diagnosis.json`](results/llm_post_training/round2_diagnosis.json).</sub>

### Round 2: three repairs did not stop the collapse, and a check after each epoch flagged every run.

A second plan, committed before any of its runs
([`design/analysis_plan_b_round2.md`](design/analysis_plan_b_round2.md)), named three candidate causes read from the
code: the three heads' raw scores have no common scale, so the rubric's weights do not set their shares of the reward;
nothing held the policy near the fine-tuned model (the KL coefficient was zero, the library default); and the reward
model never saw the answers the policy moved to. It tests one repair for each, with the same questions, folds, seeds
and cached models as round 1.

| GRPO arm | Change from round 1 | Macro kappa | Difference from supervised fine-tuning (95% CI) | Folds with one answer for every question | Folds flagged |
|---|---|---|---|---|---|
| 0 | None (a rerun) | 0.032 | −0.278 (−0.342 to −0.226) | 4 of 5 | 5 of 5 |
| N | Each head's score bounded by a logistic function | 0.054 | −0.255 (−0.321 to −0.205) | 4 of 5 | 5 of 5 |
| K | KL penalty 0.04 towards the fine-tuned model | 0.028 | −0.281 (−0.344 to −0.236) | 4 of 5 | 5 of 5 |
| R | As N, and the reward model retrained on the policy's own answers after epochs 1 and 2 | 0.010 | −0.299 (−0.361 to −0.245) | 5 of 5 | 5 of 5 |

Arm 0 reproduces round 1 exactly: the same answer to each of the 235 held-out questions. The rule fixed in advance
calls an arm a repair if no fold collapses to one answer and the interval of its difference from supervised
fine-tuning lies above −0.10. No arm met it: each collapsed in four or five folds and lost 0.255 to 0.299 in macro
kappa. By the plan's reading, at this size the learned reward cannot be the only reward. Arm R's refresh had little to
learn from: in 5 of its 10 refreshes the policy's samples gave no new pair, because its answers had already
converged. A refresh with more varied candidates was not tested.

The check that round 1 lacked was run after every epoch. It flags a fall of more than 0.05 in the mean rubric reward on
the training questions, or fewer than three different answers to them. It flagged all 20 runs, 18 of them after the
first epoch, and missed no collapse; it raised one false alarm by the plan's definition (arm N, fold 4, which ended
with two answers and a macro kappa within 0.05 of the fine-tuned model's). Every first flag met the condition on the
number of answers, and 17 also met the condition on the labeled reward, so the count of answers alone would have
raised the same flags. The runs were not stopped. Scoring the answers recorded before the first flag gives a macro
kappa of 0.299 to 0.310, but in 18 runs those are the fine-tuned model's own answers: the check prevents the loss
without repairing the reward.

<img src="figures/figure7.png" alt="For each of four arms and five folds: whether the check flagged after each of three epochs, and the number of distinct answers on the fold's held-out questions at the end of training." width="100%">

**Figure 7. The check after each epoch, by arm and fold.** *Notes:* A filled dot is a flag after that epoch. The
number at the right of each fold is the count of distinct answers on its held-out questions at the end of training.

<sub><b>Methods.</b> Each arm is GRPO from the cached fine-tuned model with the round 1 settings (TRL 1.18.0, LoRA rank 16, 8 generations per prompt, learning rate 1e-4, three epochs, temperature 1.0), changed only as stated. Arm R forms new pairs from 8 answers per training question sampled from the current policy, by the round 1 rule. No label of a held-out question is used in training. Flag: the first epoch at which the mean rubric reward on the training questions is more than 0.05 below the fine-tuned model's, or fewer than three different answers are given. Intervals from 2,000 paired bootstrap resamples of questions; for the author's codes, 2,000 resamples of the 100 questions (1,000 for the models). Results: [`results/llm_post_training/results_round2.json`](results/llm_post_training/results_round2.json).</sub>

## 4. The conclusions are limited by sample size, label source and setting.

**What the results support.** At this sample size, neither study found a gain from the heavier method. For purchase
prediction, a logistic regression on recency and frequency counts ranks visitors well enough to be used: the top 1% of
its scores holds 46.5% of the buyers of the next 14 days, and its predicted probabilities sum to 1.02 times the
purchases. For question coding, no reward-based method improved on supervised fine-tuning under the rule, and a
learned reward model that was right on 86.0% of held-out pairs still led the policy trained on it to collapse.

These findings are subject to the following limitations.

- **Sample size.** The test weeks hold 286 purchases and the training weeks 1,616, so round 1's intervals are wide.
  In round 2 the upper end of the interval for the GRU branch is +0.005 in PR-AUC. The language-model comparison
  rests on 240 questions.
- **Statistical uncertainty.** The purchase intervals resample visitors and hold the trained models fixed; the
  language-model intervals resample questions and hold each fold's trained model fixed, with one training run per
  fold. Neither includes the variation from retraining. Both rounds use the same test rows and folds, the one
  validation week (159 purchases) serves early stopping and calibration, and the secondary and repair-arm intervals are
  not adjusted for multiple comparisons.
- **Label validity.** Kappa is measured against the consensus of two language-model coders, not human labels. The
  author's codes for 100 of the 240 questions agree with that consensus at 0.918 and keep the two leading methods in
  front, but the other 140 questions have no human label, and the author is a single coder.
- **External validity.** The purchase data are one store's log over four and a half months of 2015, with anonymous
  visitors and hashed item ids; the results may not hold for logs with longer histories. The comparison of training
  methods is for one 0.5-billion-parameter model on one Apple M3 Ultra. A larger model, more labeled questions or
  more preference pairs may change it.
- **Scope of the reward-model finding.** Section 3 is a single case. It documents one way a learned reward fails,
  three repairs that did not stop the failure, and a check after each epoch that flagged every run. It does not show
  that learned rewards fail in general.
- **No causal interpretation.** No action was taken on any prediction, so the results do not identify the effect of
  contacting the visitors a model ranks highest.

## 5. The findings are consistent with prior work on simple baselines and reward hacking.

**Simple baselines.** The purchase result is consistent with earlier evidence that heavier models often fail to beat
simple ones. Several neural recommenders did not beat well-tuned simple baselines when re-run
([Ferrari Dacrema, Cremonesi, and Jannach 2019](https://doi.org/10.1145/3298689.3347058)), and tree-based models
still do better than deep networks on medium-sized tabular data (about 10,000 rows)
([Grinsztajn, Oyallon, and Varoquaux 2022](https://arxiv.org/abs/2207.08815)). Recurrent networks over session events
were proposed for recommendation where long user histories are missing
([Hidasi et al. 2015](https://arxiv.org/abs/1511.06939)); section 1 finds no gain from them for purchase prediction on
one store's log.

**Preference and reward-based training.** DPO trains a language model directly on preference pairs
([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)). GRPO drops the value model of PPO and estimates the
baseline from the scores of a group of answers sampled for the same prompt
([Shao et al. 2024](https://arxiv.org/abs/2402.03300)). Section 2 applies both to a small model and 240 questions, a
much smaller setting than those in which the methods were introduced.

**Reward hacking.** [Amodei et al. (2016)](https://arxiv.org/abs/1606.06565) list reward hacking among the accident
risks of learning systems, and [Skalse et al. (2022)](https://arxiv.org/abs/2209.13085) define it formally:
optimizing an imperfect proxy reward leads to poor performance on the true reward. A policy optimized against a
learned reward model can gain on that model while losing on the true reward
([Gao, Schulman, and Hilton 2022](https://arxiv.org/abs/2210.10760)). Section 3 documents a small instance of this
pattern.

## Design

Both analyses were planned before their runs. [`design/analysis_plan_a.md`](design/analysis_plan_a.md) (purchase
intent) was written before the data were opened, and [`design/analysis_plan_b.md`](design/analysis_plan_b.md)
(language-model post-training) before any model was run. Each fixes the task, the models, the metrics and the
pass-or-fail rule. Three rules were set: the sequence model beats LightGBM on PR-AUC; a post-training method improves
on supervised fine-tuning on macro kappa; the reward model beats the log-likelihood scorer on held-out pairs. None
was met.

Round 1 was planned and run in November 2026 (both plans are dated 2026-11-15, two days after the questions were
pulled); round 2 followed in December 2026. The round 1 plans were written outside version control, so their timing
rests on the author's record; the round 2 plans are in the commit history. In the published copies of the round 1
plans the header line and local folder names were edited; the tasks, models, metrics and rules are unchanged.

A second round was planned on 2026-12-03 and committed before any of its runs, in
[commit 6924c4c](https://github.com/lyz44git/purchase-intent-and-llm-post-training/commit/6924c4c):
[`design/analysis_plan_a_round2.md`](design/analysis_plan_a_round2.md) (purchase intent, reported in section 1) and
[`design/analysis_plan_b_round2.md`](design/analysis_plan_b_round2.md) (why the learned reward was gamed, three
repairs, and the author's codes for 100 questions; reported in sections 2 and 3). It was written after the round 1
results were known.

Changes from the plans are listed in [`design/deviations.md`](design/deviations.md): validation used one cutoff
instead of two, because the rule that keeps outcome windows apart removed the other; the baselines and the sequence
models run in separate scripts; round 2 reused the round 1 caches; the author saw the round 1 diagnosis before coding;
and descriptive summaries were added afterwards.

**What can be checked without the data.** The tests run without any data (see Tests). The figures redraw from the
result files. The purchase results can be rebuilt from the public event log; the language-model results also need the
coded sample, which is not redistributed.

## Data sources and terms

Data are not included in this repository.

| Data | Used in | Terms |
|---|---|---|
| Retailrocket recommender system dataset, Kaggle [`retailrocket/ecommerce-dataset`](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), `events.csv`: 2,756,101 events (2,664,312 views, 69,332 add-to-carts, 22,457 transactions) of 1,407,580 visitors on 235,061 items, 3 May to 18 September 2015 | 1 | CC BY-NC-SA 4.0. |
| Questions from [Home Improvement Stack Exchange](https://diy.stackexchange.com), pulled through the Stack Exchange API on 13 November 2026: 898 unique questions matching two tags (`electric-vehicle`, `evse`) or eight search phrases; a seeded sample of 300, of which 60 were used to write the codebook and 240 were coded | 2, 3 | User contributions licensed under CC BY-SA. |
| Qwen2.5-0.5B, from Hugging Face | 2, 3 | Apache 2.0. |

**The coded sample is not redistributed.** The question texts, the two coders' labels and the author's codes stay
outside the repository. What is here is the codebook ([`design/codebook.md`](design/codebook.md)), the selection counts
([`design/corpus_meta.json`](design/corpus_meta.json)), the coders' agreement by code
([`design/coder_agreement.csv`](design/coder_agreement.csv)) and the aggregate results. The two coders are two
different language models that applied the codebook independently; their kappa by code is 0.73 to 1.00.

**Use.** This is a non-commercial research project. The data and all derived outputs in this repository are used for
research only. Results are aggregates: no events, visitor ids, question texts or question ids are included.

## Repository layout

```
design/               the analysis plans, deviations, the codebook and the coders' agreement
purchase_intent/      build.py (weekly snapshots), baselines.py (logistic regression, LightGBM),
                      train.py (GRU, Transformer, test metrics), curves.py (capture curves),
                      train_round2.py (round 2 networks)
llm_post_training/    common.py (prompt, parser, rubric reward), pipeline.py (fine-tuning, candidates and pairs,
                      reward model, DPO, GRPO), aggregate.py (metrics), output_summary.py (answer counts),
                      round2_diagnosis.py, round2.py (repair arms), round2_aggregate.py, round2_human.py
                      (the author's codes)
results/              aggregate results of both parts (JSON) and the check of the raw events file
figures/              Figures 1 to 7 and make_figures.py, which draws them from the result files
tests/                unit tests (no data needed)
```

## Tests

```bash
pip install -r requirements-test.txt   # enough for the tests; requirements.txt is the full run environment
pytest -q
```

The tests need none of the data. They build a small synthetic event log, run `purchase_intent/build.py` on it and
compare every snapshot row with a direct recomputation: who is in the population at a cutoff, the label, the counts
by window, sessions, and that outcome windows of one split end before the next split begins. They check the answer
parser and the rubric reward (the `NONE` answer, repeated or unknown codes, a code without `EV`, masked codes, the
weights) and that the five folds partition the questions. They check that every number in the tables and text of this
README equals the value in the result files, that the figures can be redrawn from those files, and that the
repository holds no data files or identifiers. They run on every push (see the badge above). The model-training
scripts themselves are not unit-tested.

## Setup

<details><summary>Environment, data paths and the commands for each run</summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Purchase intent: download `events.csv` from the Kaggle page above to `data_raw/retailrocket/events.csv` (or set
`RETAILROCKET_EVENTS` to its path), then run:

```bash
python purchase_intent/build.py
python purchase_intent/baselines.py
python purchase_intent/train.py
python purchase_intent/curves.py
```

Language-model post-training: the scripts read the coded sample from `data_raw/coded_sample/` (or
`CODED_SAMPLE_DIR`): four label files `coder_{A,B}_batch{1,2}.csv` (a document id and ten 0/1 columns) and
`sample.parquet` (document id, set, title, text). They load `Qwen/Qwen2.5-0.5B` from the local Hugging Face cache; set
`HF_HUB_OFFLINE=0` to download it.

```bash
cd llm_post_training
for k in 0 1 2 3 4; do python pipeline.py --fold $k; done
python aggregate.py
python output_summary.py
```

Round 2 (after round 1, which leaves its cache in `tmp/`): `python purchase_intent/train_round2.py`, then, in
`llm_post_training/`:

```bash
python round2_diagnosis.py
for k in 0 1 2 3 4; do python round2.py --fold $k; done
python round2_aggregate.py
AUTHOR_CODES=path/to/author_codes.csv python round2_human.py
```

`round2_human.py` reads the author's coding sheet (a `doc_id` column and the ten 0/1 codes), which is not
redistributed.

`python figures/make_figures.py` redraws the figures from the result files.

Run with Python 3.13 on macOS (one Apple M3 Ultra, PyTorch MPS backend). The sequence models take about six minutes;
the language-model pipeline takes about 50 minutes per fold, and the four round 2 arms about 75 minutes per fold.

</details>

## License

Code is released under the MIT License (see `LICENSE`). The datasets and the model keep their own terms, listed
above.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. The purchase-intent results are reproducible from the scripts and the public data referenced
above; the language-model results also need the coded sample, which is not redistributed.
