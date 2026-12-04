# In two pre-specified tests, the heavier method did not beat the simpler one.

[![tests](https://github.com/lyz44git/customer-intent-and-llm-post-training/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/customer-intent-and-llm-post-training/actions/workflows/tests.yml)

**Predicting which visitors of an online store buy within 14 days, a logistic regression on recency and frequency
counts placed 46.5% of buyers in its top 1% of scores; a GRU and a Transformer over each visitor's last 64 events
placed 43.4% and 42.7%. Coding what people ask about charging an electric vehicle at home, reward-based
post-training of a small language model (DPO, GRPO) did not improve on supervised fine-tuning, and under a learned
reward the model ended up giving the same answer to every question in four of five folds. In a second, narrower
test, adding a branch over the event sequence to a network that already had the counts changed PR-AUC by −0.005
(−0.014 to 0.005). None of three repairs of the learned reward stopped the collapse, and a check on the training
questions' labels flagged it in every run.**

What a customer intends shows in two kinds of records: what they do (page views, add-to-carts, purchases) and what
they write (questions, complaints, reviews). For each kind there is a simple way to model it and a heavier one. Does
the heavier one earn its place? The text used here is a public stand-in for what customers write: questions people
ask about charging an electric vehicle at home.

This repository asks that question twice, on public data, with the rule for each answer fixed before the run:

1. **Events.** Does a sequence model over a visitor's raw events predict a purchase better than models given a few
   counts of the same events?
2. **Text.** Once a small language model has been fine-tuned on labeled examples to code questions, does further
   training on rewards improve it: DPO on preference pairs, GRPO on a rubric reward, or GRPO on a learned reward
   model?

In both cases it did not, under the rule set in advance. A third result came out of the second test and is the most
useful one: a learned reward model that did as well as a simple scorer on held-out pairs was still gamed by the
policy trained on it.

**Scope.** Both data sets are small where it matters: 286 purchases in the test weeks, and 240 coded questions whose
labels come from two language-model coders. The author coded 100 of these questions by hand in the second round and
agrees with the coders' consensus at a macro kappa of 0.918. The results show what these methods deliver at that
size. They do not show what the methods deliver with far more data or a larger model.

<img src="figures/figure1.png" alt="Three panels: each model's PR-AUC minus LightGBM's with 95% intervals; each training method's macro kappa minus that of supervised fine-tuning with 95% intervals; for each method and fold, the share of held-out questions given the most common answer." width="100%">

**Figure 1. Neither heavier method beat the simpler one, and the learned reward collapsed the policy.** *Notes:* A,
each model's PR-AUC on the test rows minus LightGBM's, with 95% intervals from 1,000 bootstrap resamples of visitors;
the rule fixed in advance concerns the GRU. B, each method's macro kappa on the 235 held-out questions minus that of
supervised fine-tuning, with 95% intervals from 2,000 bootstrap resamples of questions. C, for each method and fold,
the share of the fold's held-out questions that receive the method's most common answer; a dot at 100% is a fold in
which every question gets the same answer. Navy marks the simpler method each test starts from, blue the heavier
methods and orange the learned reward model.

## 1. Sequence models of a visitor's events did not beat counts of those events.

At each weekly cutoff, every visitor active in the previous 28 days is scored for a purchase in the next 14 days,
from events up to the cutoff only. Purchases are rare: 286 of the 575,290 test rows (0.05%) are followed by one. On
PR-AUC, the primary metric, the logistic regression scores 0.132, LightGBM 0.102, the Transformer 0.087 and the GRU
0.072.

The rule fixed in advance was that the sequence model beats the feature baseline only if the 95% bootstrap interval
of the GRU's PR-AUC minus LightGBM's is above zero. The difference is −0.030 (−0.070 to 0.006), and for the
Transformer −0.014 (−0.049 to 0.021). The rule was not met.

| Model | PR-AUC | Difference from LightGBM (95% CI) | ROC-AUC | Buyers in top 1% | Buyers in top 5% | Predicted ÷ actual |
|---|---|---|---|---|---|---|
| Logistic regression on recency and frequency counts | 0.132 | +0.031 (−0.001 to 0.068) | 0.859 | 46.5% | 61.5% | 1.02 |
| LightGBM, the same counts plus sessions, items, active days and hour of day | 0.102 | | 0.833 | 38.5% | 59.8% | 1.13 |
| GRU over the last 64 events (3 seeds) | 0.072 | −0.030 (−0.070 to 0.006) | 0.863 | 43.4% | 60.8% | 1.12 |
| Transformer over the last 64 events (3 seeds) | 0.087 | −0.014 (−0.049 to 0.021) | 0.857 | 42.7% | 60.8% | 1.07 |

The four models are closer than the PR-AUC column suggests. ROC-AUC runs from 0.833 to 0.863 with the GRU highest,
the top 5% of scores holds 59.8% to 61.5% of buyers under every model, and the logistic regression's lead over
LightGBM (+0.031, −0.001 to 0.068) is not distinguishable from zero either. With 286 positive rows the data cannot
rank the four. What they do show is that the order of a visitor's events added nothing measurable to twelve numbers
that summarize them.

Most of the signal is whether the visitor has bought before. Rows of visitors with an earlier purchase are 1.0% of
the test rows (5,608) and 36% of the buyers (103 of 286): 1.8% of them are followed by a purchase, against 0.03% of
the rest. Among visitors who had never bought, no model's PR-AUC is above 0.011 and ROC-AUC is 0.79 to 0.80. First
purchases are harder to find but not unpredictable: the top 1% of those rows holds 23.5% to 25.7% of first-time
buyers, against 38.5% to 46.5% of all buyers in the top 1% of all rows (Figure 2).

After Platt scaling on the validation week, the sum of predicted probabilities over the test rows is 1.02 to 1.13
times the number of purchases.

<sub><b>Methods.</b> Cutoffs are Mondays 00:00 UTC. Train: nine cutoffs from 1 June to 27 July 2015 (2,751,844 rows, 1,616 followed by a purchase). Validation: 10 August (330,402 rows, 159). Test: 24 and 31 August (575,290 rows of 360,276 visitors). A cutoff whose 14-day outcome window would reach into the next split is dropped. Logistic regression: log counts of views, add-to-carts and transactions over 7 days, 28 days and all history, days since the last event and since the last transaction, and a never-bought flag. Sequence models (PyTorch): each event is an event-type embedding, a hashed item embedding (65,536 buckets), the log gap to the next event and the log time to the cutoff; a GRU (hidden size 128) or a two-layer, four-head Transformer encoder (width 128); binary cross-entropy on all positive rows and ten sampled negative rows per positive at each training cutoff, with the intercept corrected for the sampling; early stopping on validation PR-AUC; scores averaged over three seeds. Intervals from 1,000 bootstrap resamples of visitors. Results: [`results/purchase_intent/results.json`](results/purchase_intent/results.json).</sub>

<img src="figures/figure2.png" alt="Two panels: share of buyers among the highest-scored rows against the share of rows selected, for four models and for rows chosen at random; all test rows, and rows of visitors who had never bought." width="100%">

**Figure 2. Buyers found among the highest-scored rows.** *Notes:* Share of the purchases of the test weeks that
fall in the top 0.1% to 100% of rows by each model's score. A, all test rows. B, rows of visitors with no purchase
before the cutoff, ranked among themselves. The dashed line is rows chosen at random. The curves were added after the
planned analysis and are in [`results/purchase_intent/capture_curves.json`](results/purchase_intent/capture_curves.json).

### Round 2: given the counts, the order of events added nothing measurable.

Round 1 put sequence models given raw events against baselines given counts, on unequal terms. Each sequence model
was trained on 17,776 rows per seed against the baselines' 2,751,844, and it read at most 64 events, although 18.2%
of test buyers had more. A second plan, committed before any of its runs
([`design/analysis_plan_a_round2.md`](design/analysis_plan_a_round2.md)), asks the narrower question round 1 could not
answer: in one network that already has the count inputs, does adding a branch over the event sequence help? The
networks differ only in that branch and are trained on the same rows: every positive row and 100 negative rows per
positive, drawn anew each epoch.

The rule fixed in advance was that the order of events adds information beyond the counts only if the 95% interval of
PR-AUC with the GRU branch minus PR-AUC without it is above zero. The difference is −0.005 (−0.014 to 0.005). The rule
was not met. This interval is far narrower than in round 1, because the two networks share their count branch: a gain
of more than 0.005, about 3% of the counts-only network's PR-AUC, is unlikely.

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
over the same branch without pretraining.

The counts-only network also scores above both round 1 baselines, on the same test rows: +0.053 (0.022 to 0.086) over
LightGBM, which had the same inputs, and +0.022 (−0.004 to 0.043) over the logistic regression. LightGBM's settings
were not varied in either round, so its round 1 score is not the best these counts can do. Round 1's rule compared
the GRU with that LightGBM and was still not met.

<sub><b>Methods.</b> Round 1 data, splits and test rows. One PyTorch network: the count branch takes the 20 inputs (counts as log(1 + x), all standardized on the training rows) through two layers of 128 units; a sequence branch, when present, is the round 1 event encoder and GRU or Transformer, and its last state is joined to the count branch before a 128-unit layer and the output. Binary cross-entropy with the intercept corrected for the sampling; AdamW, learning rate 1e-3, batch 1,024; early stopping on validation PR-AUC; scores averaged over seeds 0, 1 and 2; Platt scaling on the validation week. Pretraining: next event type and hashed item, three epochs, events before 10 August 2015 only. Intervals from 1,000 paired bootstrap resamples of visitors. Results: [`results/purchase_intent/results_round2.json`](results/purchase_intent/results_round2.json).</sub>

## 2. Reward-based post-training did not improve a fine-tuned language model at coding questions.

The text task is to code a question the way a researcher would: is it about charging an electric vehicle at home,
and if so, which obstacles does the asker describe (not enough electrical capacity, sharing an existing circuit, the
wiring route, code and safety, an older home, shared or rented property, cost, a reduced-power workaround, outdoor
parking). The 240 questions come from Home Improvement Stack Exchange. Qwen2.5-0.5B reads a question and writes the
codes that apply. It is scored on 235 held-out questions under five-fold cross-validation, against labels on which
two language-model coders agree. The primary metric is Cohen's kappa averaged over the ten codes.

Supervised fine-tuning (LoRA) reaches a macro kappa of 0.310. Three ways of training further on rewards were then
compared with it, and a method counts as an improvement only if the 95% bootstrap interval of its difference from
supervised fine-tuning excludes zero.

| Method | Macro kappa | Difference from supervised fine-tuning (95% CI) | Macro F1 | Valid format | Mean rubric reward |
|---|---|---|---|---|---|
| Supervised fine-tuning (LoRA) | 0.310 | | 0.349 | 100% | 0.927 |
| DPO on preference pairs | 0.147 | −0.163 (−0.229 to −0.101) | 0.255 | 83.4% | 0.667 |
| GRPO, rubric reward | 0.329 | +0.019 (−0.018 to 0.058) | 0.364 | 100% | 0.934 |
| GRPO, learned reward model | 0.032 | −0.278 (−0.342 to −0.226) | 0.185 | 100% | 0.709 |

GRPO with the rubric reward is the only one that did not do harm: +0.019 (−0.018 to 0.058), which is not an
improvement under the rule. DPO made the model worse and broke the output format for 16.6% of questions. GRPO on the
learned reward model is the subject of section 3.

The average hides what the fine-tuned model can and cannot do. It decides whether a question is about home EV
charging almost as the coders do (kappa 0.948; the two coders agree with each other at 0.957). It codes the two most
common obstacles moderately well (code and safety 0.704, electrical capacity 0.567), two more weakly (0.361 and
0.359), and the five obstacles with 2 to 23 positive questions hardly at all (0.144 or less).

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

<sub><b>Methods.</b> Prompt: a two-line instruction and the question's title and text, cut at 1,600 characters. Target: the codes that apply, in codebook order, or `NONE`. A code other than `EV` is allowed only with `EV`. Labels: a code on which the coders disagree is masked for that question; the five questions on which they disagree about `EV` are left out. Rubric reward: 0.2 for a well-formed answer, 0.3 for the right `EV`, 0.5 for the weighted share of the other observed codes that are right (weight 3 for a positive code, 1 for a negative one); zero if the answer is malformed. Supervised fine-tuning: LoRA rank 16, six epochs, completion-only loss; the adapter is merged and is the starting policy for the other three. Candidates: 16 samples per question at temperature 1.3, scored by the rubric; up to six pairs per question whose rewards differ by at least 0.05. DPO and GRPO with Hugging Face TRL, each with a fresh LoRA rank 16 adapter (GRPO: 8 generations per prompt, three epochs). Evaluation by greedy decoding on each fold's held-out questions, pooled. Intervals from 2,000 bootstrap resamples of questions. Results: [`results/llm_post_training/results.json`](results/llm_post_training/results.json).</sub>

<img src="figures/figure3.png" alt="Kappa by code for supervised fine-tuning, for GRPO with the rubric reward, and between the two coders, with codes ordered from the most to the least common." width="100%">

**Figure 3. Kappa by code.** *Notes:* Codes are ordered by the number of held-out questions that carry them (in
brackets). Dots are the kappa of a model's answers against the consensus label. Diamonds are the kappa between the
two coders, on all 240 questions for the relevance code and on the 100 questions both coded as relevant for the
others. The number on the right is the fine-tuned model's kappa.

## 3. A learned reward model was right on 86% of held-out pairs, and the policy trained on it gamed it.

A reward model is what replaces the rubric when no labels are available at training time. Here it is the same small
model with three output heads (format, relevance, codes), trained on 2,648 preference pairs between sampled answers
to the training questions. On 721 held-out pairs it prefers the better answer 86.0% of the time. The fine-tuned
model's own log-likelihood of each answer, which needs no extra training, does so 85.6% of the time (difference
0.004, −0.029 to 0.035). The rule fixed in advance, an accuracy above that baseline with the interval above zero,
was not met. Across all 1,361 held-out candidate answers, the rank correlation with the rubric reward is 0.37 for
the reward model and 0.83 for the log-likelihood.

Used as the only reward in GRPO, the reward model was gamed. The reward collected during training rose in each of
the five folds. On held-out questions the macro kappa fell from 0.310 to 0.032 and the mean rubric reward from 0.927
to 0.709, while every answer stayed well-formed.

The trained policy stopped reading the question. In four of the five folds it gives one and the same answer to every
held-out question: `NONE` in one fold, and a fixed list of three to six codes in the other three. In the fifth fold
it gives two answers. Under the rubric reward the model gives 12 different answers and answers `NONE` to 58.3% of
questions, as it did after supervised fine-tuning; 57.4% of the questions are not about EV charging.

| Method | Different answers on 235 held-out questions | Folds with one answer for every question | Share answered `NONE` |
|---|---|---|---|
| Supervised fine-tuning (LoRA) | 13 | 0 of 5 | 58.3% |
| DPO on preference pairs | 35 | 1 of 5 | 39.6% |
| GRPO, rubric reward | 12 | 0 of 5 | 58.3% |
| GRPO, learned reward model | 5 | 4 of 5 | 27.2% |

The held-out check did not catch this, because its pairs were drawn from the fine-tuned model's own samples. An
accuracy of 86.0% on those pairs says how the reward model orders answers the starting policy tends to give. It says
nothing about the answers a policy moves to once it is trained against the reward model. For a learned reward, the
check that matters is the task metric of the policy trained on it, measured on held-out questions with labels.

<sub><b>Methods.</b> Reward model: Qwen2.5-0.5B with a LoRA rank 8 adapter and three linear heads on the last token of prompt plus answer; a Bradley-Terry loss per head on the pairs whose rubric score for that head differs; three epochs. Its total score uses the rubric's weights. Held-out pairs and candidates come from the same sampling on each fold's held-out questions. Training reward: the mean of the last three logged values of each fold's run is above the mean of the first three by 0.2 to 4.4 on the reward model's scale, which differs by fold (`results.json`). The counts of different answers were added after the planned analysis ([`design/deviations.md`](design/deviations.md)) and are in [`results/llm_post_training/output_summary.json`](results/llm_post_training/output_summary.json).</sub>

<img src="figures/figure4.png" alt="Three panels: share of held-out pairs ordered correctly by the reward model and by the log-likelihood scorer; rank correlation of each with the rubric reward; reward-model score at the start and at the end of training in each fold." width="100%">

**Figure 4. The reward model on held-out answers and in training.** *Notes:* A, share of the 721 held-out pairs in
which each scorer prefers the answer the rubric prefers. B, rank correlation of each scorer with the rubric reward
over the 1,361 held-out candidate answers. C, mean reward-model score of the answers sampled during GRPO in the first
three and in the last three logged steps of each fold's run; the reward model is trained separately in each fold, so
its scale differs by fold.

### Round 2: three repairs did not stop the collapse, and a check on training labels flagged it in every run.

Round 1 showed that GRPO on the learned reward collapsed, not why. A second plan, committed before any of its runs
([`design/analysis_plan_b_round2.md`](design/analysis_plan_b_round2.md)), named three candidate causes read from the
code: the three heads' raw scores have no common scale, so the rubric's weights do not set their shares of the reward;
nothing held the policy near the fine-tuned model (the KL coefficient was zero, the library default); and the reward
model never saw the answers the policy moved to. It tests one repair for each, with the same questions, folds, seeds
and cached models as round 1.

**What the round 1 outputs already show.** In each fold, the reward model scores the policy's collapsed answer above
the fine-tuned model's answer on 65.9% to 100% of held-out questions; the rubric does so on 0.0% to 18.8%. The mean raw
score of a head ranges from −16.2 to 15.0 across folds, and the format head, weighted 0.2, carries 27% to 36% of the
variance of the total reward. In one fold the collapsed answer never occurs among the answers the reward model was
trained on.

| GRPO arm | Change from round 1 | Macro kappa | Difference from supervised fine-tuning (95% CI) | Folds with one answer for every question | Folds flagged |
|---|---|---|---|---|---|
| 0 | None (a rerun) | 0.032 | −0.278 (−0.342 to −0.226) | 4 of 5 | 5 of 5 |
| N | Each head's score bounded by a logistic function | 0.054 | −0.255 (−0.321 to −0.205) | 4 of 5 | 5 of 5 |
| K | KL penalty 0.04 towards the fine-tuned model | 0.028 | −0.281 (−0.344 to −0.236) | 4 of 5 | 5 of 5 |
| R | As N, and the reward model retrained on the policy's own answers after epochs 1 and 2 | 0.010 | −0.299 (−0.361 to −0.245) | 5 of 5 | 5 of 5 |

Arm 0 reproduces round 1 exactly: the same answer to each of the 235 held-out questions. The rule fixed in advance
calls an arm a repair if no fold collapses to one answer and the interval of its difference from supervised
fine-tuning lies above −0.10. No arm met it: each collapsed in four or five folds and lost 0.255 to 0.299 in macro
kappa. By the plan's reading, at this size the learned reward cannot be the only reward.

The check that round 1 lacked worked. After each epoch it compares the policy's answers to the training questions with
their labels, and it flags a fall of more than 0.05 in mean rubric reward or fewer than three different answers. It
flagged all 20 runs, 18 of them after the first epoch, and missed no collapse; it raised one false alarm (arm N, one
fold). Keeping the policy saved before the flag gives a macro kappa of 0.299 to 0.310, but in 18 runs that policy is
the fine-tuned model itself, so the check prevents the loss without repairing the reward.

**The author's own codes.** Before seeing any repair result, the author coded 100 of the 240 questions with the
codebook, from a sheet that showed only the title and text. The author and the coders' consensus agree at a macro
kappa of 0.918 (0.866 to 0.952), from 0.734 for cost to 1.000 for four codes; no code falls below the 0.60 set in
advance as the line for a reliable label. Against the author's codes on these 100 questions, supervised fine-tuning
scores 0.285 (0.233 to 0.359), GRPO with the rubric reward 0.345 (0.285 to 0.431) and the four repair arms 0.011 to
0.052; against the consensus on the same questions they score 0.315, 0.323 and −0.001 to 0.048. Against a human
reader, these methods come out in the same order.

<sub><b>Methods.</b> Each arm is GRPO from the cached fine-tuned model with the round 1 settings (TRL 1.18.0, LoRA rank 16, 8 generations per prompt, learning rate 1e-4, three epochs, temperature 1.0), changed only as stated. Arm R forms new pairs from 8 answers per training question sampled from the current policy, by the round 1 rule. No label of a held-out question is used in training. Flag: the first epoch at which the mean rubric reward on the training questions is more than 0.05 below the fine-tuned model's, or fewer than three different answers are given. Intervals from 2,000 paired bootstrap resamples of questions; for the author's codes, 2,000 resamples of the 100 questions (1,000 for the models). Results: [`results/llm_post_training/results_round2.json`](results/llm_post_training/results_round2.json) and [`results/llm_post_training/round2_diagnosis.json`](results/llm_post_training/round2_diagnosis.json).</sub>

## 4. What the results support, and what they do not.

- **A scored list from a simple model is usable.** The top 1% of the logistic regression's scores holds 46.5% of the
  buyers of the next 14 days, and its predicted probabilities sum to 1.02 times the purchases. Nothing here supports
  replacing it with a sequence model at this data size.
- **The purchase comparison is small.** With 286 purchases in the test weeks and 1,616 in training, round 1's
  intervals are wide. Round 2's paired comparison is narrower and makes a gain of more than about 0.005 in PR-AUC
  from the event sequence unlikely in this log; it says nothing about logs with longer histories. The data come from one store over four and a half months of 2015, with anonymous visitors and
  hashed item ids; early stopping and calibration use one validation week with 159 purchases.
- **Most language-model labels are not human labels.** Kappa is measured against the consensus of two language-model
  coders. The author's codes for 100 of the 240 questions agree with that consensus at 0.918 and leave the order of
  the methods unchanged, but the other 140 questions have no human label, and the author is a single coder.
- **One small model, 240 questions.** The comparison of training methods is for a 0.5-billion-parameter model on one
  Apple M3 Ultra, with one run per fold. A larger model, more labeled questions or more pairs may change it.
- **The reward-model result is one case.** It shows a way a learned reward fails, three repairs that did not stop it
  and a labeled check that caught it in every run. It does not show that learned rewards fail in general.
- **Nothing here is causal.** No action was taken on any prediction, so the results do not show the effect of
  contacting the visitors a model ranks highest.

## 5. Published research reports the same patterns.

- **Simple baselines.** Several neural recommenders did not beat well-tuned simple baselines when re-run
  ([Ferrari Dacrema, Cremonesi, and Jannach 2019](https://doi.org/10.1145/3298689.3347058)), and tree-based models
  still do better than deep networks on medium-sized tabular data (about 10,000 rows)
  ([Grinsztajn, Oyallon, and Varoquaux 2022](https://arxiv.org/abs/2207.08815)). Recurrent networks over session
  events were proposed for recommendation where long user histories are missing
  ([Hidasi et al. 2015](https://arxiv.org/abs/1511.06939)); section 1 finds no gain from them for purchase
  prediction on one store's log.
- **Preference and reward-based training.** DPO trains a language model directly on preference pairs
  ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)); GRPO drops the value model of PPO and estimates the
  baseline from the scores of a group of answers sampled for the same prompt ([Shao et al. 2024](https://arxiv.org/abs/2402.03300)). Section 2 applies both to
  a small model and 240 questions.
- **Reward hacking.** Reward hacking is one of the accident risks set out by
  [Amodei et al. (2016)](https://arxiv.org/abs/1606.06565), and [Skalse et al. (2022)](https://arxiv.org/abs/2209.13085)
  define it formally: optimizing an imperfect proxy reward leads to poor performance on the true reward.
  A policy optimized against a learned reward model can gain on that model while losing on the true reward
  ([Gao, Schulman, and Hilton 2022](https://arxiv.org/abs/2210.10760)). Section 3 is a small instance.

## Design

Both analyses were planned before their runs. [`design/analysis_plan_a.md`](design/analysis_plan_a.md) (purchase
intent) was written before the data were opened, and [`design/analysis_plan_b.md`](design/analysis_plan_b.md)
(language-model post-training) before any model was run. Each fixes the task, the models, the metrics and the
pass-or-fail rule. Three rules were set: the sequence model beats LightGBM on PR-AUC; a post-training method improves
on supervised fine-tuning on macro kappa; the reward model beats the log-likelihood scorer on held-out pairs. None
was met.

The SHA-256 of each plan was recorded before the runs ([`design/plan_hashes.txt`](design/plan_hashes.txt)). The
hashes were taken on the working copies. The copies in this repository were edited for publication (one sentence
about the project's context removed, local folder names replaced by descriptions), so the hashes cannot be checked
against them. The planned tasks, models, metrics and rules are unchanged.

Changes from the plans are listed in [`design/deviations.md`](design/deviations.md): validation used one cutoff
instead of two, because the rule that keeps outcome windows apart removed the other; the baselines and the sequence
models run in separate scripts; and descriptive summaries were added afterwards.

A second round was planned on 2026-12-03 and committed before any of its runs:
[`design/analysis_plan_a_round2.md`](design/analysis_plan_a_round2.md) (purchase intent, reported in section 1) and
[`design/analysis_plan_b_round2.md`](design/analysis_plan_b_round2.md) (why the learned reward was gamed, three
repairs, and human coding of 100 questions; reported in section 3).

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
design/               the two analysis plans, their hashes, deviations, the codebook and the coders' agreement
purchase_intent/      build.py (weekly snapshots), baselines.py (logistic regression, LightGBM),
                      train.py (GRU, Transformer, test metrics), curves.py (capture curves),
                      train_round2.py (round 2 networks)
llm_post_training/    common.py (prompt, parser, rubric reward), pipeline.py (fine-tuning, candidates and pairs,
                      reward model, DPO, GRPO), aggregate.py (metrics), output_summary.py (answer counts),
                      round2_diagnosis.py, round2.py (repair arms), round2_aggregate.py, round2_human.py
                      (the author's codes)
results/              aggregate results of both parts (JSON) and the check of the raw events file
figures/              Figures 1 to 4 and make_figures.py, which draws them from the result files
tests/                unit tests (no data needed)
```

## Setup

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

## Tests

```bash
pip install -r requirements-test.txt   # enough for the tests; requirements.txt is the full run environment
pytest -q
```

The tests need none of the data. They build a small synthetic event log, run `purchase_intent/build.py` on it and
compare every snapshot row with a direct recomputation: who is in the population at a cutoff, the label, the counts
by window, sessions, and that outcome windows of one split end before the next split begins. They check the answer
parser and the rubric reward (the `NONE` answer, repeated or unknown codes, a code without `EV`, masked codes, the
weights) and that the five folds partition the questions. They check that every number in the tables of this README
equals the value in the result files, that the figures can be redrawn from those files, and that the repository
holds no data files or identifiers. They run on every push (see the badge above). The model-training scripts
themselves are not unit-tested.

## License

Code is released under the MIT License (see `LICENSE`). The datasets and the model keep their own terms, listed
above.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. The purchase-intent results are reproducible from the scripts and the public data referenced
above; the language-model results also need the coded sample, which is not redistributed.
