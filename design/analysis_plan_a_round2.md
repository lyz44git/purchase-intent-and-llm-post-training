# Plan A, round 2: does the order of a visitor's events add anything to counts of them?

Status: fixed by the commit that added this file, which is the record of its date and content. No round 2 model
had been run at that commit.

Date: 2026-12-03.

## Why a second round
Round 1 compared sequence models given only raw events with baselines given counts, and the rule was not met. Three
facts about that comparison were computed afterwards from the round 1 snapshots (2026-12-03, no model rerun):

1. 69.6% of test rows have one event before the cutoff and 95.1% have five or fewer. Buyers have a median of 9.
2. Each sequence model was trained on 17,776 rows per seed (all 1,616 positive rows and ten negatives per positive).
   The baselines were trained on all 2,751,844 rows.
3. 18.2% of test buyers have more than 64 events, the length the sequence models read. Of the 103 test buyers with
   an earlier purchase, 48 have more than 64 events. The baselines had counts over all history.

So round 1 answers "raw events alone against counts", with the sequence models seeing less data and less history.
Round 2 asks the narrower question round 1 could not answer: given the counts, does the order of events add
information?

## What is already known (not blind)
The test cutoffs (24 and 31 August 2015) were used once in round 1, and the three facts above were read from test
rows. Round 2 uses the same data, the same splits and the same test rows, because the data set has no later weeks.
Every choice below is fixed before any round 2 model is fitted, and no setting is tuned on the test rows.

## Data, task and splits
Unchanged from round 1 ([`analysis_plan_a.md`](analysis_plan_a.md)): RetailRocket `events.csv`; purchase within 14
days of a weekly cutoff; train on nine cutoffs, validate on 10 August, test on 24 and 31 August.

## Models
All three are one PyTorch network that differs only in its sequence branch.

- **Count branch (all models).** The 20 inputs LightGBM used in round 1 (counts of views, add-to-carts and
  transactions over 7 days, 28 days and all history; days since the last event and the last transaction; a
  never-bought flag; sessions, distinct items, active days, number of events, four hour-of-day shares). Counts
  enter as log(1 + x); all inputs are standardized on the training rows. Two hidden layers of 128 units, ReLU,
  dropout 0.1.
- **M0, no sequence branch.** Count branch, then a 128-unit layer and a linear output.
- **M1, GRU branch (primary).** The round 1 event encoding and GRU (last 64 events, hidden size 128, last state),
  concatenated with the count branch's output, then the same 128-unit layer and linear output.
- **M2, Transformer branch (secondary).** As M1 with the round 1 Transformer encoder (2 layers, 4 heads, width 128).
- **M3, M1 with a pretrained sequence branch (secondary).** Before fine-tuning, the event embeddings and the GRU
  are trained to predict the next event's type and the next item's hashed bucket, on every visitor's events dated
  before 10 August 2015 (visitors with at least two events, last 64 events, three epochs). No purchase label and no
  event from the validation or test outcome windows is used.

The round 1 logistic regression and LightGBM are not refitted; their round 1 scores are quoted for context.

## Training (same for M0 to M3)
Each epoch uses all positive training rows and 100 negative rows per positive, drawn anew each epoch within each
training cutoff. For a given seed, all four models draw the same rows. Binary cross-entropy; the intercept is
corrected for the sampling rate. AdamW, learning rate 1e-3, weight decay 1e-4, batch 1,024, at most 15 epochs,
stopping when validation PR-AUC has not improved for three epochs. Seeds 0, 1 and 2; a model's score is the mean of
its three seeds. Platt scaling on the validation week.

## Metrics on the test cutoffs (pooled)
As in round 1: PR-AUC (primary), ROC-AUC, share of buyers in the top 1% and 5% of scores, predicted over actual
after calibration. Differences in PR-AUC with 95% intervals from 1,000 paired bootstrap resamples of visitors.

## Rule (fixed)
The order of events "adds information beyond the counts" only if the 95% interval of PR-AUC(M1) − PR-AUC(M0) on all
test rows is above zero. Otherwise report that this was not shown.

Reported regardless, as secondary results without a rule and without adjustment for the number of comparisons:
- M1 − M0 among test rows with at least six events before the cutoff (4.9% of test rows, 58.4% of test buyers).
- M2 − M0 and M3 − M1 on all test rows.
- M0 and M1 beside the round 1 logistic regression and LightGBM.
- The first-purchase subgroup, as in round 1.

## What this round can and cannot show
There are 286 buyers in the test rows. In round 1 the intervals of PR-AUC differences reached about 0.035 to 0.04 either side of the estimate. A
paired comparison of two networks that share a count branch should be tighter, but a true gain of 0.01 to 0.02 will
probably not be detectable. If the rule is not met, the conclusion is "not shown at this size", not "no gain".

## Outputs and bookkeeping
New code in `purchase_intent/train_round2.py`; results in `results/purchase_intent/results_round2.json`. Round 1
code, results and README numbers are not changed. Any departure from this plan is listed in
[`deviations.md`](deviations.md). All results are reported, whatever their sign.

## Not shown
Platform-scale data, logged-in identities, real-time serving, causal effects of any action.
