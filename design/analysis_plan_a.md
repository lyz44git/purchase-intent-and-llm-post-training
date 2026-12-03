# Plan A: user-level sequence model on a public clickstream (written before the data were opened)

> Published copy, edited on 2026-12-03: one sentence about the project's context was removed and local folder
> names were replaced by descriptions. The task, models, metrics and rules are unchanged. The SHA-256 in
> [`plan_hashes.txt`](plan_hashes.txt) was recorded on the unedited file.

Date: 2026-11-15.

## Data
RetailRocket e-commerce dataset (Kaggle `retailrocket/ecommerce-dataset`), `events.csv`: timestamp (ms), visitorid,
event (view / addtocart / transaction), itemid, transactionid. Public, anonymized. Stored read-only in
`data_raw/retailrocket/`. Item properties are hashed and are not used in the primary analysis.

## Prediction task (fixed)
At a weekly cutoff time T, for every visitor with at least one event in the 28 days before T:
- Outcome: at least one `transaction` event in (T, T + 14 days].
- Inputs: only events with timestamp <= T.
Cutoffs are Mondays 00:00 UTC. Let the last usable cutoff be the latest Monday with a full 14-day outcome window.
Test = the last two usable cutoffs; validation = the two before those; train = all earlier cutoffs with at least 28 days
of history. Outcome windows of train cutoffs must end before the first validation cutoff, and validation windows
before the first test cutoff; cutoffs violating this are dropped (purged), not moved.

## Models
1. Recency-frequency logistic regression: log counts of views, add-to-carts and transactions in 7/28 days and all
   history, days since last event, days since last transaction (with a never-bought flag).
2. LightGBM on the same features plus sessions (30-minute gap), distinct items, active days and hour-of-day shares.
3. Sequence model (PyTorch): the visitor's last 64 events before T; each event = event-type embedding + hashed item
   embedding (2^16 buckets) + log time gap to the next event + log time to T; GRU (hidden 128) with last-state pooling
   and a linear output. Trained with binary cross-entropy on all positives and a 10:1 random negative sample per
   training cutoff, intercept corrected by the prior-odds offset. Early stopping on validation PR-AUC. Three seeds.
4. Transformer encoder (2 layers, 4 heads, d=128) on the same inputs, same training rule (secondary).
Calibration: Platt scaling fit on validation predictions for every model.

## Metrics on test cutoffs (pooled)
PR-AUC (primary), ROC-AUC, share of buyers captured in the top 1% and top 5% of scores, predicted/actual ratio and
expected calibration error (10 equal-mass bins) after calibration. Visitor bootstrap (1,000 resamples) for the PR-AUC
difference between the sequence model (mean of three seeds' scores) and LightGBM.

## Rule (fixed)
The sequence model "beats the feature baseline" only if the 95% bootstrap interval of PR-AUC(GRU) - PR-AUC(LightGBM)
is above zero. Otherwise report that it did not.
Subgroup reported regardless: visitors with no transaction before T (first-purchase prediction).

## Not shown
Platform-scale data, logged-in identities, real-time serving, causal effects of any action.
