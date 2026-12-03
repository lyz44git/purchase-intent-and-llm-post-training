# Deviations from the registered plans

## Plan A
1. Validation used one cutoff (2015-08-10), not two: the purge rule (outcome windows must end before the next split's
   first cutoff) removed 2015-08-17. Cutoffs: `results/purchase_intent/build_summary.json`.
2. LightGBM and PyTorch could not share one process on this machine (silent crash), so baselines run in
   `purchase_intent/baselines.py` and the sequence models in `purchase_intent/train.py`. Models and settings unchanged.
3. The Transformer used enable_nested_tensor=False because an MPS operator was missing. Same architecture.

## Plan B
1. The summary script was rerun without Python's -I flag (it blocked the local import). No change to computations.

## Added after the registered analyses (descriptive, no rule attached)
1. `llm_post_training/output_summary.py` counts the distinct answers each method gives on the held-out questions
   (`results/llm_post_training/output_summary.json`). Written on 2026-12-03 from the cached out-of-fold answers; no
   model was rerun.
2. In the README, the split of test rows by whether the visitor had bought before is computed from the first-purchase
   subgroup already in `results/purchase_intent/results.json`.
3. `purchase_intent/curves.py` computes the share of buyers among the top-scored test rows at ten list lengths, over
   all rows and over the rows of visitors who had never bought (`results/purchase_intent/capture_curves.json`).
   Written on 2026-12-03 from the cached round 1 scores; no model was rerun.
