# Deviations from the pre-specified plans

## Plan A
1. Validation used one cutoff (2015-08-10), not two: the purge rule (outcome windows must end before the next split's
   first cutoff) removed 2015-08-17. Cutoffs: `results/purchase_intent/build_summary.json`.
2. LightGBM and PyTorch could not share one process on this machine (silent crash), so baselines run in
   `purchase_intent/baselines.py` and the sequence models in `purchase_intent/train.py`. Models and settings unchanged.
3. The Transformer used enable_nested_tensor=False because an MPS operator was missing. Same architecture.

## Plan B
1. The summary script was rerun without Python's -I flag (it blocked the local import). No change to computations.

## Round 2 (plans committed on 2026-12-03, before any round 2 run)
1. Plan A round 2: the round 1 snapshots, event arrays and baseline scores were reused from the round 1 run (copied,
   not rebuilt). Pretraining (M3) reads the raw events file only to recover the visitor of each event; it checks
   that the timestamps line up with the round 1 event arrays.
2. Plan B round 2, part 3 says the author codes the 100 questions before looking at any round 2 output. The author
   was shown the aggregate figures of part 1 (the diagnosis from round 1 outputs, no training) on 2026-12-03, before
   coding. The part 2 arm results were withheld until coding was finished.
3. Plan B round 2, part 3: the author coded the 100 questions on 2026-12-04 and saved the sheet before seeing any
   part 2 result. Where the author coded `EV` as 0 and left the other codes blank, they count as 0, as the
   codebook's first step requires. Added to what the plan lists: each model's kappa against the coders' consensus on
   the same 100 questions, for comparison, and 95% intervals for the models' macro kappa against the author's codes
   (1,000 bootstrap resamples). Written by `llm_post_training/round2_human.py` into `results_round2.json`.
4. Plan B round 2, part 2: the repair rule is applied to the policy at the end of training. The policy saved before
   the flag is reported beside it; it meets the rule's two conditions, but in 18 of the 20 runs it is the fine-tuned
   model itself.

## Added after the planned analyses (descriptive, no rule attached)
1. `llm_post_training/output_summary.py` counts the distinct answers each method gives on the held-out questions
   (`results/llm_post_training/output_summary.json`). Written on 2026-12-03 from the cached out-of-fold answers; no
   model was rerun.
2. In the README, the split of test rows by whether the visitor had bought before is computed from the first-purchase
   subgroup already in `results/purchase_intent/results.json`.
3. `purchase_intent/curves.py` computes the share of buyers among the top-scored test rows at ten list lengths, over
   all rows and over the rows of visitors who had never bought (`results/purchase_intent/capture_curves.json`).
   Written on 2026-12-03 from the cached round 1 scores; no model was rerun.
