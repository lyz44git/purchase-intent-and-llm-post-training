# Plan B: rubric reward, preference pairs, reward model, DPO and GRPO (written before any run)

> Published copy, edited on 2026-12-03: one sentence about the project's context was removed and local folder
> names were replaced by descriptions. The task, models, metrics and rules are unchanged. The SHA-256 in
> [`plan_hashes.txt`](plan_hashes.txt) was recorded on the unedited file.

Date: 2026-11-15.

## Data (read-only)
The coded sample of an earlier coding exercise (a local folder, not in this repository): 240 coded Stack Exchange
questions, two LLM coders, ten binary codes, codebook.md. Consensus labels as in an earlier classification experiment
on the same labels: EV gate applied to each coder; disputed EV masks the document; disputed subordinate code masks
that code. Folds: StratifiedKFold(5, shuffle, random_state=0) on the same stratification key as that experiment (one
repetition, seed 0).

## Task
Generative coding with Qwen/Qwen2.5-0.5B (base, local cache). Prompt = short instruction + title/text (truncated to
1,600 characters). Completion = the codes equal to 1, space-separated in codebook order, or `NONE`.
SFT targets set masked subordinate codes to 0; documents with masked EV are not used for training.

## Rubric reward (fixed)
Parse the completion (first line). Three category scores in [0,1]:
- `format`: 1 if every token is a code name (no repeats) or the whole answer is `NONE`, and no subordinate code appears
  without `EV`; else 0. If format = 0 the other two are 0.
- `ev`: 1 if predicted EV equals consensus EV.
- `codes`: weighted share of observed subordinate codes predicted correctly, weight 3 for consensus-positive codes and
  1 for consensus-negative codes.
Total = 0.2 format + 0.3 ev + 0.5 codes.

## Stages per fold (train documents only unless stated)
1. SFT: LoRA r=16, alpha=32 on q,k,v,o,gate,up,down projections; lr 2e-4; 6 epochs; batch 8; completion-only loss.
   Merge the adapter into the base weights; this merged model is the reference policy for stages 4-6.
2. Candidates: 16 samples per document at temperature 1.3 (max 24 new tokens), plus the consensus target for train
   documents. Distinct completions are scored with the rubric. Preference pairs = all pairs of distinct candidates of the
   same document whose total reward differs by at least 0.05, at most 6 pairs per document (random, seeded).
   The same sampling on test documents gives held-out pairs (no consensus target added).
3. Reward model (multi-category): Qwen2.5-0.5B with LoRA r=8 and three linear heads (format, ev, codes) on the last
   token of prompt+completion. Bradley-Terry loss per head on pairs whose category score differs; 3 epochs, lr 1e-4.
   Total score uses the rubric weights. Held-out metrics on test-document pairs: pairwise accuracy per category and
   total; Spearman correlation between predicted and rubric total over test candidates. Baseline scorer: completion
   log-likelihood under the SFT model.
4. DPO (TRL DPOTrainer): fresh LoRA r=16 on the merged SFT model, beta 0.1, lr 1e-4, 2 epochs, batch 8.
5. GRPO with the rubric reward (TRL GRPOTrainer): fresh LoRA r=16 on the merged SFT model, 8 generations per prompt,
   lr 1e-4, 3 epochs, batch of 4 prompts x 8 generations, max 24 new tokens, temperature 1.0.
6. GRPO with the learned reward model's total score as the only reward (no labels at reward time). Same settings.
7. Evaluation on test documents, greedy decoding, for SFT, DPO, GRPO-rubric, GRPO-RM: valid-format rate, mean rubric
   reward, per-code kappa and F1 on observed labels (pooled out-of-fold), macro averages over codes with a defined metric.

## Comparisons and rules (fixed)
- Primary metric: pooled out-of-fold macro kappa. A method "improves on SFT" only if the paired document bootstrap
  (2,000 resamples) 95% interval of the macro-kappa difference excludes zero.
- Reward model "works" if held-out total pairwise accuracy is above the SFT log-likelihood baseline with a paired
  bootstrap 95% interval (by document) excluding zero.
- Reference numbers from that earlier experiment (classification heads, 3 seeds; not in this repository): LoRA 0.205,
  TF-IDF 0.270, frozen Qwen 0.336, LLM-LLM 0.895. They use different model heads; quoted for context only.

## Hardware and software
Single Apple M3 Ultra, PyTorch MPS backend, FP32. TRL 1.18.0, transformers 5.10.2, peft 0.21.3. One machine, no cluster.

## Not shown
Human preference labels, agent trajectories, production traces, multi-GPU or cloud training, large models.
All negative or null results are reported.
