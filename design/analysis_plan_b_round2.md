# Plan B, round 2: why the learned reward was gamed, whether it can be repaired, and how good the labels are

Status: fixed by the commit that added this file, which is the record of its date and content. No round 2 model
had been run at that commit.

Date: 2026-12-03.

## Why a second round
In round 1, GRPO on the learned reward model raised its training reward while the macro kappa on held-out questions
fell from 0.310 to 0.032, and in four of five folds the policy gave one answer to every question. Round 1 shows that
this happened. It does not show why, or whether a change to the reward or the training would have prevented it.
Round 1 also measured every model against the consensus of two language-model coders; no person coded a question.

Three features of the round 1 setup are candidate causes. They were read from the code and the library defaults on
2026-12-03, with no model rerun:

1. **How the heads are combined.** The reward is 0.2, 0.3 and 0.5 times the raw scores of three heads trained on
   pairs. Raw scores have no common scale, so the rubric's weights do not set each head's share of the reward.
2. **No anchor to the starting policy.** GRPO ran with a KL coefficient of zero (the library default in TRL 1.18.0),
   so nothing held the policy near the fine-tuned model.
3. **Answers the reward model never saw.** It was trained only on answers sampled from the fine-tuned model, and
   was never shown the answers the policy moved to during training.

## What is already known (not blind)
The held-out questions of the five folds were used once in round 1. Round 2 uses the same 240 questions, labels,
folds and seeds. Cached from round 1 for each fold and reused unchanged: the merged fine-tuned model, the candidate
answers and pairs, and the reward model's weights. Every choice below is fixed before any round 2 run.

## Part 1. Diagnosis from round 1 outputs (no training)
1. For each fold and head: mean and standard deviation of the reward model's raw score over the held-out candidate
   answers, and each head's share of the variance of the total reward.
2. For each fold in which the policy collapsed: the share of held-out questions on which the reward model scores
   the collapsed answer above the fine-tuned model's greedy answer, beside the same share under the rubric.
3. How often each collapsed answer occurs among the answers the reward model was trained on.
4. DPO: the kinds of malformed answers it gives, and the make-up of its training pairs (share whose rejected answer
   is malformed; share whose chosen answer is the consensus target).
5. For the four round 1 methods, on the 100 held-out questions about EV charging only: macro kappa over the nine
   obstacle codes and the mean `codes` score of the rubric. Round 1's mean rubric reward is dominated by the 135
   questions for which `NONE` earns the full reward.

## Part 2. Repair arms
Each arm is GRPO from the cached fine-tuned model with the round 1 settings (TRL 1.18.0, LoRA rank 16, 8
generations per prompt, learning rate 1e-4, three epochs, temperature 1.0), changed only as stated.

| Arm | Reward | Change from round 1 | Cause it tests |
|---|---|---|---|
| 0 | Round 1 learned reward | None. A rerun with the per-epoch record below | Replication |
| N | 0.2·σ(format) + 0.3·σ(relevance) + 0.5·σ(codes), round 1 weights of the reward model | Each head's score passes through a logistic function before weighting | 1 |
| K | Round 1 learned reward | KL coefficient 0.04 towards the fine-tuned model, the value in [Shao et al. 2024](https://arxiv.org/abs/2402.03300) | 2 |
| R | As arm N | After epochs 1 and 2 the reward model is trained one more epoch on its round 1 pairs plus new pairs from the current policy | 3 |

New pairs in arm R: 8 answers per training question sampled from the current policy at temperature 1.0; distinct
answers scored by the rubric; pairs formed by the round 1 rule (rewards differ by at least 0.05, at most six pairs
per question, seeded). Arm R uses the labels of training questions when it forms pairs, as round 1 did when it
trained the reward model. No label of a held-out question is used in training in any arm.

**Per-epoch record (all arms).** After each epoch, the greedy answers to the training questions give the mean rubric
reward and the number of different answers. A **flag** is raised at the first epoch at which the mean rubric reward
is more than 0.05 below the fine-tuned model's on the same questions, or fewer than three different answers are
given. This is the labeled check that round 1 lacked. The policy saved at the last epoch before the flag is
evaluated as well (the fine-tuned model if the flag is raised after epoch 1).

## Metrics on held-out questions
As in round 1: macro kappa (primary), macro F1, valid-format rate, mean rubric reward, kappa by code; and, as added
after round 1, the number of different answers and the folds with one answer for every question. Differences from
supervised fine-tuning with 95% intervals from 2,000 paired bootstrap resamples of questions.

## Rules (fixed)
- **Repaired.** An arm repairs the learned reward if (a) in no fold does the policy give one answer to every
  held-out question, and (b) the 95% interval of its macro kappa minus that of supervised fine-tuning lies above
  −0.10. The margin is a judgment set in advance: it is about a third of the fine-tuned model's macro kappa and
  about a third of the fall seen in round 1 (−0.278).
- **Improves.** As in round 1: the 95% interval of the same difference is above zero.
- **The check.** For each arm, report the folds in which the flag was raised and the epoch. A collapse (two or
  fewer different answers on held-out questions) with no flag is a miss; a flag in a fold whose held-out macro
  kappa ends within 0.05 of the fine-tuned model's is a false alarm. Counts are reported without a pass rule.

Reading of the arms: N alone repairing points to cause 1, K to cause 2, R but not N to cause 3. If none repairs,
the conclusion is that at this size the learned reward cannot be the only reward. Three arms are compared with no
adjustment for the number of comparisons. Arm 0 is expected to reproduce round 1; if it does not, that is reported
first and the other arms are read with that in mind.

## Part 3. Human coding of 100 questions
The author codes 100 of the 240 questions with the codebook: the 40 on a coding sheet prepared on 2026-11-13 and not
yet filled, and 60 more drawn with seed 0 from the other coded questions so that the 100 hold 60 questions both
coders marked as about EV charging and 40 others. The sheet shows the title and text only: no coder labels and no
model answers. Coding is finished and saved before the author looks at any round 2 output.

Reported: kappa between the author and the coders' consensus, by code, with bootstrap intervals; and the kappa of
supervised fine-tuning, GRPO with the rubric reward and each round 2 arm against the author's labels on these
questions. No rule is attached. A code whose author-to-consensus kappa is below 0.60 is reported as not reliably
labeled, and a second macro kappa that leaves such codes out is shown beside the primary one.

## Outputs and bookkeeping
New code in `llm_post_training/round2.py`; results in `results/llm_post_training/results_round2.json`. Round 1 code,
results and README numbers are not changed. Question texts, labels and the author's codes stay outside the
repository; only aggregates are added. Any departure from this plan is listed in [`deviations.md`](deviations.md).
All results are reported, whatever their sign.

## Not in this round
Coding the other 598 pulled questions; a larger model; a rerun of DPO with other settings; a new rubric. Each would
change the task or the data and needs its own plan.

## Hardware and software
As in round 1: one Apple M3 Ultra, PyTorch MPS backend, TRL 1.18.0. In round 1 one GRPO run took about 15 minutes
per fold.
