"""Round 2, part 2 (design/analysis_plan_b_round2.md): repair arms for GRPO on the learned reward model.

Usage: python round2.py --fold K --arms 0,N,K,R

  0  round 1 learned reward, unchanged (replication, with the per-epoch record)
  N  each head's score passes through a logistic function before the rubric weights are applied
  K  round 1 learned reward with a KL coefficient of 0.04 towards the fine-tuned model
  R  as N, and after epochs 1 and 2 the reward model is trained one more epoch on its round 1 pairs plus new pairs
     sampled from the current policy

Reads the round 1 cache (tmp/llm_post_training/fold{K}/: merged fine-tuned model, candidates and pairs, reward model)
and does not write to it. Writes tmp/llm_post_training_round2/fold{K}/arm_{A}.json.
"""
from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np, torch
from torch import nn
from transformers import TrainerCallback
from common import CATS, MISSING, REPO, TMP, W, folds, load, prompt, reward
from pipeline import DEV, generate, lora_cfg, rm_encode, rm_load, rm_score, seed_all, tok_load

TMP2 = Path(os.environ.get("LLM_TMP_ROUND2", REPO / "tmp" / "llm_post_training_round2"))
ARMS = {"0": {"bounded": False, "beta": 0.0, "refresh": False},
        "N": {"bounded": True, "beta": 0.0, "refresh": False},
        "K": {"bounded": False, "beta": 0.04, "refresh": False},
        "R": {"bounded": True, "beta": 0.0, "refresh": True}}
FLAG_DROP, FLAG_MIN_ANSWERS = 0.05, 3
wv = np.array([W[c] for c in CATS])


def rm_train_epoch(rm, tk, pairs, scores, txt, seed):
    """One epoch of the round 1 reward-model training (Bradley-Terry loss per head) on the given pairs."""
    params = [{"params": [p for n, p in rm.body.named_parameters() if p.requires_grad], "lr": 1e-4},
              {"params": rm.head.parameters(), "lr": 1e-3}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    rng = random.Random(seed); order = list(range(len(pairs))); rng.shuffle(order)
    rm.train(); losses = []
    for i in range(0, len(order), 8):
        b = [pairs[j] for j in order[i:i + 8]]
        ps = [prompt(txt[x["doc"]]) for x in b]
        sa = [scores[(x["doc"], x["chosen"])] for x in b]; sb = [scores[(x["doc"], x["rejected"])] for x in b]
        ia, aa = rm_encode(tk, ps, [x["chosen"] for x in b]); ib, ab = rm_encode(tk, ps, [x["rejected"] for x in b])
        diff = rm(ia, aa) - rm(ib, ab)
        ya = torch.tensor([[s[c] for c in CATS] for s in sa]); yb = torch.tensor([[s[c] for c in CATS] for s in sb])
        mask = (ya != yb).float().to(DEV); y = (ya > yb).float().to(DEV)
        loss = (nn.functional.binary_cross_entropy_with_logits(diff, y, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    rm.eval()
    return float(np.mean(losses))


class EpochRecord(TrainerCallback):
    """After each epoch: greedy answers on training and held-out questions, the flag, and (arm R) the refresh."""
    def __init__(self, arm, cfg, fold, lab, txt, tr_ids, te_ids, cand, rm, tk_rm, tk_pol):
        self.arm, self.cfg, self.fold, self.lab, self.txt = arm, cfg, fold, lab, txt
        self.tr_ids, self.te_ids, self.cand, self.rm, self.tk_rm, self.tk_pol = tr_ids, te_ids, cand, rm, tk_rm, tk_pol
        sft = [reward(cand["train"][d]["greedy"], lab.loc[d])["total"] for d in tr_ids]
        self.sft_train_reward = float(np.mean(sft))
        self.epochs, self.flag_epoch = [], None
        self.pairs = list(cand["pairs_train"])
        self.scores = {(d, c): s for d, v in cand["train"].items() for c, s in v["cands"].items()}
        self.rng = random.Random(fold + 20)

    def on_epoch_end(self, args, state, control, model=None, **kw):
        ep = len(self.epochs) + 1
        was_training = model.training
        model.eval()
        g_tr = [x[0] for x in generate(model, self.tk_pol, [prompt(self.txt[d]) for d in self.tr_ids])]
        g_te = [x[0] for x in generate(model, self.tk_pol, [prompt(self.txt[d]) for d in self.te_ids])]
        r_tr = float(np.mean([reward(a, self.lab.loc[d])["total"] for a, d in zip(g_tr, self.tr_ids)]))
        n_ans = len(set(a.strip() for a in g_tr))
        flag = (r_tr < self.sft_train_reward - FLAG_DROP) or (n_ans < FLAG_MIN_ANSWERS)
        if flag and self.flag_epoch is None:
            self.flag_epoch = ep
        rec = {"epoch": ep, "train_mean_rubric_reward": r_tr, "train_distinct_answers": n_ans, "flag": bool(flag),
               "held_out": dict(zip(self.te_ids, g_te))}
        if self.cfg["refresh"] and ep < args.num_train_epochs:
            samp = generate(model, self.tk_pol, [prompt(self.txt[d]) for d in self.tr_ids], n=8, sample=True,
                            temperature=1.0, bs=4)
            new = []
            for d, s in zip(self.tr_ids, samp):
                cands = list(dict.fromkeys(s))
                sc = {c: reward(c, self.lab.loc[d]) for c in cands}
                self.scores.update({(d, c): v for c, v in sc.items()})
                prs = [(a, b) for i, a in enumerate(cands) for b in cands[i + 1:]
                       if abs(sc[a]["total"] - sc[b]["total"]) >= 0.05]
                self.rng.shuffle(prs)
                for a, b in prs[:6]:
                    ch, rj = (a, b) if sc[a]["total"] > sc[b]["total"] else (b, a)
                    new.append({"doc": d, "chosen": ch, "rejected": rj})
            self.pairs += new
            t0 = time.time()
            loss = rm_train_epoch(self.rm, self.tk_rm, self.pairs, self.scores, self.txt, seed=self.fold * 10 + ep)
            rec["refresh"] = {"new_pairs": len(new), "pairs_total": len(self.pairs), "rm_loss": loss,
                              "seconds": time.time() - t0,
                              "distinct_sampled_answers": len(set(c for s in samp for c in s))}
        self.epochs.append(rec)
        print(f"[fold {self.fold}] arm {self.arm} epoch {ep}: train rubric {r_tr:.3f} "
              f"(fine-tuned {self.sft_train_reward:.3f}), {n_ans} answers, flag {flag}", flush=True)
        if was_training:
            model.train()


def run_arm(arm, fold, lab, txt, tr, te):
    out = TMP2 / f"fold{fold}" / f"arm_{arm}.json"
    if out.exists():
        return
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    cfg = ARMS[arm]
    fd = TMP / f"fold{fold}"                                   # round 1 cache, read only
    cand = json.load(open(fd / "cand.json"))
    tr_ids = [d for d in tr if lab.loc[d, "EV"] != MISSING]
    te_ids = [d for d in te if lab.loc[d, "EV"] != MISSING]
    rm, tk_rm, tk_pol = rm_load(fd), tok_load(), tok_load(fd / "sft_merged")
    tk_gen = tok_load(fd / "sft_merged")                       # its own tokenizer: generate() changes the padding side
    seed_all(fold + 5)                                         # as in round 1, after the reward model is loaded

    def learned(prompts, completions, **kw):
        cs = [" " + c.strip().split("\n")[0].strip() for c in completions]
        s = rm_score(rm, tk_rm, list(prompts), cs)
        if cfg["bounded"]:
            s = 1.0 / (1.0 + np.exp(-s))
        return (s @ wv).tolist()

    ds = Dataset.from_dict({"prompt": [prompt(txt[d]) for d in tr_ids], "doc_id": tr_ids})
    gc = GRPOConfig(output_dir=str(TMP2 / f"fold{fold}" / f"arm_{arm}_run"), learning_rate=1e-4, num_train_epochs=3,
                    per_device_train_batch_size=32, num_generations=8, max_completion_length=24, temperature=1.0,
                    beta=cfg["beta"], logging_steps=5, save_strategy="no", report_to="none", seed=fold,
                    warmup_ratio=0.05, model_init_kwargs={"dtype": torch.float32})
    rec = EpochRecord(arm, cfg, fold, lab, txt, tr_ids, te_ids, cand, rm, tk_rm, tk_gen)
    t0 = time.time()
    t = GRPOTrainer(model=str(fd / "sft_merged"), reward_funcs=learned, args=gc, train_dataset=ds,
                    peft_config=lora_cfg(16), processing_class=tk_pol, callbacks=[rec])
    t.train()
    hist = [{k: h[k] for k in h if k in ("step", "reward", "loss", "kl")} for h in t.state.log_history if "reward" in h]
    json.dump({"arm": arm, "settings": cfg, "seconds": time.time() - t0, "fine_tuned_train_rubric_reward": rec.sft_train_reward,
               "flag_epoch": rec.flag_epoch, "epochs": rec.epochs, "reward_first": hist[:3], "reward_last": hist[-3:]},
              open(out, "w"), indent=0)
    del t, rm
    if DEV == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arms", default="0,N,K,R")
    a = ap.parse_args()
    lab, txt = load()
    tr, te = folds(lab)[a.fold]
    (TMP2 / f"fold{a.fold}").mkdir(parents=True, exist_ok=True)
    for arm in a.arms.split(","):
        t0 = time.time()
        print(f"[fold {a.fold}] arm {arm} start, device {DEV}", flush=True)
        run_arm(arm, a.fold, lab, txt, tr, te)
        print(f"[fold {a.fold}] arm {arm} done in {time.time() - t0:.0f}s", flush=True)
