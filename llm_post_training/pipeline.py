"""Per-fold pipeline: SFT -> candidates/pairs -> reward model -> DPO -> GRPO (rubric) -> GRPO (reward model).

Usage: python pipeline.py --fold K --stages sft,cand,rm,dpo,grpo,grporm
Every stage caches its output under tmp/llm_post_training/fold{K}/ and is skipped if the output exists.
"""
from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np, torch
from torch import nn
from common import BASE, CATS, CODES, MISSING, W, TMP, folds, load, parse, prompt, reward, target

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MAXLEN = 720
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def tok_load(path=BASE):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(path)
    if tk.pad_token is None:
        tk.pad_token = tk.eos_token
    return tk


def lm_load(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(DEV).eval()


def lora_cfg(r=16):
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, bias="none", target_modules=LORA_MODULES,
                      task_type="CAUSAL_LM")


@torch.no_grad()
def generate(model, tk, prompts, n=1, sample=False, temperature=1.0, bs=8, max_new=24):
    """Return list (per prompt) of n decoded completions."""
    tk.padding_side = "left"
    out = []
    for i in range(0, len(prompts), bs):
        enc = tk(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN,
                 add_special_tokens=False).to(DEV)
        kw = dict(max_new_tokens=max_new, pad_token_id=tk.pad_token_id, eos_token_id=tk.eos_token_id)
        if sample:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=n)
        else:
            kw.update(do_sample=False)
        g = model.generate(**enc, **kw)
        if sample and i % 40 == 0:
            print(f'  gen {i}/{len(prompts)}', flush=True)
        new = g[:, enc["input_ids"].shape[1]:]
        txt = tk.batch_decode(new, skip_special_tokens=True)
        k = n if sample else 1
        for j in range(len(prompts[i:i + bs])):
            out.append([" " + t.strip().split("\n")[0].strip() for t in txt[j * k:(j + 1) * k]])
    tk.padding_side = "right"
    return out


@torch.no_grad()
def loglik(model, tk, prompts, completions, bs=16):
    """Sum of token log-probabilities of completion (+eos) given prompt."""
    res = []
    for i in range(0, len(prompts), bs):
        P = [tk(p, add_special_tokens=False)["input_ids"][-(MAXLEN - 40):] for p in prompts[i:i + bs]]
        C = [tk(c + tk.eos_token, add_special_tokens=False)["input_ids"][:40] for c in completions[i:i + bs]]
        L = max(len(p) + len(c) for p, c in zip(P, C))
        ids = torch.full((len(P), L), tk.pad_token_id); att = torch.zeros((len(P), L), dtype=torch.long)
        cm = torch.zeros((len(P), L))
        for j, (p, c) in enumerate(zip(P, C)):
            ids[j, :len(p) + len(c)] = torch.tensor(p + c); att[j, :len(p) + len(c)] = 1
            cm[j, len(p):len(p) + len(c)] = 1
        ids, att, cm = ids.to(DEV), att.to(DEV), cm.to(DEV)
        lp = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        tgt = ids[:, 1:]
        tl = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * cm[:, 1:]
        res += tl.sum(1).cpu().tolist()
    return res


# ---------------------------------------------------------------- stages
def stage_sft(fd, lab, txt, tr, te, seed):
    out = fd / "sft_merged"
    if (out / "config.json").exists():
        return
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    seed_all(seed)
    ids = [d for d in tr if lab.loc[d, "EV"] != MISSING]
    ds = Dataset.from_dict({"prompt": [prompt(txt[d]) for d in ids],
                            "completion": [target(lab.loc[d].replace(MISSING, 0)) for d in ids]})
    cfg = SFTConfig(output_dir=str(fd / "sft_run"), learning_rate=2e-4, num_train_epochs=6,
                    per_device_train_batch_size=8, max_length=MAXLEN, completion_only_loss=True,
                    logging_steps=10, save_strategy="no", report_to="none", seed=seed, warmup_ratio=0.05,
                    lr_scheduler_type="linear", model_init_kwargs={"dtype": torch.float32})
    t0 = time.time()
    tr_ = SFTTrainer(model=BASE, args=cfg, train_dataset=ds, peft_config=lora_cfg(16), processing_class=tok_load())
    tr_.train()
    m = tr_.model.merge_and_unload()
    m.save_pretrained(out); tok_load().save_pretrained(out)
    json.dump({"n_train": len(ids), "seconds": time.time() - t0, "device": str(next(m.parameters()).device),
               "log": tr_.state.log_history[-3:]}, open(fd / "sft_info.json", "w"), indent=1)
    del tr_, m; torch.mps.empty_cache() if DEV == "mps" else None


def stage_cand(fd, lab, txt, tr, te, seed):
    if (fd / "cand.json").exists():
        return
    seed_all(seed + 1)
    tk = tok_load(fd / "sft_merged"); m = lm_load(fd / "sft_merged")
    rng = random.Random(seed + 2)
    res = {"train": {}, "test": {}, "pairs_train": [], "pairs_test": []}
    for split, ids in (("train", tr), ("test", te)):
        ids = [d for d in ids if lab.loc[d, "EV"] != MISSING]
        ps = [prompt(txt[d]) for d in ids]
        samp = generate(m, tk, ps, n=16, sample=True, temperature=1.3, bs=4)
        greedy = generate(m, tk, ps)
        for d, s, g in zip(ids, samp, greedy):
            cands = list(dict.fromkeys(s))
            if split == "train":
                t = target(lab.loc[d].replace(MISSING, 0))
                if t not in cands:
                    cands.append(t)
            sc = {c: reward(c, lab.loc[d]) for c in cands}
            res[split][d] = {"samples": s, "greedy": g[0], "cands": sc}
            prs = [(a, b) for i, a in enumerate(cands) for b in cands[i + 1:]
                   if abs(sc[a]["total"] - sc[b]["total"]) >= 0.05]
            rng.shuffle(prs)
            for a, b in prs[:6]:
                ch, rj = (a, b) if sc[a]["total"] > sc[b]["total"] else (b, a)
                res["pairs_" + split].append({"doc": d, "chosen": ch, "rejected": rj})
    json.dump(res, open(fd / "cand.json", "w"))
    # SFT log-likelihood baseline scores for every test candidate
    rows = [(d, c) for d, v in res["test"].items() for c in v["cands"]]
    ll = loglik(m, tk, [prompt(txt[d]) for d, _ in rows], [c for _, c in rows])
    json.dump([{"doc": d, "cand": c, "sft_ll": x} for (d, c), x in zip(rows, ll)], open(fd / "test_ll.json", "w"))
    del m; torch.mps.empty_cache() if DEV == "mps" else None


class RM(nn.Module):
    """Qwen backbone (LoRA r=8) with three linear heads on the last token."""
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        from peft import LoraConfig, get_peft_model
        base = AutoModel.from_pretrained(BASE, dtype=torch.float32)
        self.body = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                                                    target_modules=LORA_MODULES))
        self.head = nn.Linear(base.config.hidden_size, len(CATS))

    def forward(self, ids, att):
        h = self.body(input_ids=ids, attention_mask=att).last_hidden_state
        last = h[torch.arange(h.shape[0], device=h.device), att.sum(1) - 1]
        return self.head(last)


def rm_encode(tk, prompts, completions):
    P = [tk(p, add_special_tokens=False)["input_ids"][-(MAXLEN - 40):] for p in prompts]
    C = [tk(c + tk.eos_token, add_special_tokens=False)["input_ids"][:40] for c in completions]
    L = max(len(p) + len(c) for p, c in zip(P, C))
    ids = torch.full((len(P), L), tk.pad_token_id); att = torch.zeros((len(P), L), dtype=torch.long)
    for j, (p, c) in enumerate(zip(P, C)):
        ids[j, :len(p) + len(c)] = torch.tensor(p + c); att[j, :len(p) + len(c)] = 1
    return ids.to(DEV), att.to(DEV)


@torch.no_grad()
def rm_score(rm, tk, prompts, completions, bs=16):
    rm.eval(); out = []
    for i in range(0, len(prompts), bs):
        ids, att = rm_encode(tk, prompts[i:i + bs], completions[i:i + bs])
        out.append(rm(ids, att).float().cpu())
    return torch.cat(out).numpy()


def rm_load(fd):
    rm = RM()
    sd = torch.load(fd / "rm.pt", map_location="cpu")
    rm.load_state_dict(sd, strict=False)
    return rm.to(DEV).eval()


def stage_rm(fd, lab, txt, tr, te, seed):
    if (fd / "rm_eval.json").exists():
        return
    seed_all(seed + 3)
    cand = json.load(open(fd / "cand.json")); tk = tok_load()
    pairs = cand["pairs_train"]
    rm = RM().to(DEV)
    params = [{"params": [p for n, p in rm.body.named_parameters() if p.requires_grad], "lr": 1e-4},
              {"params": rm.head.parameters(), "lr": 1e-3}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    t0 = time.time(); bs = 8; losses = []
    for ep in range(3):
        rm.train(); order = list(range(len(pairs))); random.shuffle(order)
        for i in range(0, len(order), bs):
            b = [pairs[j] for j in order[i:i + bs]]
            ps = [prompt(txt[x["doc"]]) for x in b]
            sa = [cand["train"][x["doc"]]["cands"][x["chosen"]] for x in b]
            sb = [cand["train"][x["doc"]]["cands"][x["rejected"]] for x in b]
            ia, aa = rm_encode(tk, ps, [x["chosen"] for x in b]); ib, ab = rm_encode(tk, ps, [x["rejected"] for x in b])
            diff = rm(ia, aa) - rm(ib, ab)                                   # (B, 3)
            ya = torch.tensor([[s[c] for c in CATS] for s in sa]); yb = torch.tensor([[s[c] for c in CATS] for s in sb])
            mask = (ya != yb).float().to(DEV); y = (ya > yb).float().to(DEV)
            loss = (nn.functional.binary_cross_entropy_with_logits(diff, y, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    sd = {k: v.cpu() for k, v in rm.state_dict().items() if "lora_" in k or k.startswith("head.")}
    torch.save(sd, fd / "rm.pt")
    # held-out scores for all test candidates
    rows = [(d, c) for d, v in cand["test"].items() for c in v["cands"]]
    S = rm_score(rm, tk, [prompt(txt[d]) for d, _ in rows], [c for _, c in rows])
    wv = np.array([W[c] for c in CATS])
    json.dump({"n_pairs_train": len(pairs), "seconds": time.time() - t0, "loss_first": float(np.mean(losses[:10])),
               "loss_last": float(np.mean(losses[-10:])),
               "scores": [{"doc": d, "cand": c, **{k: float(s) for k, s in zip(CATS, S[i])},
                           "total": float(S[i] @ wv)} for i, (d, c) in enumerate(rows)]},
              open(fd / "rm_eval.json", "w"))
    del rm; torch.mps.empty_cache() if DEV == "mps" else None


def eval_greedy(model, tk, lab, txt, te, path, extra=None):
    ids = [d for d in te if lab.loc[d, "EV"] != MISSING]
    g = generate(model, tk, [prompt(txt[d]) for d in ids])
    json.dump({"greedy": {d: x[0] for d, x in zip(ids, g)}, **(extra or {})}, open(path, "w"), indent=0)


def stage_dpo(fd, lab, txt, tr, te, seed):
    if (fd / "dpo_out.json").exists():
        return
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    seed_all(seed + 4)
    cand = json.load(open(fd / "cand.json")); pairs = cand["pairs_train"]
    ds = Dataset.from_dict({"prompt": [prompt(txt[p["doc"]]) for p in pairs],
                            "chosen": [p["chosen"] for p in pairs], "rejected": [p["rejected"] for p in pairs]})
    cfg = DPOConfig(output_dir=str(fd / "dpo_run"), beta=0.1, learning_rate=1e-4, num_train_epochs=2,
                    per_device_train_batch_size=8, max_length=MAXLEN, logging_steps=10, save_strategy="no",
                    report_to="none", seed=seed, warmup_ratio=0.05, model_init_kwargs={"dtype": torch.float32})
    t0 = time.time()
    t = DPOTrainer(model=str(fd / "sft_merged"), args=cfg, train_dataset=ds, peft_config=lora_cfg(16),
                   processing_class=tok_load(fd / "sft_merged"))
    t.train()
    eval_greedy(t.model.eval(), tok_load(fd / "sft_merged"), lab, txt, te, fd / "dpo_out.json",
                {"n_pairs": len(pairs), "seconds": time.time() - t0, "log": t.state.log_history[-3:]})
    del t; torch.mps.empty_cache() if DEV == "mps" else None


def _grpo(fd, lab, txt, tr, te, seed, reward_fn, name):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    seed_all(seed + 5)
    ids = [d for d in tr if lab.loc[d, "EV"] != MISSING]
    ds = Dataset.from_dict({"prompt": [prompt(txt[d]) for d in ids], "doc_id": ids})
    cfg = GRPOConfig(output_dir=str(fd / f"{name}_run"), learning_rate=1e-4, num_train_epochs=3,
                     per_device_train_batch_size=32, num_generations=8, max_completion_length=24, temperature=1.0,
                     logging_steps=5, save_strategy="no", report_to="none", seed=seed, warmup_ratio=0.05,
                     model_init_kwargs={"dtype": torch.float32})
    t0 = time.time()
    t = GRPOTrainer(model=str(fd / "sft_merged"), reward_funcs=reward_fn, args=cfg, train_dataset=ds,
                    peft_config=lora_cfg(16), processing_class=tok_load(fd / "sft_merged"))
    t.train()
    hist = [{k: h[k] for k in h if k in ("step", "reward", "loss", "completions/mean_length")}
            for h in t.state.log_history if "reward" in h]
    eval_greedy(t.model.eval(), tok_load(fd / "sft_merged"), lab, txt, te, fd / f"{name}_out.json",
                {"seconds": time.time() - t0, "reward_first": hist[:3], "reward_last": hist[-3:]})
    del t; torch.mps.empty_cache() if DEV == "mps" else None


def stage_grpo(fd, lab, txt, tr, te, seed):
    if (fd / "grpo_out.json").exists():
        return

    def rubric(prompts, completions, doc_id, **kw):
        return [reward(" " + c.strip().split("\n")[0].strip(), lab.loc[d])["total"] for c, d in zip(completions, doc_id)]
    _grpo(fd, lab, txt, tr, te, seed, rubric, "grpo")


def stage_grporm(fd, lab, txt, tr, te, seed):
    if (fd / "grporm_out.json").exists():
        return
    rm = rm_load(fd); tk = tok_load(); wv = np.array([W[c] for c in CATS])

    def learned(prompts, completions, **kw):
        cs = [" " + c.strip().split("\n")[0].strip() for c in completions]
        return (rm_score(rm, tk, list(prompts), cs) @ wv).tolist()
    _grpo(fd, lab, txt, tr, te, seed, learned, "grporm")


STAGES = {"sft": stage_sft, "cand": stage_cand, "rm": stage_rm, "dpo": stage_dpo, "grpo": stage_grpo,
          "grporm": stage_grporm}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--stages", default="sft,cand,rm,dpo,grpo,grporm")
    a = ap.parse_args()
    lab, txt = load()
    tr, te = folds(lab)[a.fold]
    fd = TMP / f"fold{a.fold}"; fd.mkdir(parents=True, exist_ok=True)
    for s in a.stages.split(","):
        t0 = time.time()
        print(f"[fold {a.fold}] stage {s} start, device {DEV}", flush=True)
        STAGES[s](fd, lab, txt, tr, te, seed=a.fold)
        print(f"[fold {a.fold}] stage {s} done in {time.time() - t0:.0f}s", flush=True)
