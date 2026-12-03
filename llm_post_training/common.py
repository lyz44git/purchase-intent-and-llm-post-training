"""Data, prompt, parser and rubric reward.

The coded sample (two coders' label files and the question texts) is read from a local folder and is not part of
this repository; see "Data sources and terms" in the README."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("CODED_SAMPLE_DIR", REPO / "data_raw" / "coded_sample"))
TMP = Path(os.environ.get("LLM_TMP", REPO / "tmp" / "llm_post_training"))
OUT = Path(os.environ.get("LLM_OUT", REPO / "results" / "llm_post_training"))
CODES = ["EV", "CAPACITY", "SHARE", "ROUTE", "CODE", "OLDHOME", "SHARED", "COST", "LOWPOWER", "NOGARAGE"]
SUB = CODES[1:]
MISSING = -1
BASE = "Qwen/Qwen2.5-0.5B"
W = {"format": 0.2, "ev": 0.3, "codes": 0.5}
CATS = ["format", "ev", "codes"]
INSTR = ("Code this question for obstacles to charging an electric vehicle at home.\n"
         "Codes: " + " ".join(CODES) + ". List the codes that apply, or NONE. Other codes need EV.\n")


def _coder(c):
    d = pd.concat([pd.read_csv(SRC / f"coder_{c}_batch{i}.csv", dtype={"doc_id": str}) for i in (1, 2)])
    d.columns = d.columns.str.strip()
    d = d.set_index("doc_id").sort_index()
    d.loc[d.EV == 0, SUB] = 0
    return d


def load():
    import duckdb
    a, b = _coder("A"), _coder("B")
    assert a.index.equals(b.index) and len(a) == 240
    lab = a.where(a == b, MISSING).astype(int)
    lab.loc[lab.EV == MISSING, CODES] = MISSING
    t = duckdb.sql(f"""SELECT doc_id, title, text FROM read_parquet('{SRC / "sample.parquet"}') WHERE "set"='coding'""").df()
    t = t.set_index("doc_id").loc[lab.index]
    txt = "TITLE: " + t.title + "\nTEXT: " + t.text
    return lab, txt


def folds(lab, seed=0):
    from sklearn.model_selection import StratifiedKFold
    rare = ["OLDHOME", "LOWPOWER", "NOGARAGE", "SHARED"]
    key = np.where(lab.EV == 1, np.where((lab[rare] == 1).any(axis=1), 2, 1), 0)
    ids = lab.index.to_numpy()
    sp = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return [(ids[tr], ids[te]) for tr, te in sp.split(ids, key)]


def prompt(text: str) -> str:
    return INSTR + text[:1600] + "\nANSWER:"


def target(row) -> str:
    on = [c for c in CODES if row[c] == 1]
    return " " + (" ".join(on) if on else "NONE")


def parse(completion: str):
    """Return (valid, set_of_codes)."""
    s = completion.replace("<|endoftext|>", "").strip().split("\n")[0].strip()
    toks = s.split()
    if toks == ["NONE"]:
        return True, set()
    if not toks or any(t not in CODES for t in toks) or len(set(toks)) != len(toks):
        return False, set()
    st = set(toks)
    if "EV" not in st:  # subordinate code without EV breaks the gate rule
        return False, set()
    return True, st


def reward(completion: str, row) -> dict:
    """Rubric scores; row is the consensus label row (EV must be observed)."""
    ok, st = parse(completion)
    if not ok:
        return {"format": 0.0, "ev": 0.0, "codes": 0.0, "total": 0.0}
    ev = float(int("EV" in st) == int(row["EV"]))
    num = den = 0.0
    for c in SUB:
        if row[c] == MISSING:
            continue
        w = 3.0 if row[c] == 1 else 1.0
        den += w
        num += w * float(int(c in st) == int(row[c]))
    codes = num / den if den else 1.0
    return {"format": 1.0, "ev": ev, "codes": codes, "total": W["format"] + W["ev"] * ev + W["codes"] * codes}


def to_vec(completion: str):
    ok, st = parse(completion)
    return ok, [int(c in st) for c in CODES]
