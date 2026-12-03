"""The answer parser, the rubric reward and the folds, on synthetic label rows (no data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm_post_training"))
from common import CODES, MISSING, SUB, W, folds, parse, prompt, reward, target, to_vec  # noqa: E402


def row(**on):
    """A consensus label row: every code 0 unless given."""
    return pd.Series({c: on.get(c, 0) for c in CODES})


def test_weights_sum_to_one_and_codes_are_ten():
    assert abs(sum(W.values()) - 1.0) < 1e-12
    assert len(CODES) == 10 and CODES[0] == "EV" and SUB == CODES[1:]


def test_target_lists_codes_in_codebook_order():
    assert target(row(EV=1, CODE=1, CAPACITY=1)) == " EV CAPACITY CODE"
    assert target(row()) == " NONE"
    assert target(row(EV=1)) == " EV"


def test_parse_accepts_none_and_code_lists():
    assert parse(" NONE") == (True, set())
    assert parse(" EV CODE") == (True, {"EV", "CODE"})
    assert parse("EV CODE<|endoftext|>") == (True, {"EV", "CODE"})


def test_parse_reads_only_the_first_line():
    assert parse(" EV\nCAPACITY banana") == (True, {"EV"})


@pytest.mark.parametrize("answer", ["", " banana", " EV EV", " EV banana", " NONE EV", " ev", " CAPACITY",
                                    " CODE ROUTE"])
def test_parse_rejects_malformed_answers(answer):
    # empty, unknown token, repeated code, NONE mixed with codes, wrong case, a code without EV
    assert parse(answer) == (False, set())


def test_the_consensus_answer_earns_the_full_reward():
    for r in (row(), row(EV=1), row(EV=1, CAPACITY=1, NOGARAGE=1)):
        got = reward(target(r), r)
        assert got == {"format": 1.0, "ev": 1.0, "codes": 1.0, "total": pytest.approx(1.0)}


def test_a_malformed_answer_earns_nothing():
    r = row(EV=1, CAPACITY=1)
    for answer in (" CAPACITY", " EV EV", " banana", ""):
        assert reward(answer, r) == {"format": 0.0, "ev": 0.0, "codes": 0.0, "total": 0.0}


def test_wrong_relevance_keeps_the_format_and_codes_credit():
    got = reward(" EV", row())                      # the question is not about EV charging
    assert got["format"] == 1.0 and got["ev"] == 0.0 and got["codes"] == 1.0
    assert got["total"] == pytest.approx(W["format"] + W["codes"])


def test_a_missed_positive_code_weighs_three_times_a_negative_one():
    r = row(EV=1, CAPACITY=1)
    missed = reward(" EV", r)                       # misses CAPACITY, right on the other eight
    assert missed["codes"] == pytest.approx(8 / 11)
    assert missed["total"] == pytest.approx(W["format"] + W["ev"] + W["codes"] * 8 / 11)
    extra = reward(" EV CAPACITY CODE", r)          # right on CAPACITY, wrong on CODE
    assert extra["codes"] == pytest.approx(10 / 11)


def test_masked_codes_do_not_count():
    r = row(EV=1, CAPACITY=1)
    r["CODE"] = MISSING
    assert reward(" EV CAPACITY", r)["codes"] == 1.0
    assert reward(" EV CAPACITY CODE", r)["codes"] == 1.0      # CODE is not scored either way
    assert reward(" EV CODE", r)["codes"] == pytest.approx(7 / 10)


def test_all_codes_masked_gives_full_codes_credit():
    r = row(EV=1)
    r[SUB] = MISSING
    assert reward(" EV", r)["codes"] == 1.0


def test_to_vec_follows_codebook_order():
    ok, v = to_vec(" EV ROUTE")
    assert ok and v == [int(c in ("EV", "ROUTE")) for c in CODES]
    ok, v = to_vec(" ROUTE")
    assert not ok and v == [0] * len(CODES)


def test_prompt_cuts_the_text_and_ends_with_the_answer_cue():
    p = prompt("x" * 5000)
    assert p.endswith("\nANSWER:") and p.count("x") == 1600
    assert all(c in p for c in CODES)


def synthetic_labels(n=240, seed=0):
    rng = np.random.default_rng(seed)
    lab = pd.DataFrame(0, index=[f"S{i:03d}" for i in range(n)], columns=CODES)
    lab["EV"] = (rng.random(n) < 0.42).astype(int)
    for c, share in zip(SUB, (0.3, 0.25, 0.35, 0.65, 0.17, 0.05, 0.23, 0.08, 0.14)):
        lab[c] = ((rng.random(n) < share) & (lab.EV == 1)).astype(int)
    return lab


def test_folds_partition_the_questions_and_are_deterministic():
    lab = synthetic_labels()
    f = folds(lab)
    assert len(f) == 5
    tests = [set(te) for _, te in f]
    assert sum(len(t) for t in tests) == len(lab) and set().union(*tests) == set(lab.index)
    for tr, te in f:
        assert not set(tr) & set(te) and len(tr) + len(te) == len(lab)
    again = folds(lab)
    assert all(list(a[1]) == list(b[1]) for a, b in zip(f, again))


def test_folds_spread_the_relevant_questions_evenly():
    lab = synthetic_labels()
    per_fold = [int(lab.loc[te, "EV"].sum()) for _, te in folds(lab)]
    assert max(per_fold) - min(per_fold) <= 2
