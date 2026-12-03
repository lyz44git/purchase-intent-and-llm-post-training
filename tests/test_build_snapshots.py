"""Run purchase_intent/build.py on a small synthetic event log and compare its snapshots with a direct recomputation.

No real data are needed: the log is generated here and written to a temporary folder.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
DAY = 86_400_000
T0 = int(pd.Timestamp("2015-05-03").value // 1_000_000)        # a Sunday, like the first day of the real log
CODE = {"view": 0, "addtocart": 1, "transaction": 2}


def synthetic_events(seed=7, visitors=400, days=120):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(visitors):
        for _ in range(int(rng.integers(1, 6))):                      # a few visits per visitor
            start = T0 + int(rng.integers(0, days * DAY))
            n = int(rng.integers(1, 9))
            gaps = np.cumsum(rng.integers(1_000, 50 * 60_000, n))     # some gaps above 30 minutes, some below
            for t in start + gaps:
                rows.append((int(t), v, rng.choice(["view", "addtocart", "transaction"], p=[0.85, 0.10, 0.05]),
                             int(rng.integers(1, 60))))
    d = pd.DataFrame(rows, columns=["timestamp", "visitorid", "event", "itemid"])
    d = d[d.timestamp <= T0 + days * DAY]
    d["transactionid"] = np.where(d.event == "transaction", np.arange(len(d)).astype(str), "")
    return d.sample(frac=1.0, random_state=seed).reset_index(drop=True)   # the raw file is not sorted by visitor


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("purchase_intent")
    ev = synthetic_events()
    ev.to_csv(tmp / "events.csv", index=False)
    env = {**os.environ, "RETAILROCKET_EVENTS": str(tmp / "events.csv"), "PURCHASE_INTENT_TMP": str(tmp / "tmp"),
           "PURCHASE_INTENT_OUT": str(tmp / "out")}
    run = subprocess.run([sys.executable, str(REPO / "purchase_intent" / "build.py")], env=env, capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    snap = pd.read_parquet(tmp / "tmp" / "snapshots.parquet")
    arrays = np.load(tmp / "tmp" / "events.npz")
    summary = json.load(open(tmp / "out" / "build_summary.json"))
    return ev, snap, arrays, summary


def ms(date):
    return int(pd.Timestamp(date).value // 1_000_000)


def test_cutoffs_are_mondays_with_full_history_and_outcome_windows(built):
    ev, snap, _, summary = built
    t_min, t_max = ev.timestamp.min(), ev.timestamp.max()
    cut = {k: [ms(d) for d in v] for k, v in summary["cutoffs"].items()}
    for T in sum(cut.values(), []):
        assert pd.Timestamp(T, unit="ms").dayofweek == 0 and T % DAY == 0
        assert T - 28 * DAY >= t_min and T + 14 * DAY <= t_max
    assert len(cut["test"]) == 2 and cut["train"] and cut["val"]
    assert cut["test"][1] + 7 * DAY + 14 * DAY > t_max            # the test cutoffs are the last usable ones
    assert sorted(snap["T"].unique()) == sorted(sum(cut.values(), []))


def test_outcome_windows_of_one_split_end_before_the_next_split(built):
    _, snap, _, summary = built
    cut = {k: [ms(d) for d in v] for k, v in summary["cutoffs"].items()}
    assert max(cut["train"]) + 14 * DAY <= min(cut["val"])
    assert max(cut["val"]) + 14 * DAY <= min(cut["test"])
    assert snap.groupby("T").split.nunique().max() == 1


def test_summary_counts_match_the_log_and_the_snapshots(built):
    ev, snap, _, summary = built
    assert summary["events"] == len(ev) and summary["visitors"] == ev.visitorid.nunique()
    for r in summary["summary"]:
        s = snap[snap.split == r["split"]]
        assert (r["rows"], r["buyers"], r["visitors"]) == (len(s), int(s.y.sum()), s.visitor.nunique())


def recompute(ev, T):
    """Every snapshot column for cutoff T, computed visitor by visitor from the raw log."""
    out = {}
    for v, g in ev.groupby("visitorid"):
        g = g.sort_values("timestamp")
        ts, e = g.timestamp.to_numpy(), g.event.map(CODE).to_numpy()
        h = ts <= T
        if not h.any() or ts[h].max() <= T - 28 * DAY:
            continue                                                  # not active in the 28 days before T
        txn = ts[h & (e == 2)]
        starts = np.r_[True, np.diff(ts) > 30 * 60_000]
        r = {"n_hist": int(h.sum()),
             "y": int(((ts > T) & (ts <= T + 14 * DAY) & (e == 2)).any()),
             "days_since_last": (T - ts[h].max()) / DAY,
             "never_bought": int(len(txn) == 0),
             "days_since_txn": (T - txn.max()) / DAY if len(txn) else 999.0,
             "sessions": int((h & starts).sum()),
             "items": g.itemid[h].nunique(),
             "active_days": len(set(ts[h] // DAY)),
             "hour_share_0": float((((ts[h] // 3_600_000) % 24) < 6).mean()),
             "history": ts[h]}
        for name, w in (("7", 7), ("28", 28), ("all", 10_000)):
            for k, nm in enumerate(("view", "cart", "txn")):
                r[f"{nm}_{name}"] = int((h & (ts > T - w * DAY) & (e == k)).sum())
        out[v] = r
    return out


def test_every_snapshot_row_matches_a_direct_recomputation(built):
    ev, snap, arrays, _ = built
    ts_sorted = arrays["ts"]
    checked = 0
    for T, s in snap.groupby("T"):
        want = recompute(ev, int(T))
        assert set(s.visitor) == set(want)                           # the population at this cutoff
        for row in s.itertuples():
            w = want[row.visitor]
            for col in ("n_hist", "y", "never_bought", "sessions", "items", "active_days", "view_7", "cart_7",
                        "txn_7", "view_28", "cart_28", "txn_28", "view_all", "cart_all", "txn_all"):
                assert getattr(row, col) == w[col], (T, row.visitor, col)
            for col in ("days_since_last", "days_since_txn", "hour_share_0"):
                assert getattr(row, col) == pytest.approx(w[col]), (T, row.visitor, col)
            # the pointer the sequence models use selects exactly this visitor's events up to the cutoff
            assert np.array_equal(ts_sorted[row.end - row.n_hist:row.end], w["history"])
            checked += 1
    assert checked == len(snap) and checked > 1000


def test_the_label_uses_only_events_after_the_cutoff(built):
    ev, snap, _, _ = built
    assert snap.y.sum() > 0 and (snap.y == 0).sum() > 0
    T = int(snap["T"].max())
    later = ev[(ev.timestamp > T) & (ev.timestamp <= T + 14 * DAY) & (ev.event == "transaction")].visitorid
    s = snap[snap["T"] == T]
    assert set(s.visitor[s.y == 1]) == set(later) & set(s.visitor)
