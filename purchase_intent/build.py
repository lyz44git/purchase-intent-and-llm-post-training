"""Build weekly snapshots (features, labels, sequence pointers) from events.csv. Raw data are read-only."""
from pathlib import Path
import json
import duckdb, numpy as np, pandas as pd

from paths import OUT, RAW, TMP

DAY = 86_400_000
ev = duckdb.sql(f"select timestamp ts, visitorid v, event e, itemid item from read_csv('{RAW}') order by v, ts").df()
ev["e"] = ev.e.map({"view": 0, "addtocart": 1, "transaction": 2}).astype(np.int8)
ts, v, e, item = ev.ts.to_numpy(), ev.v.to_numpy(), ev.e.to_numpy(), ev.item.to_numpy()
starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
vid = v[starts]
t_min, t_max = ts.min(), ts.max()

# Mondays 00:00 UTC
first_mon = (pd.Timestamp(t_min, unit="ms").normalize() + pd.offsets.Week(weekday=0))
mons = pd.date_range(first_mon, pd.Timestamp(t_max, unit="ms"), freq="7D")
cut = [int(m.value // 1_000_000) for m in mons]
usable = [T for T in cut if T - 28 * DAY >= t_min and T + 14 * DAY <= t_max]
test = usable[-2:]
val = [T for T in usable[-4:-2] if T + 14 * DAY <= test[0]]
train = [T for T in usable[:-4] if T + 14 * DAY <= usable[-4]]
split = {**{T: "train" for T in train}, **{T: "val" for T in val}, **{T: "test" for T in test}}
print({k: [str(pd.Timestamp(T, unit="ms").date()) for T in s] for k, s in (("train", train), ("val", val), ("test", test))})

new_v = np.r_[True, v[1:] != v[:-1]]
gap = np.r_[0, np.diff(ts)]
sess_start = new_v | (gap > 30 * 60_000)
hour = (ts // 3_600_000) % 24
rows = []
for T, sp in split.items():
    le = ts <= T
    cnt = np.add.reduceat(le.astype(np.int64), starts)
    has = cnt > 0
    end = starts + cnt                      # exclusive end pointer of history
    last_ts = np.where(has, ts[np.maximum(end - 1, 0)], -1)
    pop = has & (last_ts > T - 28 * DAY)
    fut = (ts > T) & (ts <= T + 14 * DAY)
    y = np.add.reduceat((fut & (e == 2)).astype(np.int64), starts) > 0
    f = {"visitor": vid, "T": T, "split": sp, "end": end, "n_hist": cnt, "y": y.astype(np.int8)}
    for name, w in (("7", 7), ("28", 28), ("all", 10_000)):
        win = le & (ts > T - w * DAY)
        for k, nm in enumerate(("view", "cart", "txn")):
            f[f"{nm}_{name}"] = np.add.reduceat((win & (e == k)).astype(np.int64), starts)
    f["days_since_last"] = (T - last_ts) / DAY
    lt = np.maximum.reduceat(np.where(le & (e == 2), ts, 0), starts)
    f["never_bought"] = (lt == 0).astype(np.int8)
    f["days_since_txn"] = np.where(lt > 0, (T - lt) / DAY, 999.0)
    f["sessions"] = np.add.reduceat((le & sess_start).astype(np.int64), starts)
    for b, (lo, hi) in enumerate(((0, 6), (6, 12), (12, 18), (18, 24))):
        f[f"hour_share_{b}"] = np.add.reduceat((le & (hour >= lo) & (hour < hi)).astype(np.int64), starts) / np.maximum(cnt, 1)
    d = pd.DataFrame(f)[pop]
    sub = ev.loc[le & np.repeat(pop, np.diff(np.r_[starts, len(v)])), ["v", "item", "ts"]]
    g = sub.assign(day=sub.ts // DAY).groupby("v").agg(items=("item", "nunique"), active_days=("day", "nunique"))
    d = d.merge(g, left_on="visitor", right_index=True, how="left")
    rows.append(d)
    print(sp, pd.Timestamp(T, unit="ms").date(), len(d), int(d.y.sum()), round(d.y.mean() * 100, 3), flush=True)
snap = pd.concat(rows, ignore_index=True)
snap.to_parquet(TMP / "snapshots.parquet")
np.savez(TMP / "events.npz", ts=ts, e=e, item=item.astype(np.int64))
summ = snap.groupby("split").agg(rows=("y", "size"), buyers=("y", "sum"), visitors=("visitor", "nunique")).reset_index()
json.dump({"cutoffs": {k: [str(pd.Timestamp(T, unit="ms").date()) for T in s] for k, s in (("train", train), ("val", val), ("test", test))},
           "summary": summ.to_dict("records"), "events": int(len(ts)), "visitors": int(len(vid))},
          open(OUT / "build_summary.json", "w"), indent=1)
print(summ)
