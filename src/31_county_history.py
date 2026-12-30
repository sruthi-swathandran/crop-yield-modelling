"""
What does the satellite add to knowing how a county usually does?

    python src/31_county_history.py

Runs in the cropyield environment, a few minutes. No downloads.
Needs 11, 28, 29 and 30 to have run.

Reads   data/model_table.parquet, data/model_table_recent.parquet,
        data/predictions_irrigation.parquet,
        data/predictions_irrigation_future.parquet,
        data/predictions_robust.parquet, results/irrigation_share.csv
Writes  results/history_scores.csv, results/history_differences.csv
        results/history_by_group.csv, results/forward_only.csv
        results/intervals_future.csv, results/irrigation_two_way.csv
        results/predictions_history.csv, logs/county_history.log

WHY THIS EXISTS
---------------
An AI-assisted review of the finished project pointed out that every model
had been compared with a trend line, which gives all counties the same
yield. A fairer rival is each county's own past: its average distance
from the trend over the training years, added to the trend. It uses no
satellite data. The review also asked for the four other checks here.
Its author and I had seen approximate results before this script was
written, so nothing in it is a prediction made in advance.

THE PARTS
---------
1  County history, and its plain average with gradient boosting, on 2022
   to 2024 and inside the record wherever a county has past yields.
   With a state or district held out it has none, which is the case
   county history cannot help with at all.
2  Forward only: each season from 2014 predicted from earlier seasons.
   Holding out one year still trains on the years after it.
3  The 80% intervals of 26 and 27, on 2022 to 2024. Calibration rows or
   seasons are drawn ten times, because one draw can be lucky.
4  The irrigation comparisons with seasons and states both resampled, as
   25 does for the other findings. 29 and 30 resampled seasons only.

Intervals for 2022 to 2024 resample the eight states. Three seasons are
too few to resample, so they say nothing about seasons in general.
"""

import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")
oot = importlib.import_module("15_out_of_time")
con = importlib.import_module("27_conformal_intervals")
irr = importlib.import_module("29_irrigation_feature")

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
T, F = base.TARGET, base.FEATURES
B, SEED, DRAWS = 4000, 431, 10
FORWARD_FROM = 2014
KEYS = ["fips", "year"]


def history(train, test):
    """Trend plus the county's average departure from it. NaN for a
    county with no training yields."""
    line = base.trend(train)
    usual = (train[T] - line(train.year)).groupby(train.fips).mean()
    return line(test.year) + test.fips.map(usual).to_numpy()


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def two_way(d, cols, rng, seasons=True):
    """Bootstrap RMSEs for error columns, sharing draws between columns.
    A cell counts as often as its season and its state were both drawn."""
    years, states = np.sort(d.year.unique()), np.sort(d.state_alpha.unique())

    def draw(k):
        return np.stack([np.bincount(rng.integers(0, k, k), minlength=k)
                         for _ in range(B)])
    cy = draw(len(years)) if seasons else np.ones((B, len(years)))
    cs = draw(len(states))

    def grid(v):
        return (v.groupby([d.year, d.state_alpha]).sum().unstack(fill_value=0)
                .reindex(index=years, columns=states, fill_value=0).to_numpy(float))
    n = np.einsum("by,ys,bs->b", cy, grid(pd.Series(1.0, d.index)), cs)
    return {c: np.sqrt(np.einsum("by,ys,bs->b", cy, grid(d[c] ** 2), cs) / n)
            for c in cols}


def compare(d, pairs, boots, tags, rows):
    for a, b in pairs:
        est = rmse(d[a]) - rmse(d[b])
        lo, hi = np.percentile(boots[a] - boots[b], [2.5, 97.5])
        clear = "yes" if lo * hi > 0 else "no"
        print(f"    {a + ' minus ' + b:<38} {est:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]"
              f"  clear: {clear}")
        rows.append({**tags, "comparison": f"{a} minus {b}", "difference": est,
                     "lo95": lo, "hi95": hi, "clear": clear})


def part1(train, test, rng):
    print("\n=== 1. county history against the satellite ===")
    frames = {}
    f = pd.read_parquet(DATA / "predictions_irrigation_future.parquet")
    f = (f[f.scheme == "future"].assign(e=lambda x: x.y_pred - x.y_true)
         .pivot(index=KEYS, columns="model", values="e").reset_index())
    f = f.rename(columns={"gbm": "satellite", "gbm + share": "satellite + irrigation"})
    t = test[KEYS + ["state_alpha", T]].assign(history=history(train, test) - test[T])
    frames["2022 to 2024"] = t.merge(f, on=KEYS, validate="one_to_one")

    p = pd.read_parquet(DATA / "predictions_irrigation.parquet").rename(
        columns={"baseline": "satellite", "irrigated share": "satellite + irrigation"})
    for scheme, label in (("random", "random folds"), ("year", "year held out")):
        h = np.full(len(train), np.nan)
        for _, tr, te in base.folds(train, scheme):
            h[te] = history(train[tr], train[te]) - train[T][te]
        frames[label] = train[KEYS].assign(history=h).merge(
            p[p.scheme == scheme], on=KEYS, validate="one_to_one")
    y = frames["year held out"]
    frames["year held out, without 2012"] = y[y.year != 2012]
    frames["year held out, 2012 only"] = y[y.year == 2012]

    models = ["history", "satellite", "satellite + irrigation", "average",
              "average + irrigation"]
    pairs = [("satellite", "history"), ("average", "satellite"),
             ("average", "history"), ("average + irrigation", "average")]
    scores, diffs, groups, rows = [], [], [], []
    for label, d in frames.items():
        before = len(d)
        d = d.dropna(subset=["history"]).reset_index(drop=True)
        d["average"] = (d.history + d.satellite) / 2
        d["average + irrigation"] = (d.history + d["satellite + irrigation"]) / 2
        print(f"\n--- {label}: {len(d):,} county-years "
              f"({before - len(d)} dropped, no past yields) ---")
        for m in models:
            print(f"    {m:<24} RMSE {rmse(d[m]):5.1f}   bias {d[m].mean():+5.1f}")
            scores.append({"test": label, "model": m, "rmse": rmse(d[m]),
                           "bias": d[m].mean(), "n": len(d)})
        many = d.year.nunique() > 3
        compare(d, pairs, two_way(d, models, rng, seasons=many),
                {"test": label, "resampled": "seasons and states" if many
                 else "states"}, diffs)
        for by in ("state_alpha", "year"):
            for g, q in d.groupby(by):
                groups.append({"test": label, "by": by, "group": g, "n": len(q),
                               **{m: rmse(q[m]) for m in models}})
        if label in ("2022 to 2024", "year held out"):
            rows.append(d[KEYS + ["state_alpha", T] + models].assign(test=label))
    pd.DataFrame(scores).to_csv(RESULTS / "history_scores.csv", index=False)
    pd.DataFrame(diffs).to_csv(RESULTS / "history_differences.csv", index=False)
    groups = pd.DataFrame(groups)
    groups.to_csv(RESULTS / "history_by_group.csv", index=False)
    out = pd.concat(rows, ignore_index=True)
    for m in models:
        out[m] = out[m] + out[T]                 # errors back to predictions
    out.round(2).to_csv(RESULTS / "predictions_history.csv", index=False)
    for label in ("2022 to 2024", "year held out"):
        g = groups[groups.test == label]
        print(f"\n--- {label}, RMSE by state and season ---")
        print(g[["group", "n"] + models[:4]].round(1).to_string(index=False))


def part2(train, rng, t0):
    print(f"\n=== 2. forward only, {FORWARD_FROM} to {train.year.max()} ===")
    p = pd.read_parquet(DATA / "predictions_irrigation.parquet")
    p = p[p.scheme == "year"][KEYS + ["baseline"]]
    parts = []
    for y in range(FORWARD_FROM, train.year.max() + 1):
        tr, te = train[train.year < y], train[train.year == y]
        parts.append(te[KEYS + ["state_alpha"]].assign(
            satellite=np.asarray(rob.gbm(tr, te, F)[0]) - te[T],
            history=history(tr, te) - te[T]))
        print(f"    {y} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    d = pd.concat(parts, ignore_index=True).merge(p, on=KEYS, validate="one_to_one")
    d = d.rename(columns={"baseline": "satellite, later years too"})
    d["average"] = (d.history + d.satellite) / 2
    rows = []
    for label, q in (("all seasons", d), (f"without {FORWARD_FROM}",
                                          d[d.year != FORWARD_FROM])):
        # history has nothing for a county new to the record that season
        k = q.dropna(subset=["history"])
        print(f"  {label}: {len(q):,} county-years, {len(k):,} with past yields")
        for m, s in (("satellite, later years too", q), ("satellite", q),
                     ("satellite", k), ("history", k), ("average", k)):
            which = "all" if s is q else "with past yields"
            print(f"    {m:<28} {which:<17} RMSE {rmse(s[m]):5.1f}   "
                  f"bias {s[m].mean():+5.1f}")
            rows.append({"seasons": label, "model": m, "counties": which,
                         "rmse": rmse(s[m]), "bias": s[m].mean(), "n": len(s)})
    for y, q in d.groupby("year"):
        for m in ("satellite, later years too", "satellite", "history", "average"):
            s = q[m].dropna()
            rows.append({"seasons": y, "model": m, "counties": "available",
                         "rmse": rmse(s), "bias": s.mean(), "n": len(s)})
    pd.DataFrame(rows).to_csv(RESULTS / "forward_only.csv", index=False)


def part3(train, test, rng, t0):
    print("\n=== 3. 80% intervals on 2022 to 2024 ===")
    y = test[T].to_numpy()
    rows = []

    def add(method, draw, lo, hi):
        rows.append({"method": method, "draw": draw,
                     "coverage": np.mean((y >= lo) & (y <= hi)),
                     "below": np.mean(y < lo), "above": np.mean(y > hi),
                     "width": np.mean(hi - lo)})
    [(lo, hi)] = con.fit_pair(train, [test])
    add("raw quantiles", 0, lo, hi)
    years = np.sort(train.year.unique())
    for k in range(DRAWS):
        masks = {"calibrated on random rows": rng.random(len(train)) < con.CAL_FRACTION,
                 "calibrated on whole seasons": train.year.isin(
                     rng.choice(years, con.CAL_YEARS, replace=False)).to_numpy()}
        for method, cal in masks.items():
            (lc, hc), (lo, hi) = con.fit_pair(train[~cal], [train[cal], test])
            w = con.conformal_width(lc, hc, train[T].to_numpy()[cal])
            add(method, k, lo - w, hi + w)
        print(f"    draw {k + 1}/{DRAWS}, {(time.time() - t0) / 60:.1f} min", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "intervals_future.csv", index=False)
    for m, g in r.groupby("method", sort=False):
        print(f"  {m:<28} covered {g.coverage.mean():.1%} "
              f"(draws {g.coverage.min():.1%} to {g.coverage.max():.1%})   "
              f"yield below {g.below.mean():.1%}, above {g.above.mean():.1%}   "
              f"width {g.width.mean():.1f}")


def part4(train, rng):
    print("\n=== 4. irrigation comparisons, seasons and states resampled ===")
    t = irr.add_features(train)
    nbrs = rob.district_neighbours(t)
    p = pd.read_parquet(DATA / "predictions_irrigation.parquet").rename(
        columns={"baseline": "boosting", "irrigated share": "boosting + share"})
    old = pd.read_parquet(DATA / "predictions_robust.parquet")
    old = old[old.model == "ridge"].assign(ridge=lambda x: x.y_pred - x.y_true)
    rows = []
    for scheme in irr.SCHEMES:
        e = np.full(len(t), np.nan)
        for _, tr, te in rob.folds(t, scheme, nbrs):
            e[te] = np.asarray(rob.ridge(t[tr], t[te], F + ["irrigated_share"])) - t[T][te]
        d = (p[p.scheme == scheme].merge(t[KEYS].assign(**{"ridge + share": e}), on=KEYS)
             .merge(old[old.scheme == scheme][KEYS + ["ridge"]], on=KEYS))
        if len(d) != len(t) or d[["ridge", "ridge + share"]].isna().any().any():
            raise SystemExit(f"{scheme}: rows lost in the join")
        print(f"  {scheme}")
        cols = ["boosting", "boosting + share", "ridge", "ridge + share"]
        compare(d, [("boosting + share", "boosting"), ("ridge + share", "ridge"),
                    ("boosting", "ridge"), ("boosting + share", "ridge + share")],
                two_way(d, cols, rng), {"scheme": scheme}, rows)
    pd.DataFrame(rows).to_csv(RESULTS / "irrigation_two_way.csv", index=False)


def main() -> None:
    tee_to("county_history")
    t0 = time.time()
    train, test = base.load(), oot.load_recent()
    print(f"train {len(train):,} county-years, test {len(test):,} "
          f"in {test.fips.nunique()} counties")
    part1(train, test, np.random.default_rng(SEED))
    part2(train, np.random.default_rng(SEED + 1), t0)
    part3(train, test, np.random.default_rng(SEED + 2), t0)
    part4(train, np.random.default_rng(SEED + 3))
    print("\nnegative differences mean the first model has the lower error")
    print("written: seven tables in results/")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
