"""
What changes when split counties are measured in full?

    python src/35_split_effect.py

Runs in the cropyield environment, about 10 minutes, after
34_split_ndvi.py --join. Published tables and predictions are not touched.

Reads   data/ndvi_joined, results/split_check.csv, both yield files,
        data/predictions_irrigation.parquet, data/predictions_robust.parquet,
        data/predictions_irrigation_future.parquet
Writes  data/model_table_joined.parquet, data/model_table_recent_joined.parquet
        data/predictions_joined.parquet
        results/split_effect.csv, results/split_effect_seen.csv
        logs/split_effect.log

THE COMPARISON
--------------
"Before" is the first published predictions, kept in data/one_tile, where a county crossing a MODIS
tile edge was measured from one side. "After" repeats the same models,
settings and folds on features from the whole county. Scores are given
for every county, for the split counties, and for the rest. The rest have
identical features before and after, so their scores move only because
the training rows did.

PREDICTIONS, SET DOWN BEFORE RUNNING
------------------------------------
1  Every headline error moves by less than 0.3 bushels, because about one
   county in ten is split and corn on one side of a tile edge usually
   looks like corn on the other.
2  The split counties improve, most where the least of them was seen.
3  No comparison between holdout schemes or models changes direction.
"""

import importlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")
oot = importlib.import_module("15_out_of_time")
irr = importlib.import_module("29_irrigation_feature")
his = importlib.import_module("31_county_history")

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "data" / "one_tile"        # what 36 set aside before rebuilding
DATA, RESULTS = ROOT / "data", ROOT / "results"
T, F, S = base.TARGET, base.FEATURES, ["irrigated_share"]
KEYS = ["fips", "year"]
NEW, NEW_RECENT = DATA / "model_table_joined.parquet", DATA / "model_table_recent_joined.parquet"
MODELS = {"boosting": ("gbm", F), "boosting + irrigation": ("gbm", F + S),
          "ridge": ("ridge", F)}
SEED = 635


def build(years, yields, out):
    """07 on the joined NDVI, unchanged otherwise."""
    r = subprocess.run([sys.executable, str(ROOT / "src" / "07_features.py"),
                        "--years", years, "--ndvi-dir", str(DATA / "ndvi_joined"),
                        "--yields", str(DATA / yields), "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit("07 failed on the joined NDVI")
    print(f"  built {out.name}")


def same_rows(old, new, name):
    a, b = set(map(tuple, old[KEYS].to_numpy())), set(map(tuple, new[KEYS].to_numpy()))
    if a != b:
        raise SystemExit(f"{name}: {len(a - b)} rows lost and {len(b - a)} gained, so "
                         f"before and after are not comparable")


def errors(kind, train, test, cols):
    fit = (lambda: rob.gbm(train, test, cols)[0]) if kind == "gbm" else \
        (lambda: rob.ridge(train, test, cols))
    return np.asarray(fit()) - test[T].to_numpy()


def before():
    """Published errors in one long table: scheme, model, fips, year, before."""
    p = pd.read_parquet(OLD / "predictions_irrigation.parquet")
    parts = [p[KEYS + ["scheme"]].assign(model=m, before=p[c]) for c, m in
             (("baseline", "boosting"), ("irrigated share", "boosting + irrigation"))]
    r = pd.read_parquet(OLD / "predictions_robust.parquet")
    r = r[r.model == "ridge"]
    parts.append(r[KEYS + ["scheme"]].assign(model="ridge", before=r.y_pred - r.y_true))
    f = pd.read_parquet(OLD / "predictions_irrigation_future.parquet").replace(
        {"model": {"gbm": "boosting", "gbm + share": "boosting + irrigation"}})
    f = f[f.model.isin(MODELS)]
    parts.append(f[KEYS + ["scheme", "model"]].assign(before=f.y_pred - f.y_true))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    tee_to("split_effect")
    t0 = time.time()
    base.TABLE, oot.RECENT = OLD / "model_table.parquet", OLD / "model_table_recent.parquet"
    old_train, old_test = base.load(), oot.load_recent()
    print("--- features from whole counties ---")
    build("2008-2021", "nass_corn_yields.csv", NEW)
    build("2022-2024", "nass_corn_yields_recent.csv", NEW_RECENT)
    base.TABLE, oot.RECENT = NEW, NEW_RECENT
    train, test = base.load(), oot.load_recent()
    same_rows(old_train, train, "training table")
    same_rows(old_test, test, "test table")

    seen = (pd.read_csv(RESULTS / "split_check.csv", dtype={"fips": str})
            .drop_duplicates(KEYS).groupby("fips").seen.mean())
    for name, o, n in (("training", old_train, train), ("test", old_test, test)):
        j = o[KEYS + F].merge(n[KEYS + F], on=KEYS, suffixes=("_o", "_n"))
        moved = np.zeros(len(j), bool)
        for c in F:
            a, b = j[f"{c}_o"].to_numpy(float), j[f"{c}_n"].to_numpy(float)
            moved |= ~np.isclose(a, b, equal_nan=True, atol=1e-9)
        stray = moved & ~j.fips.isin(seen.index).to_numpy()
        if stray.any():
            raise SystemExit(f"{name}: {stray.sum()} rows changed in counties that are "
                             f"not split")
        d = (j.ndvi_peak_n - j.ndvi_peak_o)[j.fips.isin(seen.index)]
        print(f"  {name}: {moved.sum()} of {len(j):,} rows changed; peak NDVI in split "
              f"counties moved by {d.abs().mean():.4f} on average, {d.abs().max():.3f} at most")

    both = irr.add_features(pd.concat([train, test], ignore_index=True))
    train = both[both.year <= 2021].reset_index(drop=True)
    test = both[both.year >= 2022].reset_index(drop=True)
    nbrs = rob.district_neighbours(train)
    folds = {s: list(rob.folds(train, s, nbrs)) for s in irr.SCHEMES}
    total, done, parts = sum(map(len, folds.values())) + 9, 0, []
    print(f"\n--- refitting, {total} folds ---")
    for s, fl in folds.items():
        e = {m: np.full(len(train), np.nan) for m in MODELS}
        for _, tr, te in fl:
            for m, (kind, cols) in MODELS.items():
                e[m][te] = errors(kind, train[tr], train[te], cols)
            done += 1
        for m, v in e.items():
            parts.append(train[KEYS + ["state_alpha"]].assign(scheme=s, model=m, after=v))
        el = (time.time() - t0) / 60
        print(f"    {s:<14} {el:5.1f} min, ~{el / done * (total - done):4.1f} min left",
              flush=True)
    for s, held in (("future", [None]), ("future_state", sorted(test.state_alpha.unique()))):
        for st in held:
            tr = train if st is None else train[train.state_alpha != st]
            te = test if st is None else test[test.state_alpha == st]
            for m, (kind, cols) in MODELS.items():
                parts.append(te[KEYS + ["state_alpha"]].assign(
                    scheme=s, model=m, after=errors(kind, tr, te, cols)))
    long = pd.concat(parts, ignore_index=True)
    n = len(long)
    long = long.merge(before(), on=KEYS + ["scheme", "model"], validate="one_to_one")
    if len(long) != n or long[["before", "after"]].isna().any().any():
        raise SystemExit("rows lost between before and after")

    # county history uses no imagery, so only the satellite half of the average moves
    h = pd.Series(his.history(train, test) - test[T].to_numpy(),
                  index=pd.MultiIndex.from_frame(test[KEYS]))
    a = long[(long.scheme == "future") & (long.model == "boosting")].copy()
    past = h.reindex(pd.MultiIndex.from_frame(a[KEYS])).to_numpy()
    a = a.assign(model="average with history", before=(a.before + past) / 2,
                 after=(a.after + past) / 2).dropna(subset=["before"])
    long = pd.concat([long, a], ignore_index=True)

    rng = np.random.default_rng(SEED)
    split = long.fips.isin(seen.index)
    rows = []
    for (s, m), g in long.groupby(["scheme", "model"], sort=False):
        for place, q in (("every county", g), ("split counties", g[split.loc[g.index]]),
                         ("the rest", g[~split.loc[g.index]])):
            q = q.reset_index(drop=True)
            b = his.two_way(q, ["before", "after"], rng, seasons=q.year.nunique() > 3)
            lo, hi = np.percentile(b["after"] - b["before"], [2.5, 97.5])
            rows.append({"scheme": s, "model": m, "place": place, "n": len(q),
                         "before": his.rmse(q.before), "after": his.rmse(q.after),
                         "change": his.rmse(q.after) - his.rmse(q.before),
                         "lo95": lo, "hi95": hi})
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "split_effect.csv", index=False)
    for place in ("every county", "split counties", "the rest"):
        print(f"\n--- {place}: RMSE before and after ---")
        print(r[r.place == place].drop(columns="place").round(2).to_string(index=False))

    q = long[split & (long.model == "boosting")].copy()
    q["seen"] = pd.cut(q.fips.map(seen), [0, .25, .5, .75, 1.001],
                       labels=["under 25%", "25 to 50%", "50 to 75%", "over 75%"])
    g = q.groupby(["scheme", "seen"], observed=True).agg(
        counties=("fips", "nunique"), before=("before", his.rmse),
        after=("after", his.rmse)).reset_index()
    g["change"] = g.after - g.before
    g.to_csv(RESULTS / "split_effect_seen.csv", index=False)
    print("\n--- split counties, boosting, by how much of the county was seen before ---")
    print(g.round(2).to_string(index=False))

    e = r[r.place == "every county"].set_index(["scheme", "model"])
    print("\n--- do the published comparisons keep their direction? ---")
    for label, x, y in (
            ("year and state against random", ("both_state", "boosting"), ("random", "boosting")),
            ("boosting against ridge, random", ("random", "boosting"), ("random", "ridge")),
            ("boosting against ridge, year and state", ("both_state", "boosting"), ("both_state", "ridge")),
            ("irrigation, year and state", ("both_state", "boosting + irrigation"), ("both_state", "boosting")),
            ("irrigation, 2022 to 2024", ("future", "boosting + irrigation"), ("future", "boosting")),
            ("average with history, 2022 to 2024", ("future", "average with history"), ("future", "boosting"))):
        o, w = (e.loc[x, c] - e.loc[y, c] for c in ("before", "after"))
        print(f"  {label:<40} {o:+6.2f} before, {w:+6.2f} after   "
              f"{'same direction' if o * w > 0 else 'CHANGED'}")
    long.to_parquet(DATA / "predictions_joined.parquet", index=False)
    print("\nnegative changes mean measuring the whole county lowered the error")
    print("written: results/split_effect.csv, results/split_effect_seen.csv")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
