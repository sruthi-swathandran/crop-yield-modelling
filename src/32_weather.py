"""
Does weather improve the satellite model, and does it replace it?

    python src/32_weather.py

Runs in the cropyield environment, about 10 minutes. No downloads.
Needs 08 (both periods), 28, 29, 30 and 31 to have run.

Reads   data/model_table.parquet, data/model_table_recent.parquet,
        data/weather_composites.parquet, data/weather_composites_recent.parquet,
        data/predictions_irrigation.parquet,
        data/predictions_irrigation_future.parquet, results/irrigation_share.csv
Writes  results/weather_scores.csv, results/weather_differences.csv,
        results/weather_by_season.csv, data/predictions_weather.parquet,
        results/weather_swaps.csv (with --swaps, about 5 minutes),
        logs/weather.log

THE FEATURES
------------
Six numbers per county and season, from the NASA POWER data 08 already
fetched: mean daily maximum temperature and total rain in three parts of
the season, fixed before any model was fitted.

    growth    composites 4 to 7     9 May to 11 July
    silking   composites 8 and 9    12 July to 12 August
    filling   composites 10 to 12   13 August to 29 September

Six and not all 28 composite values, because 14 seasons are few and many
weather columns would let the trees memorise which season a row is from.

THE CONTROL
-----------
wrong season   the same county's weather from a different season, one
               fixed swap for all counties. It keeps the climate of a
               place and removes the weather of the year.

PREDICTIONS, SET DOWN BEFORE RUNNING
------------------------------------
1  On random folds weather helps a lot, for a poor reason: it identifies
   the season, and other counties from that season are in training.
2  In an unseen year satellite plus weather beats satellite alone by a
   small amount, mostly in 2012.
3  Weather alone is worse than satellite alone in an unseen year.
4  On 2022 to 2024 weather reduces the overestimate of 2022 and 2023,
   which had hotter Julys than 2024.
5  The wrong season does not help in an unseen year.

Intervals resample seasons and states together, and states only for 2022
to 2024.
"""

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")
oot = importlib.import_module("15_out_of_time")
irr = importlib.import_module("29_irrigation_feature")
his = importlib.import_module("31_county_history")

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
T, F = base.TARGET, base.FEATURES
STAGES = {"growth": range(4, 8), "silking": range(8, 10), "filling": range(10, 13)}
W = [f"{v}_{s}" for s in STAGES for v in ("tmax", "rain")]
WRONG = [f"wrong_{c}" for c in W]
S = ["irrigated_share"]
SCHEMES = ["random", "year", "state", "both_state"]
FITTED = {"weather": W, "satellite + weather": F + W,
          "satellite + wrong season": F + WRONG,
          "satellite + irrigation + weather": F + S + W}
SAVED = {"baseline": "satellite", "irrigated share": "satellite + irrigation"}
MODELS = list(SAVED.values()) + list(FITTED)
PAIRS = [("satellite + weather", "satellite"), ("weather", "satellite"),
         ("satellite + wrong season", "satellite"),
         ("satellite + irrigation + weather", "satellite + irrigation"),
         ("satellite + irrigation + weather", "satellite")]
KEYS = ["fips", "year"]
SEED = 532
SWAPS = 10


def weather_features(seasons, seed=SEED):
    w = pd.concat([pd.read_parquet(DATA / f"weather_composites{x}.parquet")
                   for x in ("", "_recent")], ignore_index=True)
    out = []
    for s, comps in STAGES.items():
        q = w[w.composite.isin(comps)]
        if (q.groupby(KEYS).size() != len(comps)).any():
            raise SystemExit(f"{s}: some counties lack a composite")
        out.append(q.groupby(KEYS).agg(**{f"tmax_{s}": ("tmax_c", "mean"),
                                          f"rain_{s}": ("precip_mm", "sum")}))
    out = pd.concat(out, axis=1).reset_index()
    rng = np.random.default_rng(seed)
    while True:                                  # no season keeps its own weather
        other = rng.permutation(seasons)
        if (other != seasons).all():
            break
    swap = out.assign(year=out.year.map(dict(zip(other, seasons))))
    swap = swap.rename(columns=dict(zip(W, WRONG)))
    return out.merge(swap, on=KEYS, validate="one_to_one")


def fit(train, test, cols):
    line = base.trend(train)
    m = LGBMRegressor(**base.PARAMS)
    m.fit(train[cols], train[T] - line(train.year))
    return m.predict(test[cols]) + line(test.year) - test[T].to_numpy()


def swaps():
    """Ten different wrong seasons, with and without irrigation. Added
    after the first run, where one swap beat the right weather on 2022 to
    2024. Real weather has to beat the spread of these to earn credit."""
    t0 = time.time()
    raw = irr.add_features(pd.concat([base.load(), oot.load_recent()], ignore_index=True))
    seasons = np.sort(raw.year.unique())
    hist = None
    rows = []
    for k in range(SWAPS + 1):                   # 0 is the real weather
        both = raw.merge(weather_features(seasons, SEED + 100 + k), on=KEYS,
                         validate="one_to_one")
        train = both[both.year <= 2021].reset_index(drop=True)
        test = both[both.year >= 2022].reset_index(drop=True)
        if hist is None:
            hist = his.history(train, test) - test[T].to_numpy()
        w = W if k == 0 else WRONG
        for name, cols in (("satellite", F), ("satellite + irrigation", F + S)):
            e = np.full(len(train), np.nan)
            for _, tr, te in base.folds(train, "year"):
                e[te] = fit(train[tr], train[te], cols + w)
            f = fit(train, test, cols + w)
            ok = ~np.isnan(hist)
            calm = (train.year != 2012).to_numpy()
            for label, v in (("year", e), ("year, without 2012", e[calm]),
                             ("future", f),
                             ("future, averaged with history", (f + hist)[ok] / 2)):
                rows.append({"swap": k, "base": name, "test": label,
                             "rmse": his.rmse(v), "bias": np.mean(v)})
        print(f"    {'real weather' if k == 0 else f'swap {k}/{SWAPS}'}   "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "weather_swaps.csv", index=False)
    print("\n--- real weather against ten wrong seasons, RMSE ---")
    for (b, test_), g in r.groupby(["base", "test"], sort=False):
        real, wrong = g[g.swap == 0].rmse.iloc[0], g[g.swap > 0].rmse
        print(f"  {b + ' + weather':<34} {test_:<31} real {real:5.2f}   "
              f"wrong {wrong.mean():5.2f} ({wrong.min():.2f} to {wrong.max():.2f})   "
              f"real beats {(real < wrong).sum()} of {SWAPS}")
    print(f"written: results/weather_swaps.csv, total {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    tee_to("weather")
    if "--swaps" in sys.argv:
        swaps()
        return
    t0 = time.time()
    both = pd.concat([base.load(), oot.load_recent()], ignore_index=True)
    n = len(both)
    both = irr.add_features(both).merge(
        weather_features(np.sort(both.year.unique())), on=KEYS, validate="one_to_one")
    if len(both) != n:
        raise SystemExit("some county-years have no weather")
    train = both[both.year <= 2021].reset_index(drop=True)
    test = both[both.year >= 2022].reset_index(drop=True)
    print(f"train {len(train):,} county-years, test {len(test):,}")
    print("\n--- weather by season, mean across counties ---")
    print(both.groupby("year")[W].mean().round(1).to_string())

    frames = {}
    saved = pd.read_parquet(DATA / "predictions_irrigation.parquet").rename(columns=SAVED)
    folds = {s: list(rob.folds(train, s, {})) for s in SCHEMES}
    total, done = sum(map(len, folds.values())) + 9, 0
    print(f"\n--- fitting, {total} folds of {len(FITTED)} models ---")

    def tick(label):
        el = (time.time() - t0) / 60
        print(f"    {label:<24} {el:5.1f} min, ~{el / done * (total - done):5.1f} min left",
              flush=True)

    for s, fl in folds.items():
        e = {m: np.full(len(train), np.nan) for m in FITTED}
        for i, (_, tr, te) in enumerate(fl, 1):
            for m, cols in FITTED.items():
                e[m][te] = fit(train[tr], train[te], cols)
            done += 1
            if i % max(1, len(fl) // 4) == 0 or i == len(fl):
                tick(f"{s} {i}/{len(fl)}")
        d = train[KEYS + ["state_alpha"]].assign(**e).merge(
            saved[saved.scheme == s][KEYS + list(SAVED.values())], on=KEYS,
            validate="one_to_one")
        if len(d) != len(train) or d[MODELS].isna().any().any():
            raise SystemExit(f"{s}: rows lost or never predicted")
        frames[s] = d

    f = pd.read_parquet(DATA / "predictions_irrigation_future.parquet")
    f["e"] = f.y_pred - f.y_true
    for s, held in (("future", [None]), ("future_state", sorted(test.state_alpha.unique()))):
        parts = []
        for st in held:
            tr = train if st is None else train[train.state_alpha != st]
            te = test if st is None else test[test.state_alpha == st]
            parts.append(te[KEYS + ["state_alpha"]].assign(
                **{m: fit(tr, te, c) for m, c in FITTED.items()}))
            done += 1
        tick(s)
        old = f[f.scheme == s].pivot(index=KEYS, columns="model", values="e").reset_index()
        old = old.rename(columns={"gbm": "satellite", "gbm + share": "satellite + irrigation"})
        d = pd.concat(parts).merge(old[KEYS + list(SAVED.values())], on=KEYS,
                                   validate="one_to_one").reset_index(drop=True)
        if len(d) != len(test):
            raise SystemExit(f"{s}: rows lost")
        frames[s] = d

    rng = np.random.default_rng(SEED + 1)
    scores, diffs, by = [], [], []
    frames["year, without 2012"] = frames["year"][frames["year"].year != 2012].reset_index(drop=True)
    h = his.history(train, test) - test[T].to_numpy()
    d = frames["future"].merge(test[KEYS].assign(history=h), on=KEYS).dropna(
        subset=["history"]).reset_index(drop=True)
    for m in ("satellite", "satellite + weather", "satellite + irrigation + weather"):
        d[f"average with {m}"] = (d.history + d[m]) / 2
    frames["future, with history"] = d

    for s, d in frames.items():
        hist = s == "future, with history"
        models = (["history"] + [c for c in d if c.startswith("average")]) if hist else MODELS
        pairs = ([("average with satellite + weather", "average with satellite"),
                  ("average with satellite + irrigation + weather",
                   "average with satellite")] if hist else PAIRS)
        print(f"\n--- {s}: {len(d):,} county-years ---")
        for m in models:
            r, b = his.rmse(d[m]), d[m].mean()
            print(f"    {m:<46} RMSE {r:5.1f}   bias {b:+5.1f}")
            scores.append({"test": s, "model": m, "rmse": r, "bias": b, "n": len(d)})
        his.compare(d, pairs, his.two_way(d, models, rng,
                                          seasons=not s.startswith("future")),
                    {"test": s}, diffs)
        if s in ("year", "both_state", "future"):
            for y, q in d.groupby("year"):
                by.append({"test": s, "year": y, "n": len(q),
                           **{f"rmse {m}": his.rmse(q[m]) for m in models},
                           **{f"bias {m}": q[m].mean() for m in models}})
    by = pd.DataFrame(by)
    show = ["satellite", "weather", "satellite + weather"]
    print("\n--- by season ---")
    print(by[["test", "year"] + [f"rmse {m}" for m in show] + [f"bias {m}" for m in show]]
          .round(1).to_string(index=False))
    pd.DataFrame(scores).to_csv(RESULTS / "weather_scores.csv", index=False)
    pd.DataFrame(diffs).to_csv(RESULTS / "weather_differences.csv", index=False)
    by.to_csv(RESULTS / "weather_by_season.csv", index=False)
    pd.concat([v.assign(test=k) for k, v in frames.items()], ignore_index=True).to_parquet(
        DATA / "predictions_weather.parquet", index=False)
    print("\nnegative differences mean the first model has the lower error")
    print("written: three tables in results/ and data/predictions_weather.parquet")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
