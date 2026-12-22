"""
Does the gain from irrigated share hold on seasons the model never saw,
and does it change the comparison with ridge regression?

    python src/30_irrigation_future.py

Runs in the cropyield environment, about a minute. No downloads.
Needs 15 and 29 to have run.

Reads   data/model_table.parquet, data/model_table_recent.parquet,
        data/counties.gpkg, results/irrigation_share.csv,
        data/predictions_future.parquet, data/predictions_robust.parquet,
        data/predictions_irrigation.parquet
Writes  data/predictions_irrigation_future.parquet
        results/irrigation_future_scores.csv
        results/irrigation_future_differences.csv
        results/irrigation_future_without_states.csv
        results/irrigation_ridge.csv, logs/irrigation_future.log

PART 1, 2022 TO 2024
--------------------
Train on 2008 to 2021, predict 2022 to 2024, as in 15: every county, and
each state predicted by models trained on the other seven. Repeated on
the counties NASS published in all three seasons. Intervals resample
districts within each season, so they describe spread across places and
not uncertainty about future seasons.

PART 2, RIDGE INSIDE THE RECORD
-------------------------------
Finding 3 says boosting is no better than ridge in unseen places. That
was without irrigated share. Ridge gets the same column here and is
compared with boosting's saved predictions from 29. Intervals resample
the 14 seasons. Withheld shares are filled with the training median for
ridge; boosting handles them itself.

PREDICTIONS, SET DOWN BEFORE RUNNING
------------------------------------
1  The share lowers boosting's error on 2022 to 2024, more so with the
   state held out.
2  It helps ridge less. Ridge can only add a fixed amount per point of
   irrigation, while trees can read the same NDVI differently in
   irrigated and dryland counties.
3  With the share, boosting beats ridge under the strict spatial schemes.
4  Shuffled shares move the error by less than about 0.4 bushels, as in 29.
"""

import importlib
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

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
T, F = base.TARGET, base.FEATURES
S = ["irrigated_share"]
SEED = 330
FUTURE_MODELS = {"gbm": ("gbm", []), "gbm + share": ("gbm", S),
                 "gbm + shuffled": ("gbm", ["shuffled_share"]),
                 "ridge": ("ridge", []), "ridge + share": ("ridge", S)}
PAIRS = [("gbm + share", "gbm"), ("gbm + shuffled", "gbm"),
         ("ridge + share", "ridge"), ("gbm", "ridge"),
         ("gbm + share", "ridge + share")]


def predict(kind, train, test, feats):
    if kind == "gbm":
        return np.asarray(rob.gbm(train, test, feats)[0])
    return np.asarray(rob.ridge(train, test, feats))


def check(name, new, old, keys):
    """Largest gap from predictions already saved. Stops on lost rows."""
    j = new.merge(old, on=keys, how="left", suffixes=("", "_old"))
    if j.y_pred_old.isna().any():
        raise SystemExit(f"{name}: some rows have no saved prediction")
    gap = (j.y_pred - j.y_pred_old).abs().max()
    print(f"  {name:<34} largest difference {gap:.1e} bu "
          f"{'(reproduced)' if gap < 1e-6 else '(NOT the same: check)'}")


def report(boots, rmse, scheme, pairs, rows, **tags):
    for a, b in pairs:
        d = boots[(scheme, a)] - boots[(scheme, b)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        est = rmse[(scheme, a)] - rmse[(scheme, b)]
        clear = "yes" if lo * hi > 0 else "no"
        print(f"    {a + ' minus ' + b:<34} {est:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]"
              f"  clear: {clear}")
        rows.append({**tags, "scheme": scheme, "comparison": f"{a} minus {b}",
                     "difference": est, "lo95": lo, "hi95": hi, "clear": clear})


def score(long, keys):
    e = long.assign(e=long.y_pred - long.y_true)
    return e.groupby(keys, sort=False).e.agg(
        rmse=lambda v: float(np.sqrt(np.mean(v ** 2))), bias="mean", n="size")


def future(train, test):
    long = []
    folds = [("future", "all", train, test)]
    folds += [("future_state", s, train[train.state_alpha != s],
               test[test.state_alpha == s]) for s in sorted(test.state_alpha.unique())]
    for i, (scheme, label, tr, te) in enumerate(folds, 1):
        for m, (kind, extra) in FUTURE_MODELS.items():
            long.append(te[["fips", "year", "region", "state_alpha"]].assign(
                scheme=scheme, model=m, y_true=te[T].to_numpy(),
                y_pred=predict(kind, tr, te, F + extra)))
        print(f"    {i}/{len(folds)}  {scheme} {label}", flush=True)
    return pd.concat(long, ignore_index=True)


def without_states(long):
    """How much of the gain rests on one or two states. Added after the
    first run, when South Dakota turned out to carry most of it."""
    print("\n--- gain from the share with states left out of the scoring ---")
    rows = []
    for label, drop in (("none left out", []), ("without South Dakota", ["SD"]),
                        ("without South Dakota and Nebraska", ["SD", "NE"])):
        d = long[~long.state_alpha.isin(drop)]
        boots = oot.district_boot(d, np.random.default_rng(SEED))
        sc = score(d, ["scheme", "model"])
        print(f"  {label}")
        for scheme in ("future", "future_state"):
            print(f"   {scheme}")
            report(boots, sc.rmse, scheme, PAIRS[:1], rows, scored=label)
    pd.DataFrame(rows).to_csv(RESULTS / "irrigation_future_without_states.csv",
                              index=False)


def main() -> None:
    tee_to("irrigation_future")
    if "--without-states" in sys.argv:      # from saved predictions, seconds
        without_states(pd.read_parquet(
            ROOT / "data" / "predictions_irrigation_future.parquet"))
        return
    t0 = time.time()
    train, test = base.load(), oot.load_recent()
    both = irr.add_features(pd.concat([train, test], ignore_index=True))
    train = both[both.year <= 2021].reset_index(drop=True)
    test = both[both.year >= 2022].reset_index(drop=True)
    print(f"train {len(train):,} county-years, test {len(test):,}, of which "
          f"{test.irrigated_share.isna().sum()} have no published share")

    print("\n=== part 1: 2022 to 2024 ===")
    long = future(train, test)
    old = pd.read_parquet(ROOT / "data" / "predictions_future.parquet")
    old = old.replace({"model": {"gbm_detrended": "gbm"}})
    keys = ["fips", "year", "scheme", "model"]
    print("  against the predictions saved by 15:")
    for m in ("gbm", "ridge"):
        check(m, long[long.model == m], old[keys + ["y_pred"]], keys)

    seasons = long.groupby("fips").year.nunique()
    common = set(seasons[seasons == 3].index)
    scores, diffs = [], []
    for sample, d in (("every county", long),
                      ("common counties", long[long.fips.isin(common)])):
        print(f"\n--- {sample} ({d.fips.nunique()}) ---")
        boots = oot.district_boot(d, np.random.default_rng(SEED))
        sc = score(d, ["scheme", "model"])
        for scheme in ("future", "future_state"):
            print(f"  {scheme}")
            for m in FUTURE_MODELS:
                r = sc.loc[(scheme, m)]
                lo, hi = np.percentile(boots[(scheme, m)], [2.5, 97.5])
                print(f"    {m:<16} RMSE {r.rmse:5.1f} [{lo:.1f}, {hi:.1f}]   "
                      f"bias {r.bias:+5.1f}")
                scores.append({"sample": sample, "scheme": scheme, "model": m,
                               "group": "all", **r, "lo95": lo, "hi95": hi})
            report(boots, sc.rmse, scheme, PAIRS, diffs, sample=sample)

    for by, title in (("year", "by season"), ("state_alpha", "by state")):
        g = score(long, ["scheme", "model", by]).reset_index()
        for r in g.to_dict("records"):
            scores.append({"sample": "every county", "scheme": r["scheme"],
                           "model": r["model"], "group": r[by],
                           "rmse": r["rmse"], "bias": r["bias"], "n": r["n"]})
        g = g[g.model.isin(["gbm", "gbm + share", "ridge + share"])]
        print(f"\n--- {title}, every county ---")
        print(g.pivot(index=["scheme", by], columns="model",
                      values=["rmse", "bias"]).round(1).to_string())

    without_states(long)

    print("\n=== part 2: ridge with the same column, 2008 to 2021 ===")
    nbrs = rob.district_neighbours(train)
    rec = []
    for scheme in irr.SCHEMES:
        for m, extra in (("ridge", []), ("ridge + share", S)):
            p = np.full(len(train), np.nan)
            for _, tr, te in rob.folds(train, scheme, nbrs):
                p[te] = predict("ridge", train[tr], train[te], F + extra)
            if np.isnan(p).any():
                raise SystemExit(f"{scheme}/{m}: some rows were never predicted")
            rec.append(train[["fips", "year"]].assign(
                scheme=scheme, model=m, y_true=train[T], y_pred=p))
        print(f"    {scheme} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    rec = pd.concat(rec, ignore_index=True)
    old = pd.read_parquet(ROOT / "data" / "predictions_robust.parquet")
    check("ridge, against 11", rec[rec.model == "ridge"],
          old[old.model == "ridge"][keys + ["y_pred"]], keys)

    g = pd.read_parquet(ROOT / "data" / "predictions_irrigation.parquet")
    for col, m in (("baseline", "gbm"), ("irrigated share", "gbm + share")):
        rec = pd.concat([rec, g[["fips", "year", "scheme"]].assign(
            model=m, y_true=g[T], y_pred=g[T] + g[col])], ignore_index=True)
    sc = score(rec, ["scheme", "model"])
    years = np.sort(rec.year.unique())
    counts = rob.boot_counts(len(years), np.random.default_rng(SEED))
    boots = {}
    for k, d in rec.groupby(["scheme", "model"]):
        by = ((d.y_pred - d.y_true) ** 2).groupby(d.year).agg(["sum", "count"])
        by = by.reindex(years)
        boots[k] = np.sqrt(counts @ by["sum"].to_numpy()
                           / (counts @ by["count"].to_numpy()))
    ridge_rows = []
    for scheme in irr.SCHEMES:
        print(f"\n  {scheme}: " + ", ".join(
            f"{m} {sc.rmse[(scheme, m)]:.1f}"
            for m in ("gbm", "gbm + share", "ridge", "ridge + share")))
        report(boots, sc.rmse, scheme, [PAIRS[2], PAIRS[3], PAIRS[4]], ridge_rows)
    print("\n  negative means the first model has the lower error")

    long.to_parquet(ROOT / "data" / "predictions_irrigation_future.parquet", index=False)
    pd.DataFrame(scores).to_csv(RESULTS / "irrigation_future_scores.csv", index=False)
    pd.DataFrame(diffs).to_csv(RESULTS / "irrigation_future_differences.csv", index=False)
    r = pd.DataFrame(ridge_rows)
    for i, side in enumerate(("first_rmse", "second_rmse")):
        r[side] = [sc.rmse[(s, c.split(" minus ")[i])]
                   for s, c in zip(r.scheme, r.comparison)]
    r.to_csv(RESULTS / "irrigation_ridge.csv", index=False)
    print("written: data/predictions_irrigation_future.parquet and four tables "
          "in results/")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
