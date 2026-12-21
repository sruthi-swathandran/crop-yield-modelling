"""
Does the model know how wrong it is? Prediction intervals, and whether
they cover what they claim.

    python src/26_prediction_intervals.py

Runs in the cropyield environment, about 15 minutes.

Reads   data/model_table.parquet, data/counties.gpkg
Writes  data/predictions_quantile.parquet
        results/interval_coverage.csv, results/interval_by_year.csv
        logs/intervals.log

WHY
---
Every score in this project so far is a point error. A forecaster
deciding anything on a county estimate needs to know the range it
could plausibly take, and a model at 22 bushels with honest intervals
is more use than one at 21 with none.

HOW
---
Two more gradient boosting models per fold, identical to the baseline
except for the objective: quantile regression at the 10th and 90th
percentiles of the detrended target, with the training fold's trend
line added back. The pair is a nominal 80% interval.

They are fitted on exactly the folds the baseline used, so the
intervals are out of fold in the same sense the point predictions are.

WHAT IS BEING TESTED
--------------------
coverage   the share of held-out counties whose actual yield lands
           inside the interval. 80% is the claim; anything well below
           means the model is overconfident.
width      the mean span in bushels. An interval can only be honest by
           being wide enough, so coverage is read next to width.
pinball    the quantile loss, which rewards a quantile for being in
           the right place rather than merely wide. Lower is better,
           and unlike coverage it cannot be gamed.

THE QUESTION BEHIND IT
----------------------
The point predictions degrade from 14.8 bushels on random folds to
22.0 with a year and a state held out. If the intervals are fitted the
same way, they should be miscalibrated in the same direction: close to
80% on random folds and short of it under the strict schemes, because
a quantile model cannot anticipate a season or a region it has never
seen any more than a mean model can. If that is what happens, a
reported interval inherits the same flattery as a reported error.
"""

import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")

ROOT = Path(__file__).resolve().parent.parent
PRED_OUT = ROOT / "data" / "predictions_quantile.parquet"
RESULTS = ROOT / "results"
T, F = base.TARGET, base.FEATURES
SCHEMES = ["random", "year", "state", "both_state"]
LO, HI = 0.10, 0.90
NOMINAL = HI - LO
B = 2000
SEED = 83


def quantile_params(alpha):
    p = {k: v for k, v in base.PARAMS.items()}
    p.update(objective="quantile", alpha=alpha)
    return p


def pinball(y, q, alpha):
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def main() -> None:
    tee_to("intervals")
    t0 = time.time()
    df = base.load()
    nbrs = rob.district_neighbours(df)
    y = df[T].to_numpy()
    print(f"rows {len(df):,}  counties {df.fips.nunique()}  "
          f"nominal interval {NOMINAL:.0%}")

    long = []
    for scheme in SCHEMES:
        folds = list(rob.folds(df, scheme, nbrs))
        lo = np.full(len(df), np.nan)
        hi = np.full(len(df), np.nan)
        mid = np.full(len(df), np.nan)
        for i, (_, tr, te) in enumerate(folds, 1):
            train, test = df[tr], df[te]
            line = base.trend(train)
            target = train[T] - line(train.year)
            offset = line(test.year)
            for alpha, out in ((LO, lo), (HI, hi)):
                m = LGBMRegressor(**quantile_params(alpha))
                m.fit(train[F], target)
                out[te] = m.predict(test[F]) + offset
            mid[te] = rob.gbm(train, test, F)[0]
            if i % max(1, len(folds) // 5) == 0 or i == len(folds):
                el = time.time() - t0
                print(f"    {scheme:<11} {i:>4}/{len(folds)}   {el/60:5.1f} min",
                      flush=True)
        # A quantile model fitted independently at each end can cross on
        # a few rows. Ordering them keeps every interval a real interval;
        # the count is reported rather than hidden.
        crossed = int((hi < lo).sum())
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        if crossed:
            print(f"    {scheme}: {crossed} crossed quantile pairs, reordered")
        long.append(df[["fips", "year", "region", "state_alpha"]].assign(
            scheme=scheme, y_true=y, lo=lo, hi=hi, mid=mid, crossed=crossed))
    long = pd.concat(long, ignore_index=True)

    # --- coverage, width, loss ------------------------------------
    rng = np.random.default_rng(SEED)
    years = np.sort(df.year.unique())
    counts = rob.boot_counts(len(years), rng)
    rows = []
    for scheme, g in long.groupby("scheme", sort=False):
        inside = ((g.y_true >= g.lo) & (g.y_true <= g.hi)).to_numpy()
        per_year = pd.Series(inside).groupby(g.year.to_numpy()).agg(["sum", "count"])
        per_year = per_year.reindex(years, fill_value=0)
        b = (counts @ per_year["sum"].to_numpy()) / np.maximum(
            counts @ per_year["count"].to_numpy(), 1)
        clo, chi = np.percentile(b, [2.5, 97.5])
        rows.append({
            "scheme": scheme, "coverage": inside.mean(), "lo95": clo, "hi95": chi,
            "width": float((g.hi - g.lo).mean()),
            "rmse": float(np.sqrt(np.mean((g.mid - g.y_true) ** 2))),
            "pinball_lo": pinball(g.y_true.to_numpy(), g.lo.to_numpy(), LO),
            "pinball_hi": pinball(g.y_true.to_numpy(), g.hi.to_numpy(), HI),
            "below": float((g.y_true < g.lo).mean()),
            "above": float((g.y_true > g.hi).mean()),
        })
    cov = pd.DataFrame(rows)
    cov["scheme"] = pd.Categorical(cov.scheme, SCHEMES, ordered=True)
    cov = cov.sort_values("scheme")
    pd.set_option("display.width", 150)
    print(f"\n--- a nominal {NOMINAL:.0%} interval, measured ---")
    print(cov.round(3).to_string(index=False))
    print(f"\n  coverage is the share of held-out counties inside the interval;")
    print(f"  {NOMINAL:.0%} is the claim. width is its mean span in bushels.")

    # --- where the misses fall -------------------------------------
    byy = (long.assign(inside=lambda d: (d.y_true >= d.lo) & (d.y_true <= d.hi),
                       w=lambda d: d.hi - d.lo)
           .groupby(["scheme", "year"], observed=True)
           .agg(coverage=("inside", "mean"), width=("w", "mean"),
                n=("inside", "size")).reset_index())
    strict = SCHEMES[-1]                      # the hardest scheme that was run
    print(f"\n--- coverage by season, {strict.replace('_', ' and ')} held out ---")
    print(byy[byy.scheme == strict].set_index("year")[["coverage", "width", "n"]]
          .round(3).to_string())

    RESULTS.mkdir(exist_ok=True)
    long.to_parquet(PRED_OUT, index=False)
    cov.to_csv(RESULTS / "interval_coverage.csv", index=False)
    byy.to_csv(RESULTS / "interval_by_year.csv", index=False)
    print(f"\nwritten: {PRED_OUT}, {RESULTS / 'interval_coverage.csv'}, "
          f"{RESULTS / 'interval_by_year.csv'}")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
