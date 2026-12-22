"""
Can the intervals be calibrated, and does the calibration survive a
holdout the model has never seen?

    python src/27_conformal_intervals.py

Runs in the cropyield environment, about 15 minutes.

Reads   data/model_table.parquet, data/counties.gpkg,
        results/interval_coverage.csv
Writes  data/predictions_conformal.parquet
        results/conformal_coverage.csv, logs/conformal.log

WHAT 26 FOUND
-------------
A nominal 80% interval from quantile gradient boosting covers 69.5% of
held-out counties on random folds and 56.0% with a year and a state
held out. Overconfident everywhere, and worse the harder the holdout.

CONFORMALISED QUANTILE REGRESSION
---------------------------------
Romano, Patterson and Candes (2019). Hold part of the training fold
back as a calibration set, fit the quantile pair on the rest, then
measure on the calibration set how far outside the interval the truth
actually fell:

    E = max(q_lo - y, y - q_hi)

and widen the interval by the (1 - alpha)(1 + 1/n) quantile of E. If
the calibration and test rows are exchangeable, the result covers at
least 1 - alpha whatever the underlying model does. The guarantee is
distribution-free, and it is not assumption-free: exchangeability is
the assumption, and a year-and-state holdout is built to break it.

TWO CALIBRATION SETS, WHICH IS THE POINT
----------------------------------------
random    a random quarter of the training fold. The textbook split,
          exchangeable with the test rows only when the outer fold is
          itself random.
blocked   three whole training seasons held back. Not exchangeable with
          the test rows either, but it contains the one thing a random
          split cannot: whole seasons the quantile model never saw, so
          the widening it measures includes between-season variation.

THE PREDICTION, BEFORE RUNNING
------------------------------
Conformal calibration should bring the random-fold scheme to about 80%,
because there the assumption holds. Under year and year-and-state it
should fall short with random calibration, since the calibration rows
share their seasons with the training rows and so understate how far a
new season can move. Blocked calibration should recover more of the
gap, at the cost of wider intervals. If all three land at 80%, the
assumption mattered less than argued, and that is reportable too.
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
q26 = importlib.import_module("26_prediction_intervals")

ROOT = Path(__file__).resolve().parent.parent
PRED_OUT = ROOT / "data" / "predictions_conformal.parquet"
RESULTS = ROOT / "results"
T, F = base.TARGET, base.FEATURES
SCHEMES = q26.SCHEMES
LO, HI = q26.LO, q26.HI
ALPHA = 1 - (HI - LO)                 # 0.2, the miss rate the interval allows
CAL_FRACTION = 0.25
CAL_YEARS = 3
SEED = 97
B = 2000


def conformal_width(lo_cal, hi_cal, y_cal, alpha=ALPHA):
    """The amount to widen by, from the calibration set's own misses.

    E is positive when the truth fell outside and negative when it fell
    comfortably inside, so a well-behaved model gets a negative widening
    and the interval tightens.
    """
    e = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(e)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(e, level, method="higher"))


def fit_pair(train, test_frames):
    """Quantile pair fitted on train, applied to each frame in turn."""
    line = base.trend(train)
    target = train[T] - line(train.year)
    out = []
    models = {}
    for alpha in (LO, HI):
        m = LGBMRegressor(**q26.quantile_params(alpha))
        m.fit(train[F], target)
        models[alpha] = m
    for f in test_frames:
        off = line(f.year)
        out.append((models[LO].predict(f[F]) + off, models[HI].predict(f[F]) + off))
    return out


def main() -> None:
    tee_to("conformal")
    t0 = time.time()
    df = base.load()
    nbrs = rob.district_neighbours(df)
    y = df[T].to_numpy()
    rng = np.random.default_rng(SEED)
    print(f"rows {len(df):,}  nominal {1 - ALPHA:.0%}  "
          f"calibration: {CAL_FRACTION:.0%} at random, or {CAL_YEARS} whole seasons")

    long = []
    for scheme in SCHEMES:
        folds = list(rob.folds(df, scheme, nbrs))
        cols = {k: np.full(len(df), np.nan) for k in
                ("lo_rand", "hi_rand", "lo_block", "hi_block")}
        widen = {"random": [], "blocked": []}
        for i, (_, tr, te) in enumerate(folds, 1):
            train, test = df[tr], df[te]

            # --- calibration on a random quarter of the training fold
            pick = rng.random(len(train)) < CAL_FRACTION
            if pick.sum() < 50 or (~pick).sum() < 50:
                pick = np.zeros(len(train), bool)
                pick[rng.choice(len(train), max(50, len(train) // 4), replace=False)] = True
            proper, cal = train[~pick], train[pick]
            (lc, hc), (lt, ht) = fit_pair(proper, [cal, test])
            w = conformal_width(lc, hc, cal[T].to_numpy())
            widen["random"].append(w)
            cols["lo_rand"][te], cols["hi_rand"][te] = lt - w, ht + w

            # --- calibration on whole seasons held back from training
            yrs = np.sort(train.year.unique())
            cal_years = rng.choice(yrs, size=min(CAL_YEARS, max(1, len(yrs) - 2)),
                                   replace=False)
            in_cal = train.year.isin(cal_years).to_numpy()
            if in_cal.sum() < 50 or (~in_cal).sum() < 50:
                cols["lo_block"][te], cols["hi_block"][te] = lt - w, ht + w
                widen["blocked"].append(w)
            else:
                proper_b, cal_b = train[~in_cal], train[in_cal]
                (lcb, hcb), (ltb, htb) = fit_pair(proper_b, [cal_b, test])
                wb = conformal_width(lcb, hcb, cal_b[T].to_numpy())
                widen["blocked"].append(wb)
                cols["lo_block"][te], cols["hi_block"][te] = ltb - wb, htb + wb

            if i % max(1, len(folds) // 4) == 0 or i == len(folds):
                print(f"    {scheme:<11} {i:>4}/{len(folds)}   "
                      f"{(time.time() - t0) / 60:5.1f} min", flush=True)
        print(f"    {scheme}: widening, random calibration "
              f"{np.mean(widen['random']):+.2f} bu, blocked "
              f"{np.mean(widen['blocked']):+.2f} bu")
        long.append(df[["fips", "year", "region", "state_alpha"]].assign(
            scheme=scheme, y_true=y, **cols))
    long = pd.concat(long, ignore_index=True)

    # --- coverage ---------------------------------------------------
    raw = pd.read_csv(RESULTS / "interval_coverage.csv").set_index("scheme")
    years = np.sort(df.year.unique())
    counts = rob.boot_counts(len(years), np.random.default_rng(SEED + 1))
    rows = []
    for scheme, g in long.groupby("scheme", sort=False):
        for name, lo, hi in (("conformal, random calibration", g.lo_rand, g.hi_rand),
                             ("conformal, blocked calibration", g.lo_block, g.hi_block)):
            inside = ((g.y_true >= lo) & (g.y_true <= hi)).to_numpy()
            per = pd.Series(inside).groupby(g.year.to_numpy()).agg(["sum", "count"]) \
                    .reindex(years, fill_value=0)
            b = (counts @ per["sum"].to_numpy()) / np.maximum(
                counts @ per["count"].to_numpy(), 1)
            clo, chi = np.percentile(b, [2.5, 97.5])
            rows.append({"scheme": scheme, "method": name, "coverage": inside.mean(),
                         "lo95": clo, "hi95": chi, "width": float((hi - lo).mean())})
        rows.append({"scheme": scheme, "method": "raw quantiles (26)",
                     "coverage": raw.loc[scheme, "coverage"],
                     "lo95": raw.loc[scheme, "lo95"], "hi95": raw.loc[scheme, "hi95"],
                     "width": raw.loc[scheme, "width"]})
    cov = pd.DataFrame(rows)
    cov["scheme"] = pd.Categorical(cov.scheme, SCHEMES, ordered=True)
    cov = cov.sort_values(["scheme", "method"])

    pd.set_option("display.width", 160)
    print(f"\n--- coverage of a nominal {1 - ALPHA:.0%} interval ---")
    for s in SCHEMES:
        print(f"  {s}")
        for _, r in cov[cov.scheme == s].iterrows():
            flag = "ok " if r.lo95 <= (1 - ALPHA) <= r.hi95 else "   "
            print(f"    {flag}{r.method:<32} {r.coverage:6.1%} "
                  f"[{r.lo95:5.1%},{r.hi95:5.1%}]   width {r.width:5.1f}")
    print(f"\n  'ok' marks an interval whose coverage is consistent with "
          f"{1 - ALPHA:.0%}.")

    RESULTS.mkdir(exist_ok=True)
    long.to_parquet(PRED_OUT, index=False)
    cov.to_csv(RESULTS / "conformal_coverage.csv", index=False)
    print(f"\nwritten: {PRED_OUT}, {RESULTS / 'conformal_coverage.csv'}")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
