"""
Intervals that carry spatial uncertainty, not only seasonal.

    python src/25_spatial_uncertainty.py

Runs in the cropyield environment, under a minute. Refits nothing: it
reads the out-of-fold predictions 11 saved.

Reads   data/predictions_robust.parquet
Writes  results/spatial_uncertainty.csv, logs/spatial_uncertainty.log

THE GAP THIS CLOSES
-------------------
Every interval in results/robust_rmse.csv comes from resampling the
fourteen seasons. That is right for a claim about seasons, and
incomplete for a claim about places: the interval on "an unseen state
is harder than an unseen year" carries season-to-season variation and
nothing about which eight states happened to be in the study. Finding
2 is the most transferable result in the project and the most exposed
to that.

THREE WAYS OF COUNTING THE SAME ERRORS
--------------------------------------
season      resample the 14 seasons. What 11 reports; reproduced here
            as a check that this script reads the predictions the same
            way 11 scored them.
two_way     resample seasons and states independently and weight each
            row by the product of its season's and its state's draw
            count. Carries both sources at once.
jackknife   drop one state at a time, eight estimates, a t interval on
            seven degrees of freedom. Fewer assumptions than the
            bootstrap at eight clusters, and a useful second opinion.

Eight states is a small number of spatial clusters, so the two-way and
jackknife intervals are themselves rough. They are reported to show
how much wider an honest spatial interval is, not as exact coverage.
Every one of these intervals is conditional on these eight states.
"""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "data" / "predictions_robust.parquet"
RESULTS = ROOT / "results"
B = 4000
SEED = 71
SCHEMES = ["random", "year", "region", "region_buffer", "state", "both", "both_state"]

# The comparisons the README makes, as (label, scheme a, model a, scheme b, model b).
# Negative means the first is better.
COMPARISONS = [
    ("unseen state minus unseen year", "state", "gbm_detrended", "year", "gbm_detrended"),
    ("unseen state minus unseen district", "state", "gbm_detrended", "region", "gbm_detrended"),
    ("buffered district minus plain district", "region_buffer", "gbm_detrended",
     "region", "gbm_detrended"),
    ("unseen year minus unseen district", "year", "gbm_detrended", "region", "gbm_detrended"),
    ("cost of the operational holdout", "both_state", "gbm_detrended",
     "random", "gbm_detrended"),
    ("boosting minus ridge, year and state", "both_state", "gbm_detrended",
     "both_state", "ridge"),
    ("boosting minus ridge, state", "state", "gbm_detrended", "state", "ridge"),
    ("boosting minus ridge, random", "random", "gbm_detrended", "random", "ridge"),
]


def rmse_from(sse, n):
    return np.sqrt(sse / np.maximum(n, 1))


def main() -> None:
    tee_to("spatial_uncertainty")
    p = pd.read_parquet(PRED)
    p["state"] = p.region.str.split("-").str[0]
    p["se"] = (p.y_pred - p.y_true) ** 2
    years = np.sort(p.year.unique())
    states = np.sort(p.state.unique())
    print(f"rows {len(p):,}  seasons {len(years)}  states {len(states)}  "
          f"({', '.join(states)})")

    # Sum of squared error and count per (scheme, model, year, state) cell.
    cell = (p.groupby(["scheme", "model", "year", "state"])
            .se.agg(sse="sum", n="count").reset_index())
    keys = [(s, m) for s in SCHEMES for m in p.model.unique()
            if ((p.scheme == s) & (p.model == m)).any()]
    grid = pd.MultiIndex.from_product([years, states], names=["year", "state"])

    def cells(scheme, model):
        c = (cell[(cell.scheme == scheme) & (cell.model == model)]
             .set_index(["year", "state"]).reindex(grid, fill_value=0))
        return (c.sse.to_numpy().reshape(len(years), len(states)),
                c.n.to_numpy().reshape(len(years), len(states)))

    rng = np.random.default_rng(SEED)
    cy = np.stack([np.bincount(rng.integers(0, len(years), len(years)),
                               minlength=len(years)) for _ in range(B)])
    cs = np.stack([np.bincount(rng.integers(0, len(states), len(states)),
                               minlength=len(states)) for _ in range(B)])

    boots = {}
    for s, m in keys:
        sse, n = cells(s, m)
        # season only: weight every state equally, resample seasons
        b_season = rmse_from(cy @ sse.sum(axis=1), cy @ n.sum(axis=1))
        # two way: the product of the two draw counts weights each cell
        w_sse = np.einsum("by,ys,bs->b", cy, sse, cs)
        w_n = np.einsum("by,ys,bs->b", cy, n, cs)
        b_two = rmse_from(w_sse, w_n)
        # jackknife over states
        jk = np.array([rmse_from(np.delete(sse, j, axis=1).sum(),
                                 np.delete(n, j, axis=1).sum())
                       for j in range(len(states))])
        boots[(s, m)] = {"point": rmse_from(sse.sum(), n.sum()),
                         "season": b_season, "two_way": b_two, "jack": jk}

    def jack_ci(jk, point):
        k = len(jk)
        se = np.sqrt((k - 1) / k * np.sum((jk - jk.mean()) ** 2))
        h = stats.t.ppf(0.975, k - 1) * se
        return point - h, point + h

    rows = []
    for (s, m), d in boots.items():
        r = {"kind": "level", "label": f"{m} / {s}", "point": d["point"]}
        for name in ("season", "two_way"):
            lo, hi = np.percentile(d[name], [2.5, 97.5])
            r[f"{name}_lo"], r[f"{name}_hi"] = lo, hi
        r["jack_lo"], r["jack_hi"] = jack_ci(d["jack"], d["point"])
        rows.append(r)

    for label, sa, ma, sb, mb in COMPARISONS:
        a, b = boots[(sa, ma)], boots[(sb, mb)]
        r = {"kind": "difference", "label": label, "point": a["point"] - b["point"]}
        for name in ("season", "two_way"):
            lo, hi = np.percentile(a[name] - b[name], [2.5, 97.5])
            r[f"{name}_lo"], r[f"{name}_hi"] = lo, hi
        r["jack_lo"], r["jack_hi"] = jack_ci(a["jack"] - b["jack"], r["point"])
        rows.append(r)
    res = pd.DataFrame(rows)

    def verdict(lo, hi):
        return "yes" if (lo > 0 or hi < 0) else "no"

    pd.set_option("display.width", 170)
    lv = res[res.kind == "level"].copy()
    lv["model"] = lv.label.str.split(" / ").str[0]
    lv["scheme"] = lv.label.str.split(" / ").str[1]
    show = lv[lv.model.isin(["gbm_detrended", "ridge", "lue_1"])]
    print("\n--- RMSE with each kind of interval ---")
    for _, r in show.iterrows():
        print(f"  {r.model:<14} {r.scheme:<14} {r.point:5.1f}   "
              f"season [{r.season_lo:5.1f},{r.season_hi:5.1f}]   "
              f"two-way [{r.two_way_lo:5.1f},{r.two_way_hi:5.1f}]   "
              f"jackknife [{r.jack_lo:5.1f},{r.jack_hi:5.1f}]")

    df = res[res.kind == "difference"]
    print("\n--- the README's comparisons, under each interval ---")
    print("  negative means the first is better; 'clear' means the interval excludes zero")
    for _, r in df.iterrows():
        print(f"  {r.label:<40} {r.point:+6.2f}")
        for name, lo, hi in (("season", r.season_lo, r.season_hi),
                             ("two-way", r.two_way_lo, r.two_way_hi),
                             ("jackknife", r.jack_lo, r.jack_hi)):
            print(f"      {name:<10} [{lo:+6.2f}, {hi:+6.2f}]   clear: {verdict(lo, hi)}")

    flips = [r.label for _, r in df.iterrows()
             if verdict(r.season_lo, r.season_hi) != verdict(r.two_way_lo, r.two_way_hi)]
    print(f"\n  verdicts that change once spatial uncertainty is carried: "
          f"{len(flips)} of {len(df)}")
    for f in flips:
        print(f"    {f}")

    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "spatial_uncertainty.csv", index=False)
    print(f"\nwritten: {RESULTS / 'spatial_uncertainty.csv'}")


if __name__ == "__main__":
    main()
