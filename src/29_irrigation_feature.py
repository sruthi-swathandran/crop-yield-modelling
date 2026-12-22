"""
Does giving the model each county's irrigated share improve it, and does
the improvement reach a state it has never seen?

    python src/29_irrigation_feature.py

Runs in the cropyield environment, about 10 minutes. No downloads.

Reads   data/model_table.parquet, data/counties.gpkg,
        data/predictions_robust.parquet, results/irrigation_share.csv (28)
Writes  data/predictions_irrigation.parquet
        results/irrigation_feature_scores.csv
        results/irrigation_feature_differences.csv
        results/irrigation_feature_breakdown.csv, logs/irrigation_feature.log

THE FEATURE
-----------
One number per county: irrigated share of corn for grain from the 2007
Census of Agriculture, or from 2012 if 2007 was withheld, or from 2017 if
both were. Counties withheld in all three stay missing, which LightGBM
handles itself. The three censuses correlate at 0.97 or more, so the
share is treated as fixed. It holds acreage and no yields, but the
fallbacks do use censuses taken after some of the seasons predicted.

TWO CONTROLS
------------
shuffled   the same shares dealt out to the wrong counties. Any change
           here is the effect of adding a column, not of its content.
longitude  the county's longitude instead. A fixed county number can help
           simply by telling the trees where a county is. If longitude
           helps as much as irrigation, location is enough.

PREDICTIONS, SET DOWN BEFORE RUNNING
------------------------------------
1  Unseen year: the share helps, mostly in Nebraska, because training
   contains the same counties in other seasons.
2  Unseen state, and unseen year and state: little or no gain in
   Nebraska. Only 21 counties outside it are over 30% irrigated, too few
   to learn the relationship from.
3  Shuffled shares change nothing measurable.
4  Longitude helps in an unseen year and not in an unseen state.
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

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCHEMES = ["random", "year", "region_buffer", "state", "both_state"]
MODELS = {"baseline": [], "irrigated share": ["irrigated_share"],
          "shuffled share": ["shuffled_share"], "longitude": ["longitude"]}
T, F = base.TARGET, base.FEATURES
B, SEED = 2000, 229


def add_features(df):
    import geopandas as gpd
    s = pd.read_csv(RESULTS / "irrigation_share.csv", dtype={"fips": str})
    w = s.pivot(index="fips", columns="year", values="share")
    share = w[2007].fillna(w[2012]).fillna(w[2017])
    counties = np.sort(df.fips.unique())
    share = share.reindex(counties)
    mixed = np.random.default_rng(SEED).permutation(share.to_numpy())
    geo = gpd.read_file(ROOT / "data" / "counties.gpkg").to_crs(5070)
    lon = dict(zip(geo.fips, geo.centroid.to_crs(4326).x))
    df = df.assign(irrigated_share=df.fips.map(share),
                   shuffled_share=df.fips.map(dict(zip(counties, mixed))),
                   longitude=df.fips.map(lon))
    if df.longitude.isna().any():
        raise SystemExit("some counties have no longitude")
    print(f"irrigated share: {share.notna().sum()} of {len(share)} counties, "
          f"{share.isna().sum()} withheld in every census")
    state = df.drop_duplicates("fips").set_index("fips").state_alpha
    high = share > 0.3
    print(f"over 30% irrigated: {high[state.reindex(counties) == 'NE'].sum()} in "
          f"Nebraska, {high[state.reindex(counties) != 'NE'].sum()} elsewhere")
    return df


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def season_boot(d, a, b=None):
    """Interval for the RMSE of a, or of a minus b, resampling seasons."""
    years = np.sort(d.year.unique())
    counts = np.random.default_rng(SEED).multinomial(
        len(years), np.full(len(years), 1 / len(years)), size=B)
    g = d.groupby("year")
    n = counts @ g.size().reindex(years).to_numpy()

    def one(c):
        sse = (d[c] ** 2).groupby(d.year).sum().reindex(years).to_numpy()
        return np.sqrt(counts @ sse / n)
    v = one(a) if b is None else one(a) - one(b)
    return np.percentile(v, [2.5, 97.5])


def breakdown(long):
    """Where the gain falls. Added after the first run, to see why the
    share helped outside Nebraska as well."""
    rows = []
    for scheme, d in long.groupby("scheme", sort=False):
        kept = d[d.year != 2012]
        groups = [("state", s, g) for s, g in d.groupby("state_alpha")]
        groups += [("season", y, g) for y, g in d.groupby("year")]
        groups += [("all", "every season", d), ("all", "without 2012", kept)]
        for by, name, g in groups:
            rows.append({"scheme": scheme, "by": by, "group": name, "n": len(g),
                         **{f"rmse {m}": rmse(g[m]) for m in MODELS},
                         **{f"bias {m}": g[m].mean() for m in MODELS}})
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "irrigation_feature_breakdown.csv", index=False)
    print("\n--- where the gain falls, year and state held out ---")
    show = r[r.scheme == "both_state"][["by", "group", "n", "rmse baseline",
        "rmse irrigated share", "bias baseline", "bias irrigated share"]]
    print(show.round(1).to_string(index=False))


def main() -> None:
    tee_to("irrigation_feature")
    if "--breakdown" in sys.argv:       # from saved predictions, seconds
        breakdown(pd.read_parquet(ROOT / "data" / "predictions_irrigation.parquet"))
        return
    t0 = time.time()
    df = add_features(base.load())
    nbrs = rob.district_neighbours(df)
    fold_lists = {s: list(rob.folds(df, s, nbrs)) for s in SCHEMES}
    total = sum(len(v) for v in fold_lists.values())
    print(f"rows {len(df):,}   {total} folds, {len(MODELS)} models each")

    out, done = [], 0
    for scheme, folds in fold_lists.items():
        errs = {m: np.full(len(df), np.nan) for m in MODELS}
        for i, (_, tr, te) in enumerate(folds, 1):
            train, test = df[tr], df[te]
            line = base.trend(train)
            for m, extra in MODELS.items():
                g = LGBMRegressor(**base.PARAMS)
                g.fit(train[F + extra], train[T] - line(train.year))
                errs[m][te] = g.predict(test[F + extra]) + line(test.year) - test[T]
            done += 1
            if i % max(1, len(folds) // 5) == 0 or i == len(folds):
                el = (time.time() - t0) / 60
                print(f"    {scheme:<14} {i:>4}/{len(folds)}   {el:5.1f} min, "
                      f"~{el / done * (total - done):5.1f} min left", flush=True)
        if any(np.isnan(e).any() for e in errs.values()):
            raise SystemExit(f"{scheme}: some rows were never predicted")
        out.append(df[["fips", "year", "state_alpha", "region", T]].assign(
            scheme=scheme, **errs))
    long = pd.concat(out, ignore_index=True)

    # the baseline should be the model already in the README
    old = pd.read_parquet(ROOT / "data" / "predictions_robust.parquet")
    old = old[old.model == "gbm_detrended"]
    j = long.merge(old[["fips", "year", "scheme", "y_true", "y_pred"]],
                   on=["fips", "year", "scheme"], how="left")
    gap = (j.baseline - (j.y_pred - j.y_true)).abs().max()
    print(f"\nbaseline against 11's saved predictions: largest difference {gap:.2e} "
          f"bu {'(reproduced)' if gap < 1e-6 else '(NOT the same model: check)'}")

    where = {"all counties": long.year > 0,
             "Nebraska": long.state_alpha == "NE",
             "outside Nebraska": long.state_alpha != "NE"}
    scores, diffs = [], []
    for scheme in SCHEMES:
        print(f"\n--- {scheme} ---")
        for place, mask in where.items():
            d = long[mask & (long.scheme == scheme)]
            print(f"  {place}: baseline RMSE {rmse(d.baseline):.2f}")
            for m in MODELS:
                lo, hi = season_boot(d, m)
                scores.append({"scheme": scheme, "place": place, "model": m,
                               "rmse": rmse(d[m]), "lo95": lo, "hi95": hi,
                               "bias": d[m].mean(), "n": len(d)})
            pairs = [(m, "baseline") for m in list(MODELS)[1:]]
            pairs.append(("irrigated share", "longitude"))
            for a, b in pairs:
                est = rmse(d[a]) - rmse(d[b])
                lo, hi = season_boot(d, a, b)
                clear = "yes" if lo * hi > 0 else "no"
                print(f"    {a + ' minus ' + b:<34} {est:+6.2f} "
                      f"[{lo:+6.2f}, {hi:+6.2f}]  clear: {clear}")
                diffs.append({"scheme": scheme, "place": place,
                              "comparison": f"{a} minus {b}", "difference": est,
                              "lo95": lo, "hi95": hi, "clear": clear})
    print("\n  negative means the first model has the lower error")

    print("\n--- Nebraska in 2012: mean error, west and east of 99 W ---")
    ne = long.merge(df[["fips", "year", "longitude"]].rename(
        columns={"longitude": "lon"}), on=["fips", "year"])
    ne = ne[(ne.state_alpha == "NE") & (ne.year == 2012)]
    ne["side"] = np.where(ne.lon < -99, "west", "east")
    tab = ne.groupby(["scheme", "side"], sort=False)[list(MODELS)].mean()
    print(tab.round(1).to_string())
    for (scheme, side), r in tab.iterrows():
        for m in MODELS:
            scores.append({"scheme": scheme, "place": f"Nebraska 2012, {side}",
                           "model": m, "bias": r[m],
                           "n": int(((ne.scheme == scheme) & (ne.side == side)).sum())})

    long.to_parquet(ROOT / "data" / "predictions_irrigation.parquet", index=False)
    pd.DataFrame(scores).to_csv(RESULTS / "irrigation_feature_scores.csv", index=False)
    pd.DataFrame(diffs).to_csv(RESULTS / "irrigation_feature_differences.csv", index=False)
    breakdown(long)
    print("\nwritten: data/predictions_irrigation.parquet and three tables in results/")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
