"""
The in-season test with the corn map a forecaster would actually have.

    python src/06_extract_ndvi.py --years 2009-2021 --mask-lag 1     (about 10 hours)
    python src/07_features.py --years 2009-2021 --ndvi-dir data/ndvi_lag1 \
        --out data/model_table_lag1.parquet
    python src/21_inseason_lagmask.py                                 (minutes)

Reads   data/model_table.parquet, data/model_table_lag1.parquet,
        data/counties.gpkg
Writes  results/inseason_lagmask.csv, logs/inseason_lagmask.log

THE GAP IN 11
-------------
11 cut the season short at late June, July and August, but weighted the
NDVI with that year's corn map at every cutoff. USDA publishes each
year's map the following February, so in July a forecaster has last
year's. In the Corn Belt's corn and soybean rotation, many of last
year's corn fields are this year's soybeans, so last year's map weights
some soybean pixels as corn. How much that costs is what this measures.

DESIGN
------
Identical rows for both versions: 2009 to 2021 (2008 has no 2007 map),
county-years with a yield and a usable season under both maps. The same
in-season features as 11 (the curve to the cutoff and four summaries of
it), the same detrended gradient boosting, the same folds. Paired
differences resample seasons.
"""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")

ROOT = Path(__file__).resolve().parent.parent
LAG_TABLE = ROOT / "data" / "model_table_lag1.parquet"
RESULTS = ROOT / "results"
CUTOFFS = [6, 8, 10, 14]
SCHEMES = ["year", "both_state"]
SEED = 51


def prep(path, years):
    d = pd.read_parquet(path).rename(columns={"composites_above_0.7": "composites_above_07"})
    d = d[d.year.isin(years)].dropna(subset=[base.TARGET])
    d["region"] = d.state_alpha + "-" + d.asd.astype(str)
    return d


def inseason(d, c):
    curve = [f"ndvi_{i:02d}" for i in range(1, c + 1)]
    v = d[curve].to_numpy(dtype="float64")
    d = d.copy()
    d["s_peak"] = np.nanmax(v, axis=1)
    d["s_mean"] = np.nanmean(v, axis=1)
    d["s_peak_at"] = np.nanargmax(np.where(np.isfinite(v), v, -1), axis=1) + 1
    d["s_last"] = v[:, -1]
    return d, curve + ["s_peak", "s_mean", "s_peak_at", "s_last"]


def main() -> None:
    tee_to("inseason_lagmask")
    if not LAG_TABLE.exists():
        raise SystemExit("no lagged table yet; run 06 with --mask-lag 1 and 07 first")
    years = range(2009, 2022)
    # Last year's masks were only ever extracted one tile per county, so the
    # comparison needs this year's table made the same way.
    cur = prep(ROOT / "data" / "one_tile" / "model_table.parquet", years)
    lag = prep(LAG_TABLE, years)
    keys = cur[["fips", "year"]].merge(lag[["fips", "year"]], on=["fips", "year"])
    cur = keys.merge(cur, on=["fips", "year"]).reset_index(drop=True)
    lag = keys.merge(lag, on=["fips", "year"]).reset_index(drop=True)
    assert (cur[["fips", "year"]].values == lag[["fips", "year"]].values).all()
    print(f"rows: {len(cur):,} county-years, {cur.fips.nunique()} counties, 2009-2021")

    # How different the two weightings make the NDVI itself.
    for i in (6, 9, 12):
        c = f"ndvi_{i:02d}"
        ok = cur[c].notna() & lag[c].notna()
        print(f"  composite {i:>2}: this year's map minus last year's, mean "
              f"{(cur[c][ok] - lag[c][ok]).mean():+.4f}, "
              f"correlation {cur[c][ok].corr(lag[c][ok]):.3f}")

    nbrs = rob.district_neighbours(cur)
    long = []
    for version, d in (("this_year_map", cur), ("last_year_map", lag)):
        for c in CUTOFFS:
            dd, feats = inseason(d, c)
            for s in SCHEMES:
                p = np.full(len(dd), np.nan)
                for _, tr, te in rob.folds(dd, s, nbrs):
                    p[te] = rob.gbm(dd[tr], dd[te], feats)[0]
                long.append(dd[["fips", "year", "region"]].assign(
                    scheme=f"{s}|c{c}", model=version,
                    y_true=dd[base.TARGET].to_numpy(), y_pred=p))
            print(f"  {version} cutoff {c} done", flush=True)
    long = pd.concat(long, ignore_index=True)

    yrs = sorted(cur.year.unique())
    counts = rob.boot_counts(len(yrs), np.random.default_rng(SEED))
    boots = rob.boot_rmse(long, "year", counts, yrs)
    rows = []
    for s in SCHEMES:
        for c in CUTOFFS:
            k = f"{s}|c{c}"
            r = {}
            for v in ("this_year_map", "last_year_map"):
                g = long[(long.scheme == k) & (long.model == v)]
                r[v] = float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))
            lo, hi = rob.ci(boots[(k, "last_year_map")] - boots[(k, "this_year_map")])
            rows.append({"scheme": s, "cutoff": c, **r,
                         "cost": r["last_year_map"] - r["this_year_map"],
                         "lo95": lo, "hi95": hi,
                         "clear": "yes" if (lo > 0 or hi < 0) else "no"})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print("\n--- gradient boosting RMSE by cutoff; cost = last year's map minus this year's ---")
    print(res.round(2).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "inseason_lagmask.csv", index=False)
    print(f"\nwritten: {RESULTS / 'inseason_lagmask.csv'}")


if __name__ == "__main__":
    main()
