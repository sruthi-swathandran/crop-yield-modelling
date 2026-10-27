"""
Sentinel-2 against MODIS for predicting county corn yield: same Iowa
county-years, same features, same models, same folds.

    python src/18_compare_s2.py

Reads   data/s2/s2_ndvi_*.parquet, data/model_table.parquet,
        data/model_table_recent.parquet, data/s2/corn30/, data/counties.gpkg
Writes  data/predictions_s2.parquet
        results/s2_scores.csv, results/s2_differences.csv,
        results/s2_by_corn_share.csv, results/s2_vs_modis_windows.csv
        logs/compare_s2.log

THE QUESTION
------------
Holding everything else fixed, does a Sentinel-2 feature set predict
county corn yield better than a MODIS one?

Both sensors go through the same feature function (07's phenology) on
the same 14 windows, so each model sees 24 features with the same names
and meanings. Only the satellite behind the numbers differs.

WHAT DIFFERS BETWEEN THE SENSORS, STATED
----------------------------------------
Pixel size: Sentinel-2 at 20 m, about 43% of Story County's pixels at
least 90% corn; MODIS at 250 m, almost none.

Compositing: MOD13Q1 keeps, pixel by pixel, the best of 16 days, which
in practice favours the greenest. Sentinel-2 here is the single
clearest date in each window, so it reads lower on average (about 0.07)
and lower still late in a window during drydown. A tree model learns
each sensor's own scale, so a constant offset does not matter; the
day-to-day noise of a single date does.

Coverage: a Sentinel-2 window counts only if at least 30% of the
county's corn was clear that day. Fewer than 8 usable windows and the
county-year is dropped for both sensors, so the rows stay identical.
2017 loses the most, since only Sentinel-2A was flying for half of it.

THE MECHANISM TEST
------------------
If finer pixels are what help, the help should be largest where MODIS
pixels are most mixed: counties with less corn. Errors are split into
thirds by county corn share and compared within each third.

FOLDS
-----
Iowa has nine agricultural statistics districts and eight seasons here.
random (5 folds), year (8), district (9), and year and district
together (72). Intervals resample the eight seasons, paired between
sensors.
"""

import importlib
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401
from rasterio.features import geometry_mask
from sklearn.model_selection import KFold

from runlog import tee_to

m07 = importlib.import_module("07_features")
base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")

ROOT = Path(__file__).resolve().parent.parent
S2DIR = ROOT / "data" / "s2"
RESULTS = ROOT / "results"
T, F = base.TARGET, base.FEATURES
MIN_CLEAR = 0.30
MIN_WINDOWS = 8
SEED = 31
B = 2000
SCHEMES = ["random", "year", "district", "year_district"]
MODELS = ["gbm", "ridge", "peak_lin"]


# ------------------------------------------------------------------
# features
# ------------------------------------------------------------------

def s2_features() -> pd.DataFrame:
    files = sorted(S2DIR.glob("s2_ndvi_20[0-9][0-9].parquet"))
    s2 = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    s2.loc[s2.clear_share < MIN_CLEAR, "ndvi"] = np.nan
    wide = (s2.pivot_table(index=["fips", "year"], columns="window", values="ndvi")
            .reindex(columns=range(1, 15))
            .rename(columns=lambda c: f"ndvi_{int(c):02d}"))
    recs = []
    for (fips, year), g in s2.sort_values("window").groupby(["fips", "year"]):
        r = m07.phenology(g.window.to_numpy(), g.ndvi.to_numpy(dtype="float64"))
        if r is not None:
            recs.append({"fips": fips, "year": year, **r})
    phen = pd.DataFrame(recs).set_index(["fips", "year"])
    out = phen.join(wide).reset_index()
    return out.rename(columns={"composites_above_0.7": "composites_above_07"})


def modis_features(years) -> pd.DataFrame:
    parts = [pd.read_parquet(ROOT / "data" / "model_table.parquet")]
    recent = ROOT / "data" / "model_table_recent.parquet"
    if recent.exists():
        parts.append(pd.read_parquet(recent))
    m = pd.concat(parts, ignore_index=True)
    m = m.rename(columns={"composites_above_0.7": "composites_above_07"})
    m = m[(m.state_alpha == "IA") & m.year.isin(years)].dropna(subset=[T])
    m["region"] = m.state_alpha + "-" + m.asd.astype(str)
    return m


def corn_share(ia, years):
    """Share of each county's land in corn, mean over the years, from
    the 30 m maps 17c exported."""
    out = {}
    for row in ia.itertuples():
        vals = []
        for y in years:
            p = S2DIR / "corn30" / str(y) / f"{row.fips}.tif"
            if not p.exists():
                continue
            a = rioxarray.open_rasterio(p).squeeze()
            g = gpd.GeoSeries([row.geometry], crs="EPSG:4326").to_crs(a.rio.crs)
            inside = ~geometry_mask(g.geometry, out_shape=a.shape, transform=a.rio.transform())
            vals.append(float(a.values[inside].mean()))
        if vals:
            out[row.fips] = np.mean(vals)
    return pd.Series(out, name="corn_share")


# ------------------------------------------------------------------
# folds and models
# ------------------------------------------------------------------

def folds(df, scheme):
    year, reg = df.year.to_numpy(), df.region.to_numpy()
    if scheme == "random":
        for _, te in KFold(5, shuffle=True, random_state=SEED).split(df):
            t = np.zeros(len(df), bool)
            t[te] = True
            yield ~t, t
    elif scheme == "year":
        for y in np.unique(year):
            yield year != y, year == y
    elif scheme == "district":
        for r in np.unique(reg):
            yield reg != r, reg == r
    elif scheme == "year_district":
        for y in np.unique(year):
            for r in np.unique(reg):
                t = (year == y) & (reg == r)
                if t.any():
                    yield (year != y) & (reg != r), t


def predict(model, train, test):
    if model == "gbm":
        return rob.gbm(train, test, F)[0]
    cols = {"lue": None, "peak": "ndvi_peak", "features": F}
    return np.asarray(rob.cheap_predictions(train, test, model, cols))


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main() -> None:
    tee_to("compare_s2")
    t0 = time.time()
    counties = gpd.read_file(ROOT / "data" / "counties.gpkg", layer="counties")
    ia = counties[counties.state_alpha == "IA"]

    s2 = s2_features()
    years = sorted(s2.year.unique())
    print(f"Sentinel-2 years available: {years[0]}-{years[-1]} ({len(years)})")
    if 2024 not in years:
        print("  2024 not extracted yet; results below cover the years present")
    md = modis_features(years)

    # Identical rows: county-years with a yield, a MODIS season and a
    # Sentinel-2 season with at least MIN_WINDOWS usable windows.
    s2_ok = s2[s2[[f"ndvi_{i:02d}" for i in range(1, 15)]].notna().sum(axis=1) >= MIN_WINDOWS]
    keys = md[["fips", "year"]].merge(s2_ok[["fips", "year"]], on=["fips", "year"])
    print("\n--- rows ---")
    lost = (md.groupby("year").size().rename("with_yield").to_frame()
            .join(keys.groupby("year").size().rename("both_sensors")))
    lost["dropped"] = lost.with_yield - lost.both_sensors
    print(lost.to_string())

    cols_keep = ["fips", "year", "region", "state_alpha", T]
    d_mod = keys.merge(md[cols_keep + F], on=["fips", "year"]).sort_values(["fips", "year"])
    d_s2 = (keys.merge(md[cols_keep], on=["fips", "year"])
            .merge(s2_ok[["fips", "year"] + F], on=["fips", "year"])
            .sort_values(["fips", "year"]))
    d_mod, d_s2 = d_mod.reset_index(drop=True), d_s2.reset_index(drop=True)
    assert (d_mod[["fips", "year"]].values == d_s2[["fips", "year"]].values).all()
    print(f"  rows used: {len(d_mod)}, counties {d_mod.fips.nunique()}, "
          f"districts {d_mod.region.nunique()}")

    # --- how the two curves compare -------------------------------
    print("\n--- Sentinel-2 against MODIS, window by window, same county-years ---")
    win = []
    for i in range(1, 15):
        c = f"ndvi_{i:02d}"
        a, b = d_s2[c], d_mod[c]
        ok = a.notna() & b.notna()
        win.append({"window": i, "n": int(ok.sum()), "corr": a[ok].corr(b[ok]),
                    "s2_minus_modis": float((a[ok] - b[ok]).mean())})
    win = pd.DataFrame(win)
    print(win.round(3).to_string(index=False))

    # --- predictions -----------------------------------------------
    long = []
    for sensor, d in (("modis", d_mod), ("s2", d_s2)):
        for scheme in SCHEMES:
            preds = {m: np.full(len(d), np.nan) for m in MODELS}
            for tr, te in folds(d, scheme):
                for m in MODELS:
                    preds[m][te] = predict(m, d[tr], d[te])
            for m, p in preds.items():
                long.append(d[["fips", "year", "region"]].assign(
                    sensor=sensor, scheme=scheme, model=m,
                    y_true=d[T].to_numpy(), y_pred=p))
            print(f"  {sensor:<6} {scheme:<14} done", flush=True)
    long = pd.concat(long, ignore_index=True)

    # --- scores, paired over seasons ------------------------------
    rng = np.random.default_rng(SEED)
    counts = rob.boot_counts(len(years), rng) if rob.B == B else np.stack(
        [np.bincount(rng.integers(0, len(years), len(years)), minlength=len(years))
         for _ in range(B)])
    long2 = long.assign(scheme=long.scheme + "|" + long.sensor)
    boots = rob.boot_rmse(long2, "year", counts, years)
    rows, diffs = [], []
    for s in SCHEMES:
        for m in MODELS:
            r = {}
            for sensor in ("modis", "s2"):
                g = long[(long.scheme == s) & (long.model == m) & (long.sensor == sensor)]
                r[sensor] = float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))
                lo, hi = rob.ci(boots[(f"{s}|{sensor}", m)])
                rows.append({"scheme": s, "model": m, "sensor": sensor,
                             "rmse": r[sensor], "lo95": lo, "hi95": hi})
            dlo, dhi = rob.ci(boots[(f"{s}|s2", m)] - boots[(f"{s}|modis", m)])
            diffs.append({"scheme": s, "model": m, "s2_minus_modis": r["s2"] - r["modis"],
                          "lo95": dlo, "hi95": dhi,
                          "clear": "yes" if (dlo > 0 or dhi < 0) else "no"})
    scores, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    pd.set_option("display.width", 150)
    print("\n--- RMSE, bu/acre, 95% interval from resampling seasons ---")
    print(scores.pivot_table(index=["scheme", "model"], columns="sensor",
                             values="rmse").round(2).to_string())
    print("\n--- Sentinel-2 minus MODIS, paired; negative means Sentinel-2 is better ---")
    print(diffs.round(2).to_string(index=False))

    # --- by year ---------------------------------------------------
    byy = (long[long.model == "gbm"].assign(se=lambda x: (x.y_pred - x.y_true) ** 2)
           .groupby(["scheme", "sensor", "year"]).se.mean() ** 0.5).unstack("sensor")
    byy["s2_minus_modis"] = byy.s2 - byy.modis
    print("\n--- gradient boosting by year ---")
    print(byy.round(1).to_string())

    # --- the mechanism test ---------------------------------------
    share = corn_share(ia, years)
    g = (long[(long.model == "gbm") & (long.scheme == "year_district")]
         .assign(se=lambda x: (x.y_pred - x.y_true) ** 2)
         .join(share, on="fips"))
    g["third"] = pd.qcut(g.corn_share, 3, labels=["least corn", "middle", "most corn"])
    tab = (g.groupby(["third", "sensor"], observed=True).se.mean() ** 0.5).unstack("sensor")
    tab["s2_minus_modis"] = tab.s2 - tab.modis
    rngs = g.groupby("third", observed=True).corn_share.agg(["min", "max"])
    # interval for the difference within each third, resampling seasons
    yrs = np.array(years)
    cis = {}
    for third, gt in g.groupby("third", observed=True):
        piv = gt.pivot_table(index="year", columns="sensor", values="se", aggfunc=["sum", "count"])
        sse_m, sse_s = piv[("sum", "modis")].reindex(yrs, fill_value=0).to_numpy(), \
            piv[("sum", "s2")].reindex(yrs, fill_value=0).to_numpy()
        n = piv[("count", "modis")].reindex(yrs, fill_value=0).to_numpy()
        dd = np.sqrt(counts @ sse_s / np.maximum(counts @ n, 1)) - \
            np.sqrt(counts @ sse_m / np.maximum(counts @ n, 1))
        cis[third] = rob.ci(dd)
    tab["lo95"] = [cis[t][0] for t in tab.index]
    tab["hi95"] = [cis[t][1] for t in tab.index]
    tab = tab.join(rngs)
    print("\n--- does Sentinel-2 help more where corn is scarcer? "
          "gradient boosting, year and district held out ---")
    print(tab.round(3).to_string())

    RESULTS.mkdir(exist_ok=True)
    long.to_parquet(ROOT / "data" / "predictions_s2.parquet", index=False)
    scores.to_csv(RESULTS / "s2_scores.csv", index=False)
    diffs.to_csv(RESULTS / "s2_differences.csv", index=False)
    tab.to_csv(RESULTS / "s2_by_corn_share.csv")
    win.to_csv(RESULTS / "s2_vs_modis_windows.csv", index=False)
    print(f"\nwritten: predictions and four tables. total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
