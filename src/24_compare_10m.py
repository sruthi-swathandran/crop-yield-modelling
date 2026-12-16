"""
Does a finer grid, or a finer crop mask, change county corn NDVI enough
to matter?

    python src/24_compare_10m.py

Runs in the cropyield environment, under a minute.

Reads   data/s2_10m/s2_10m_2024.parquet, data/s2/s2_ndvi_*.parquet,
        data/s2_10m/counties.csv, data/model_table_recent.parquet
Writes  results/tenm_decomposition.csv, results/tenm_predictions.csv,
        logs/compare_10m.log

THREE VERSIONS OF THE SAME COUNTY-WINDOWS
-----------------------------------------
  20 m imagery, 30 m corn map   what 18 compared against MODIS
  10 m imagery, 30 m corn map   + finer imagery
  10 m imagery, 10 m corn map   + a finer mask, possible only in 2024

Same twenty Iowa counties, same fourteen windows, same dates, same
scenes, same cloud screen. Each step up changes one thing.

WHY NOT SIMPLY SCORE YIELDS
---------------------------
Fifteen of the twenty counties have a published 2024 yield. Fifteen
rows of one season cannot separate two feature sets, and reporting an
RMSE from them would invite more weight than they carry.

The better question needs no yields at all: feed each of the three
feature sets to the same model, trained on 20 m Sentinel-2 from 2017 to
2023, and see how far the predictions move. That converts an NDVI
difference into bushels through the function that actually uses it. A
fifteen-county RMSE is reported afterwards, labelled for what it is.

THE PREDICTION MADE BEFORE THE RUN
----------------------------------
23a found that in Story County, with the 30 m map, the share of pixels
at least 90% corn rises only from 39.7% at 20 m to 40.9% at 10 m,
against a ceiling of 42.1% set by how much of the county is corn.
A 30 m map therefore already captures 97% of the purity available,
because Iowa corn fields are far larger than 30 m and only their edges
are mixed. The prediction: the 10 m mask moves county NDVI by well
under 0.01 and does not change the yield prediction.
"""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from runlog import tee_to

m07 = importlib.import_module("07_features")
base = importlib.import_module("09_baseline_gbm")
c18 = importlib.import_module("18_compare_s2")

ROOT = Path(__file__).resolve().parent.parent
S2 = ROOT / "data" / "s2"
S2_10M = ROOT / "data" / "s2_10m"
RESULTS = ROOT / "results"
T, F = base.TARGET, base.FEATURES
MIN_CLEAR, MIN_WINDOWS = 0.30, 8
YEAR = 2024
VARIANTS = ["20m_mask30", "10m_mask30", "10m_mask10"]
LABEL = {"20m_mask30": "20 m imagery, 30 m map", "10m_mask30": "10 m imagery, 30 m map",
         "10m_mask10": "10 m imagery, 10 m map"}


def curve_table(long, value, clear):
    """One row per county with ndvi_01..ndvi_14 and the phenology set."""
    d = long.copy()
    d.loc[d[clear] < MIN_CLEAR, value] = np.nan
    wide = (d.pivot_table(index="fips", columns="window", values=value)
            .reindex(columns=range(1, 15)).rename(columns=lambda c: f"ndvi_{int(c):02d}"))
    recs = []
    for fips, g in d.sort_values("window").groupby("fips"):
        r = m07.phenology(g.window.to_numpy(), g[value].to_numpy(dtype="float64"))
        if r is not None:
            recs.append({"fips": fips, **r})
    phen = pd.DataFrame(recs).set_index("fips")
    out = phen.join(wide).reset_index()
    return out.rename(columns={"composites_above_0.7": "composites_above_07"})


def main() -> None:
    tee_to("compare_10m")
    pick = pd.read_csv(S2_10M / "counties.csv", dtype={"fips": str})
    ten = pd.read_parquet(S2_10M / f"s2_10m_{YEAR}.parquet")
    base20 = pd.read_parquet(S2 / f"s2_ndvi_{YEAR}.parquet")
    base20 = base20[base20.fips.isin(pick.fips)]

    j = ten.merge(base20[["fips", "window", "ndvi", "clear_share"]],
                  on=["fips", "window"], how="left",
                  suffixes=("", "_b")).rename(columns={"ndvi": "ndvi_20_30",
                                                       "clear_share": "clear_20"})
    paired = j[j.ndvi_30.notna() & j.ndvi_20_30.notna()]
    print(f"counties {j.fips.nunique()}, county-windows {len(j)}, "
          f"usable under both {len(paired)}")

    # --- what each step changes ------------------------------------
    img = paired.ndvi_30 - paired.ndvi_20_30
    msk = paired.ndvi_10 - paired.ndvi_30
    rows = [
        {"step": "finer imagery, 20 m to 10 m", "mean": img.mean(), "sd": img.std(),
         "max_abs": img.abs().max(), "n": len(img)},
        {"step": "finer mask, 30 m to 10 m", "mean": msk.mean(), "sd": msk.std(),
         "max_abs": msk.abs().max(), "n": len(msk)},
    ]
    dec = pd.DataFrame(rows)
    print("\n--- change in county NDVI from each step, same scenes and dates ---")
    print(dec.round(4).to_string(index=False))
    print(f"\n  pixels at least 90% corn on the 10 m grid: "
          f"{100 * paired.pure_30.mean():.1f}% with the 30 m map, "
          f"{100 * paired.pure_10.mean():.1f}% with the 10 m map")

    # --- the mechanism ----------------------------------------------
    share = pick.set_index("fips").corn_share
    per = (paired.assign(msk=msk.values, img=img.values).groupby("fips")
           .agg(mask_effect=("msk", "mean"), img_effect=("img", "mean")).join(share))
    r_mask = per.mask_effect.abs().corr(per.corn_share)
    print("\n--- does the mask matter more where corn is scarcer? ---")
    print(f"  correlation of |mask effect| with county corn share: {r_mask:+.2f}")
    thirds = per.assign(third=pd.qcut(per.corn_share, 3,
                                      labels=["least corn", "middle", "most corn"]))
    print(thirds.groupby("third", observed=True)
          .agg(corn_share=("corn_share", "mean"),
               mask_effect=("mask_effect", lambda s: s.abs().mean()))
          .round(4).to_string())

    # --- what it does to a prediction -------------------------------
    print("\n--- fitting on 20 m Sentinel-2, 2017 to 2023 ---")
    s2all = c18.s2_features()
    md = c18.modis_features(sorted(s2all.year.unique()))
    # Keys and the target from the MODIS table, features from Sentinel-2.
    # Merging both whole tables would collide: they carry the same feature
    # names, which is the point of the comparison.
    keys = ["fips", "year", "region", "state_alpha", T]
    train = (md.loc[md.year <= 2023, keys]
             .merge(s2all.loc[s2all.year <= 2023, ["fips", "year"] + F],
                    on=["fips", "year"])
             .dropna(subset=[T]))
    train = train[train[F].notna().sum(axis=1) >= MIN_WINDOWS + 6]
    print(f"  training rows {len(train):,}, counties {train.fips.nunique()}, "
          f"2017 to 2023")
    m = LGBMRegressor(**base.PARAMS)
    line = base.trend(train)
    m.fit(train[F], train[T] - line(train.year))

    feats = {
        "20m_mask30": curve_table(j, "ndvi_20_30", "clear_20"),
        "10m_mask30": curve_table(j, "ndvi_30", "clear_30"),
        "10m_mask10": curve_table(j, "ndvi_10", "clear_10"),
    }
    common = set.intersection(*[set(f.fips) for f in feats.values()])
    preds = {}
    for k, f in feats.items():
        f = f[f.fips.isin(common)].sort_values("fips").reset_index(drop=True)
        preds[k] = pd.Series(m.predict(f[F]) + line(np.full(len(f), YEAR)),
                             index=f.fips)
    p = pd.DataFrame(preds)
    print(f"\n--- 2024 predictions for the same {len(p)} counties, "
          f"one model, three feature sets ---")
    print(f"  mean prediction: " + ", ".join(
        f"{LABEL[k]} {p[k].mean():.1f}" for k in VARIANTS))
    for a, b in (("10m_mask30", "20m_mask30"), ("10m_mask10", "10m_mask30")):
        d = p[a] - p[b]
        print(f"  {LABEL[a]} minus {LABEL[b]}: mean {d.mean():+.2f} bu/acre, "
              f"largest {d.abs().max():.2f}")

    # --- the fifteen counties that have a yield ---------------------
    y = pd.read_parquet(ROOT / "data" / "model_table_recent.parquet")
    y = y[(y.year == YEAR) & y.fips.isin(p.index)][["fips", T]].set_index("fips")
    sc = p.join(y, how="inner")
    print(f"\n--- the {len(sc)} of these counties with a published 2024 yield ---")
    print("  indicative only: fifteen counties in one season cannot separate "
          "two feature sets")
    for k in VARIANTS:
        e = sc[k] - sc[T]
        print(f"  {LABEL[k]:<24} RMSE {np.sqrt((e ** 2).mean()):5.1f}  bias {e.mean():+5.1f}")

    RESULTS.mkdir(exist_ok=True)
    dec.to_csv(RESULTS / "tenm_decomposition.csv", index=False)
    p.join(y, how="left").to_csv(RESULTS / "tenm_predictions.csv")
    print(f"\nwritten: {RESULTS / 'tenm_decomposition.csv'}, "
          f"{RESULTS / 'tenm_predictions.csv'}")


if __name__ == "__main__":
    main()
