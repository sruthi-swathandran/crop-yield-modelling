"""
Export what the interactive map and the Streamlit app show, as small
files in docs/ that GitHub Pages can serve and the app can read.

    python src/22_export_web.py

Writes  docs/counties.geojson   county outlines, simplified
        docs/data.json          yields, predictions and errors
        docs/curves.json        NDVI curves, loaded when a county is clicked

Everything comes from files earlier scripts saved; nothing is refitted.

WHAT IS IN data.json
--------------------
For every county and year with a published yield:
  2008 to 2021   actual yield; gradient boosting's prediction with random
                 folds and with a year and a state held out (11)
  2022 to 2024   actual yield; the prediction from models trained on
                 2008 to 2021, for all states and with the state held out (15)
For Iowa 2017 to 2024, the MODIS and Sentinel-2 predictions with a
year and a district held out (18).

The two pairs of predictions answer different questions and the page
labels them separately; they are stored in the same two slots only to
keep the file small.
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
CURVE = [f"ndvi_{i:02d}" for i in range(1, 15)]


def r1(x):
    return None if pd.isna(x) else round(float(x), 1)


def r3(x):
    return None if pd.isna(x) else round(float(x), 3)


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    tables = [pd.read_parquet(DATA / "model_table.parquet")]
    if (DATA / "model_table_recent.parquet").exists():
        tables.append(pd.read_parquet(DATA / "model_table_recent.parquet"))
    mt = pd.concat(tables, ignore_index=True)

    # --- predictions --------------------------------------------------
    rob = pd.read_parquet(DATA / "predictions_robust.parquet")
    rob = rob[rob.model == "gbm_detrended"]
    a = rob[rob.scheme == "random"][["fips", "year", "y_true", "y_pred"]].rename(
        columns={"y_pred": "p1"})
    b = rob[rob.scheme == "both_state"][["fips", "year", "y_pred"]].rename(
        columns={"y_pred": "p2"})
    past = a.merge(b, on=["fips", "year"])
    fut = pd.read_parquet(DATA / "predictions_future.parquet")
    fut = fut[fut.model == "gbm_detrended"]
    fa = fut[fut.scheme == "future"][["fips", "year", "y_true", "y_pred"]].rename(
        columns={"y_pred": "p1"})
    fb = fut[fut.scheme == "future_state"][["fips", "year", "y_pred"]].rename(
        columns={"y_pred": "p2"})
    pred = pd.concat([past, fa.merge(fb, on=["fips", "year"])], ignore_index=True)

    y = {}
    for r in pred.itertuples():
        y.setdefault(r.fips, {})[str(r.year)] = [r1(r.y_true), r1(r.p1), r1(r.p2)]

    s2 = {}
    p2 = DATA / "predictions_s2.parquet"
    if p2.exists():
        s = pd.read_parquet(p2)
        s = s[(s.model == "gbm") & (s.scheme == "year_district")]
        w = s.pivot_table(index=["fips", "year", "y_true"], columns="sensor",
                          values="y_pred").reset_index()
        for r in w.itertuples():
            s2.setdefault(r.fips, {})[str(r.year)] = [r1(r.y_true), r1(r.modis), r1(r.s2)]

    # Headline numbers for the page, computed rather than typed.
    def rmse(d, col):
        return float(np.sqrt(np.mean((d[col] - d.y_true) ** 2)))
    summary = {
        "past_random": rmse(past, "p1"), "past_strict": rmse(past, "p2"),
        "future_all": rmse(fa.merge(fb, on=["fips", "year"]), "p1"),
        "future_state": rmse(fa.merge(fb, on=["fips", "year"]), "p2"),
    }

    names = (mt[["fips", "county_name", "state_alpha"]].drop_duplicates("fips")
             .set_index("fips"))
    counties = {f: [r.county_name.title(), r.state_alpha] for f, r in names.iterrows()}
    years = sorted(pred.year.unique().tolist())
    data = {"years": years, "counties": counties, "y": y, "s2": s2, "summary": summary}
    (DOCS / "data.json").write_text(json.dumps(data, separators=(",", ":")))

    # --- curves -------------------------------------------------------
    curves = {}
    for r in mt[["fips", "year"] + CURVE].itertuples(index=False):
        curves.setdefault(r[0], {})[str(r[1])] = [r3(v) for v in r[2:]]
    s2c = {}
    files = sorted((DATA / "s2").glob("s2_ndvi_20[0-9][0-9].parquet"))
    if files:
        sv = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        sv.loc[sv.clear_share < 0.30, "ndvi"] = np.nan
        for (f, yr), g in sv.groupby(["fips", "year"]):
            g = g.set_index("window").reindex(range(1, 15))
            s2c.setdefault(f, {})[str(yr)] = [r3(v) for v in g.ndvi]
    (DOCS / "curves.json").write_text(json.dumps({"modis": curves, "s2": s2c},
                                                 separators=(",", ":")))

    # --- outlines -----------------------------------------------------
    # Simplified in an equal-area projection to about 400 m, then back to
    # lon/lat with coordinates rounded to about 10 m. Enough for a state
    # map, and small enough to load quickly.
    c = gpd.read_file(DATA / "counties.gpkg", layer="counties")
    c = c[c.fips.isin(counties)][["fips", "geometry"]]
    c = c.to_crs("EPSG:5070")
    c["geometry"] = c.geometry.simplify(400, preserve_topology=True)
    c = c.to_crs("EPSG:4326")
    gj = json.loads(c.to_json(drop_id=True))
    for ft in gj["features"]:
        def rnd(o):
            if isinstance(o, (list, tuple)):
                return [rnd(v) for v in o] if not isinstance(o[0], (int, float)) \
                    else [round(o[0], 4), round(o[1], 4)]
            return o
        ft["geometry"]["coordinates"] = rnd(ft["geometry"]["coordinates"])
    (DOCS / "counties.geojson").write_text(json.dumps(gj, separators=(",", ":")))

    for f in ("counties.geojson", "data.json", "curves.json"):
        print(f"  docs/{f}  {(DOCS / f).stat().st_size / 1e6:.2f} MB")
    print(f"  counties {len(counties)}, years {years[0]}-{years[-1]}, "
          f"county-years {len(pred):,}, Iowa Sentinel-2 county-years "
          f"{sum(len(v) for v in s2.values())}")
    print(f"  RMSE: random {summary['past_random']:.1f}, year and state held out "
          f"{summary['past_strict']:.1f}, 2022-2024 {summary['future_all']:.1f}")


if __name__ == "__main__":
    main()
