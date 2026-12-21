"""
Sentinel-2 at 10 m for 20 Iowa counties, 2024, weighted by the 10 m and
by the 30 m corn map.

    python src/23a_probe_s2_10m.py        (county list)
    python src/23b_export_corn10.py       (cropyield-cdl, 10 m masks)
    python src/23_extract_s2_10m.py       (about 3.6 hours)

Writes data/s2_10m/s2_10m_2024.parquet, one row per county and window.
Saved after every county; a rerun carries on.

WHAT IS HELD FIXED
------------------
The dates are the ones 17 already used, read from its output rather
than chosen again. Both sensors' grids, the cloud screen, the season
windows and the counties are then identical, and the only thing that
varies is resolution. Choosing dates afresh would let a different date
masquerade as a resolution effect.

THREE NUMBERS PER COUNTY-WINDOW
-------------------------------
  ndvi_10_10   10 m imagery, 10 m corn map
  ndvi_10_30   10 m imagery, 30 m corn map
  (17 already holds 20 m imagery with the 30 m corn map)

So 17 to ndvi_10_30 is the effect of finer imagery, and ndvi_10_30 to
ndvi_10_10 is the effect of a finer mask, measured on the same pixels
of the same scenes.

WHAT 23a ALREADY SHOWED
-----------------------
In Story County, with the 30 m map, pixels at least 90% corn rise only
from 39.7% at 20 m to 40.9% at 10 m, against a ceiling of 42.1% set by
how much of the county is corn at all. A 30 m map therefore already
reaches 97% of the purity available at 10 m, because Iowa corn fields
are far larger than 30 m and only the field edges are mixed. The
prediction made before this run: the 10 m mask moves county NDVI by
well under 0.01 and does not improve the yield prediction. The purity
figures here test that across twenty counties rather than one.
"""

import os
import time
from pathlib import Path

for k, v in {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
             "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
             "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
             "GDAL_HTTP_MULTIPLEX": "YES", "GDAL_HTTP_VERSION": "2",
             "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "3"}.items():
    os.environ.setdefault(k, v)

import importlib

import geopandas as gpd
import numpy as np
import pandas as pd
import pystac_client
import rioxarray  # noqa: F401
from rasterio.enums import Resampling
from rasterio.features import geometry_mask

from runlog import tee_to
from rasterio.errors import WindowError
from rioxarray.exceptions import NoDataInBounds, OneDimensionalRaster

# Geometry that does not overlap usable raster: an answer, not a fault.
OUT_OF_BOUNDS = (NoDataInBounds, OneDimensionalRaster, WindowError)


m17 = importlib.import_module("17_extract_s2")

ROOT = Path(__file__).resolve().parent.parent
COUNTIES = ROOT / "data" / "counties.gpkg"
S2_10M = ROOT / "data" / "s2_10m"
CORN30 = ROOT / "data" / "s2" / "corn30" / "2024"
CORN10 = S2_10M / "corn10" / "2024"
OUT = S2_10M / "s2_10m_2024.parquet"
PART = S2_10M / "partial_10m_2024.csv"
YEAR = 2024
PURE = 0.9


def read_scene_10m(it, geom):
    """Red and near infrared at native 10 m, and the scene classification
    at its native 20 m resampled onto that grid."""
    out = {}
    for asset in ("B04", "B08", "SCL"):
        masked = asset != "SCL"

        def read(href=it.assets[asset].href, masked=masked):
            a = rioxarray.open_rasterio(m17.pc.sign(href), masked=masked).squeeze()
            g = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(a.rio.crs)
            return a.rio.clip_box(*g.total_bounds).load()
        out[asset] = m17.with_retries(read, label=asset)
    if out["SCL"].shape != out["B04"].shape:
        out["SCL"] = out["SCL"].rio.reproject_match(out["B04"],
                                                    resampling=Resampling.nearest)
    return out


def county_on_date(scenes, geom, masks, totals):
    """Weighted NDVI under each corn map, plus purity, for one date."""
    num = {k: 0.0 for k in masks}
    den = {k: 0.0 for k in masks}
    pure = {k: [0, 0] for k in masks}
    used = 0
    for s in scenes.itertuples():
        try:
            b = read_scene_10m(s.item, geom)
        except Exception as e:                       # noqa: BLE001
            if not isinstance(e, OUT_OF_BOUNDS):
                print(f"      skipping {s.item.id}: {type(e).__name__}", flush=True)
            continue
        used += 1
        red = b["B04"]
        offset = m17.detect_offset(red.values, s.baseline)
        r = (red.values.astype("float64") - offset) * 1e-4
        n = (b["B08"].values.astype("float64") - offset) * 1e-4
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (n - r) / (n + r)
        g = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(red.rio.crs)
        inside = ~geometry_mask(g.geometry, out_shape=red.shape,
                                transform=red.rio.transform())
        clear = inside & np.isin(b["SCL"].values, m17.GOOD_SCL) & np.isfinite(ndvi)
        for k, m in masks.items():
            f = m.rio.reproject_match(red, resampling=Resampling.average).values.astype("float64")
            ok = clear & np.isfinite(f)
            with np.errstate(invalid="ignore"):
                num[k] += float(np.sum(np.where(ok, ndvi * f, 0.0)))
            den[k] += float(np.sum(np.where(ok, f, 0.0)))
            pure[k][0] += int(np.sum(inside & np.isfinite(f) & (f >= PURE)))
            pure[k][1] += int(np.sum(inside & np.isfinite(f)))
    out = {}
    for k in masks:
        out[f"ndvi_{k}"] = num[k] / den[k] if den[k] > 0 else np.nan
        out[f"clear_{k}"] = min(1.0, den[k] / totals[k]) if totals[k] > 0 else 0.0
        out[f"pure_{k}"] = pure[k][0] / max(pure[k][1], 1)
    out["scenes"] = used
    return out


def main() -> None:
    # A county-window needs 1.89 scenes on average, since Iowa counties
    # often straddle a tile boundary, so all fourteen windows take about
    # seven hours. --windows 6,8,10,12 measures the resolution effect
    # across the season in about two, at the cost of the yield test,
    # which needs a whole curve.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="all",
                    help="'all' or a list such as 6,8,10,12")
    want = ap.parse_args().windows
    keep = None if want == "all" else {int(w) for w in want.split(",")}
    tee_to("s2_10m")
    try:
        pd.DataFrame({"x": [1]}).to_parquet(__import__("io").BytesIO())
    except ImportError as e:
        raise SystemExit(f"cannot write parquet ({e}); use the cropyield environment")
    if OUT.exists():
        print(f"{OUT.name} already exists; delete it to rerun")
        return

    pick = pd.read_csv(S2_10M / "counties.csv", dtype={"fips": str})
    counties = gpd.read_file(COUNTIES, layer="counties").set_index("fips")
    base = pd.read_parquet(ROOT / "data" / "s2" / f"s2_ndvi_{YEAR}.parquet")
    base = base[base.fips.isin(pick.fips)]
    if keep:
        base = base[base.window.isin(keep)]
        print(f"windows: {sorted(keep)}")
    print(f"counties {len(pick)}, county-windows with a date in 17: "
          f"{base.date.notna().sum()} of {len(base)}")

    cat = pystac_client.Client.open(m17.STAC)
    sc = m17.scenes_for_year(cat, counties.loc[pick.fips].total_bounds, YEAR)
    print(f"scenes under {m17.MAX_CLOUD}% cloud, duplicates removed: {len(sc)}")

    done = set(pd.read_csv(PART, dtype={"fips": str}).fips) if PART.exists() else set()
    todo = pick[~pick.fips.isin(done)]
    print(f"already done: {len(done)}; to do: {len(todo)}", flush=True)

    t0 = time.time()
    for k, row in enumerate(todo.itertuples(), 1):
        geom = counties.loc[row.fips, "geometry"]
        masks = {}
        for name, path in (("10", CORN10 / f"{row.fips}.tif"),
                           ("30", CORN30 / f"{row.fips}.tif")):
            a = rioxarray.open_rasterio(path).squeeze().astype("float32")
            masks[name] = a.rio.write_nodata(np.nan)
        # Corn weight inside the county, in 10 m pixel units, for the
        # clear share: each map's own pixel count scaled to 10 m.
        totals = {}
        g5070 = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs("EPSG:5070")
        for name, m in masks.items():
            ins = ~geometry_mask(g5070.geometry, out_shape=m.shape,
                                 transform=m.rio.transform())
            scale = 1.0 if name == "10" else 9.0
            totals[name] = float(np.nansum(np.where(ins, m.values, 0))) * scale

        here = base[base.fips == row.fips]
        rows = []
        for r in here.itertuples():
            if not isinstance(r.date, str):
                rows.append({"fips": row.fips, "year": YEAR, "window": r.window,
                             "date": None, "scenes": 0})
                continue
            cand = sc[(sc.date == pd.Timestamp(r.date)) & sc.intersects(geom)]
            res = county_on_date(cand, geom, masks, totals) if len(cand) else {"scenes": 0}
            rows.append({"fips": row.fips, "year": YEAR, "window": r.window,
                         "date": r.date, **res})
        pd.DataFrame(rows).to_csv(PART, mode="a", header=not PART.exists(), index=False)
        el = time.time() - t0
        print(f"  {len(done) + k:>2}/{len(pick)} {row.fips} {row.county[:16]:<16} "
              f"{el/3600:5.2f} h, ~{(len(todo) - k) * el / k / 3600:5.2f} h left",
              flush=True)

    df = pd.read_csv(PART, dtype={"fips": str}).drop_duplicates(["fips", "window"], keep="last")
    df.to_parquet(OUT, index=False)
    ok = df[df.ndvi_30.notna()]
    print(f"\n  rows {len(df)}, counties {df.fips.nunique()}, "
          f"with a value {len(ok)}")
    print(f"  pixels at least {PURE:.0%} corn: 30 m map {100*ok.pure_30.mean():.1f}%, "
          f"10 m map {100*ok.pure_10.mean():.1f}%")
    print(f"  NDVI, 10 m map minus 30 m map: mean "
          f"{(ok.ndvi_10 - ok.ndvi_30).mean():+.4f}, "
          f"largest {(ok.ndvi_10 - ok.ndvi_30).abs().max():.4f}")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
