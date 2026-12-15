"""
What would Sentinel-2 at its native 10 m cost, and which counties should
it cover?

    python src/23a_probe_s2_10m.py

Runs in the cropyield environment, a few minutes.

Writes data/s2_10m/counties.csv, the counties the 10 m run will use.

WHAT THE 20 m COMPARISON COULD NOT ANSWER
-----------------------------------------
18 compared Sentinel-2 at 20 m with MODIS at 250 m and found no gain
except in 2024. Part of the case for finer pixels was never tested
there: the corn map was 30 m in every year, so a sharper mask was
impossible. USDA publishes the Cropland Data Layer at 10 m from 2024,
which makes 2024 the one season where imagery and mask can both be
fine.

WHY THIS IS A MEASUREMENT, NOT A SECOND YIELD MODEL
---------------------------------------------------
One season and a few dozen counties cannot train and test a yield
model; there are not enough rows. What they can measure is what the
resolution does to the county's corn signal, which is the thing the
purity argument is actually about:

  how many pixels are nearly pure corn at 10 m, 20 m and 250 m
  how much the county NDVI moves when the imagery gets finer
  how much it moves again when the mask gets finer
  whether either movement is larger where corn is scarcer

A yield comparison follows in 24, with the 2024 counties predicted by
models trained on 2017 to 2023, and it is reported as indicative
rather than conclusive.

TIMING
------
17b measured this connection at about 0.8 million pixels a second
however the files are read, so cost scales with pixels. The 10 m red
and near infrared bands are four times the pixels of their 20 m
overviews; the scene classification layer has no 10 m version and is
read at 20 m and resampled. This probe times a real county read and
turns it into hours for a given number of counties.
"""

import os
import time
from pathlib import Path

for k, v in {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
             "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
             "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
             "GDAL_HTTP_MULTIPLEX": "YES", "GDAL_HTTP_VERSION": "2"}.items():
    os.environ.setdefault(k, v)

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rioxarray  # noqa: F401
from rasterio.enums import Resampling

from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
COUNTIES = ROOT / "data" / "counties.gpkg"
CORN30 = ROOT / "data" / "s2" / "corn30"
OUT = ROOT / "data" / "s2_10m"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
YEAR = 2024
N_COUNTIES = 20
STORY = "19169"


def corn_share(ia, year=YEAR):
    """Share of each county's window in corn, from the 30 m maps 17c saved."""
    out = {}
    for row in ia.itertuples():
        p = CORN30 / str(year) / f"{row.fips}.tif"
        if p.exists():
            out[row.fips] = float(rioxarray.open_rasterio(p).values.mean())
    return pd.Series(out, name="corn_share")


def main() -> None:
    tee_to("probe_s2_10m")
    counties = gpd.read_file(COUNTIES, layer="counties")
    ia = counties[counties.state_alpha == "IA"]
    story = counties.loc[counties.fips == STORY, "geometry"].iloc[0]
    cat = pystac_client.Client.open(STAC)

    # --- one real read, timed at both resolutions -------------------
    its = [i for i in cat.search(collections=["sentinel-2-l2a"],
                                 intersects=story.__geo_interface__,
                                 datetime=f"{YEAR}-07-15/{YEAR}-08-10").items()
           if i.properties.get("eo:cloud_cover", 100) < 10]
    its.sort(key=lambda i: i.properties["eo:cloud_cover"])
    it = its[0]
    print(f"scene {it.id}  cloud {it.properties['eo:cloud_cover']:.1f}%  "
          f"baseline {it.properties.get('s2:processing_baseline')}")

    def read(asset, overview):
        kw = {"overview_level": overview} if overview is not None else {}
        a = rioxarray.open_rasterio(pc.sign(it.assets[asset].href), masked=True, **kw).squeeze()
        g = gpd.GeoSeries([story], crs="EPSG:4326").to_crs(a.rio.crs)
        t0 = time.time()
        sub = a.rio.clip_box(*g.total_bounds).load()
        return sub, time.time() - t0

    print("\n--- Story County, one scene ---")
    times = {}
    for label, ov in (("20 m (overview 0)", 0), ("10 m (native)", None)):
        red, t_red = read("B04", ov)
        nir, t_nir = read("B08", ov)
        res = abs(red.rio.resolution()[0])
        times[label] = t_red + t_nir
        print(f"  {label:<18} {res:>5.0f} m  {red.shape[0]}x{red.shape[1]} px  "
              f"B04 {t_red:5.1f}s + B08 {t_nir:5.1f}s = {t_red + t_nir:5.1f}s")
    scl, t_scl = read("SCL", None)
    print(f"  SCL                {abs(scl.rio.resolution()[0]):>5.0f} m  "
          f"{t_scl:.1f}s  (no 10 m version; resampled to the imagery grid)")

    # --- what the finer grid buys in purity, with the 30 m mask ------
    red10, _ = read("B04", None)
    red20, _ = read("B04", 0)
    cdl = rioxarray.open_rasterio(CORN30 / str(YEAR) / f"{STORY}.tif").squeeze()
    cdl = cdl.astype("float32").rio.write_nodata(np.nan)
    print("\n--- pixels at least 90% corn, with the 30 m corn map ---")
    for label, grid in (("Sentinel-2, 10 m", red10), ("Sentinel-2, 20 m", red20)):
        f = cdl.rio.reproject_match(grid, resampling=Resampling.average).values
        print(f"  {label:<18} {100 * np.nanmean(f >= 0.9):5.1f}%   "
              f"mean corn fraction {np.nanmean(f):.3f}")
    print("  MODIS, 250 m        almost none (see the README)")

    # --- counties for the run ---------------------------------------
    share = corn_share(ia)
    ranked = share.sort_values()
    # Spread across the corn-share range, so the mixed-pixel question
    # can be asked as well as the overall one.
    idx = np.linspace(0, len(ranked) - 1, N_COUNTIES).round().astype(int)
    chosen = ranked.iloc[idx]
    if STORY not in chosen.index:                   # keep the reference county
        chosen = pd.concat([chosen.iloc[1:], share.loc[[STORY]]]).sort_values()
    OUT.mkdir(parents=True, exist_ok=True)
    names = ia.set_index("fips").county_name
    out = pd.DataFrame({"fips": chosen.index, "county": names[chosen.index].values,
                        "corn_share": chosen.values})
    out.to_csv(OUT / "counties.csv", index=False)

    per_county_scene = times["10 m (native)"] + t_scl
    hours = len(out) * 14 * per_county_scene / 3600
    print(f"\n--- the run ---")
    print(f"  counties: {len(out)}, corn share {out.corn_share.min():.2f} "
          f"to {out.corn_share.max():.2f}")
    print(f"  one county-scene at 10 m: {per_county_scene:.1f} s "
          f"({times['10 m (native)'] / times['20 m (overview 0)']:.1f}x the 20 m read)")
    print(f"  {len(out)} counties x 14 windows: about {hours:.1f} hours")
    print(f"  written: {OUT / 'counties.csv'}")


if __name__ == "__main__":
    main()
