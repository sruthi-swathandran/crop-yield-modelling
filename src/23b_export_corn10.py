"""
The 10 metre corn map for the counties the 10 m run will use.

    conda activate cropyield-cdl
    python src/23b_export_corn10.py

Writes data/s2_10m/corn10/2024/FIPS.tif, uint8, 1 = corn, EPSG:5070.
Finished files are skipped on a rerun. Run 23a first, for the county
list.

WHY 2024
--------
USDA classified the Cropland Data Layer at 30 m through 2023 and at
10 m from 2024. The 30 m layer for 2024 that 17c exported is NASS's own
resampling of the 10 m one, so 2024 is the only season in this project
where the same map exists at both resolutions and the mask's sharpness
can be varied on its own.

THE CHECK
---------
A county's corn area should not depend on the resolution the map is
read at: coarsening the 10 m map to 30 m should give almost the same
total. The script compares them and prints the difference. A large one
would mean the two layers are not the same map, and the test would not
be measuring what it claims.
"""

import importlib
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401
import xarray as xr

from runlog import tee_to

warnings.filterwarnings("ignore", message="invalid value encountered in cast")
m14 = importlib.import_module("14_build_masks_recent")

ROOT = Path(__file__).resolve().parent.parent
COUNTIES = ROOT / "data" / "counties.gpkg"
S2_10M = ROOT / "data" / "s2_10m"
CORN30 = ROOT / "data" / "s2" / "corn30"
YEAR = 2024
MARGIN = 500


def open_group(group):
    import icechunk
    storage = icechunk.s3_storage(
        bucket="chill", prefix="usda-cropland-data-layer/v0.1.0.icechunk",
        endpoint_url="https://data.source.coop", region="us-east-1",
        anonymous=True, force_path_style=True)
    session = icechunk.Repository.open(storage).readonly_session("main")
    return xr.open_zarr(session.store, group=group, chunks=None)


def main() -> None:
    tee_to("corn10")
    pick = pd.read_csv(S2_10M / "counties.csv", dtype={"fips": str})
    counties = gpd.read_file(COUNTIES, layer="counties").set_index("fips")
    ds = open_group("10m")
    print(f"10 m group: years {ds.year.values.min()} to {ds.year.values.max()}, "
          f"grid {dict(ds.sizes)}")
    res = float(abs(ds.x[1] - ds.x[0]))
    print(f"  pixel size {res:.0f} m")

    out = S2_10M / "corn10" / str(YEAR)
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for n, r in enumerate(pick.itertuples(), 1):
        path = out / f"{r.fips}.tif"
        geom = counties.loc[r.fips, "geometry"]
        g = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs("EPSG:5070")
        minx, miny, maxx, maxy = g.total_bounds
        if not path.exists():
            def read():
                return ds.crop_type.sel(year=YEAR,
                                        x=slice(minx - MARGIN, maxx + MARGIN),
                                        y=slice(maxy + MARGIN, miny - MARGIN)).load()
            cdl = m14.with_retries(read, label=r.fips)
            (cdl == 1).astype("uint8").rio.write_crs("EPSG:5070").rio.to_raster(
                path, compress="deflate")
        a10 = rioxarray.open_rasterio(path).squeeze()
        a30 = rioxarray.open_rasterio(CORN30 / str(YEAR) / f"{r.fips}.tif").squeeze()
        # Corn area in hectares from each layer, over the same window.
        ha10 = float(a10.values.sum()) * 0.01
        ha30 = float(a30.values.sum()) * 0.09
        rows.append({"fips": r.fips, "county": r.county, "px10": a10.size,
                     "ha_10m": ha10, "ha_30m": ha30,
                     "diff_pct": 100 * (ha10 - ha30) / max(ha30, 1e-9)})
        el = time.time() - t0
        print(f"  {n:>2}/{len(pick)} {r.fips} {r.county[:16]:<16} "
              f"{a10.shape[0]}x{a10.shape[1]} px   {el/60:4.1f} min, "
              f"~{(len(pick) - n) * el / n / 60:4.1f} min left", flush=True)

    res = pd.DataFrame(rows)
    print("\n--- corn area from the 10 m map against the 30 m map ---")
    print(res[["fips", "county", "ha_10m", "ha_30m", "diff_pct"]].round(1).to_string(index=False))
    print(f"\n  largest difference {res.diff_pct.abs().max():.1f}%, "
          f"median {res.diff_pct.abs().median():.1f}%")
    print("  Small differences are the resampling; a large one would mean the two")
    print("  layers are not the same map.")
    res.to_csv(S2_10M / "corn10_check.csv", index=False)


if __name__ == "__main__":
    main()
