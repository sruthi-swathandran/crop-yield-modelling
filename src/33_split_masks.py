"""
Corn masks for every piece of the counties that cross a MODIS tile edge.

    python src/33_split_masks.py --probe     three counties, one year, timed
    python src/33_split_masks.py             all 80 counties, 2008 to 2024
    python src/33_split_masks.py --every-county 2024-2025
                                             all 742, to data/masks_full, for 37

Runs in the cropyield-cdl environment. Finished years are skipped, so a
run that stops can be started again.

Reads   data/counties.gpkg, the Cropland Data Layer on Source Cooperative
Writes  data/masks_split/corn_YEAR.npz, one array per county and tile

WHY
---
06 read each county from one tile. For the 80 counties crossing an edge
that was one side of the county, and often the smaller side: pixel
counts saved by 06 show 46 of them measured from under half their pixels.
34 measures every piece and adds them up. It needs corn fractions for the
pieces that never had them, and these are made here for all pieces from
one source, 14's, which was checked against the original masks.
"""

import argparse
import importlib
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rioxarray  # noqa: F401
from rasterio.warp import Resampling, reproject

import tilegrid as tg
from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "data" / "masks_split"
YEARS = range(2008, 2025)
CORN, PAD = 1, 500        # metres; covers every MODIS pixel on the outline


def corn_window(ds, g, year):
    """30 m corn, 1 or 0, NaN outside the county, with its transform."""
    minx, miny, maxx, maxy = g.total_bounds
    cdl = (ds.crop_type.sel(year=year, x=slice(minx - PAD, maxx + PAD),
                            y=slice(maxy + PAD, miny - PAD))
           .load().rio.write_crs("EPSG:5070"))
    clipped = cdl.rio.clip(g.geometry, g.crs, drop=False)
    corn = (clipped == CORN).astype("float32").where(
        clipped.notnull() if clipped.dtype.kind == "f" else
        clipped != (clipped.rio.nodata if clipped.rio.nodata is not None else 0))
    return corn.values, cdl.rio.transform()


def piece_masks(corn, transform, found):
    out = {}
    for h, v, r0, c0, inside in found:
        frac = np.full(inside.shape, np.nan, "float32")
        reproject(corn, frac, src_transform=transform, src_crs="EPSG:5070",
                  src_nodata=np.nan, dst_nodata=np.nan,
                  dst_transform=tg.tile_transform(h, v) * tg.Affine.translation(c0, r0),
                  dst_crs=tg.CRS, resampling=Resampling.average)
        out[f"h{h:02d}v{v:02d}"] = np.where(inside, np.nan_to_num(frac), 0).astype("float32")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--every-county", metavar="YEARS",
                    help="every county for these years, such as 2024-2025")
    args = ap.parse_args()
    tee_to("split_masks")
    m14 = importlib.import_module("14_build_masks_recent")
    counties = gpd.read_file(ROOT / "data" / "counties.gpkg")
    found = {r.fips: tg.pieces(r.geometry) for r in counties.itertuples()}
    split = counties[counties.fips.map(lambda f: len(found[f]) > 1)]
    print(f"counties crossing a tile edge: {len(split)} of {len(counties)}")
    outdir, years = OUTDIR, [2021] if args.probe else list(YEARS)
    if args.every_county:
        a, b = (int(x) for x in args.every_county.split("-"))
        split, outdir, years = counties, ROOT / "data" / "masks_full", list(range(a, b + 1))
        print(f"every county: {len(split)}, years {years}")
    ds = m14.open_cdl()
    have = set(int(y) for y in ds.year.values)
    if not set(years) <= have:
        raise SystemExit(f"no crop map for {sorted(set(years) - have)}; the source "
                         f"holds {min(have)} to {max(have)}")
    outdir.mkdir(parents=True, exist_ok=True)
    if args.probe:
        split = split.head(3)
    todo = [y for y in years if args.probe or not (outdir / f"corn_{y}.npz").exists()]
    print(f"years to build: {todo}")
    t0, done = time.time(), 0
    for y in todo:
        masks = {}
        for r in split.itertuples():
            g = gpd.GeoSeries([r.geometry], crs="EPSG:4326").to_crs("EPSG:5070")
            corn, tr = m14.with_retries(corn_window, ds, g, y, label=f"{r.fips} {y}")
            for tile, a in piece_masks(corn, tr, found[r.fips]).items():
                masks[f"{r.fips}_{tile}"] = a
            # a county's corn must survive the split: compare areas
            area30 = np.nansum(corn) * abs(tr.a * tr.e)
            area250 = sum(a.sum() for k, a in masks.items()
                          if k.startswith(r.fips)) * tg.RES ** 2
            if area30 > 1e7 and abs(area250 / area30 - 1) > 0.05:
                raise SystemExit(f"{r.fips} {y}: corn area {area250 / area30:.2f} of the "
                                 f"30 m figure after gridding")
            done += 1
            if args.probe or done % 20 == 0:
                el = (time.time() - t0) / 60
                left = el / done * (len(todo) * len(split) - done)
                print(f"    {y} {r.county_name:<14} {el:5.1f} min, ~{left:5.1f} min left"
                      f"   corn {area30 / 1e6:.0f} km2, {area250 / 1e6:.0f} after gridding",
                      flush=True)
        if not args.probe:
            np.savez_compressed(outdir / f"corn_{y}.npz", **masks)
            print(f"  {y} written: {len(masks)} pieces", flush=True)
    if args.probe:
        per = (time.time() - t0) / done
        print(f"\nprobe only, nothing written. {per:.1f} s per county-year, so the full "
              f"run of 1,360 is about {per * 1360 / 3600:.1f} hours")


if __name__ == "__main__":
    main()
