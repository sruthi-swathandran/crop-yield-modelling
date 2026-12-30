"""
County NDVI from the MOD13Q1 images AppEEARS cut out for the study area.

    python src/37_appeears_ndvi.py --check    2024 against the existing numbers
    python src/37_appeears_ndvi.py            2025 and 2026

Runs in the cropyield environment, minutes, after
33_split_masks.py --every-county 2024-2025.

Reads   data/appeears/corn-check-2024, corn-2025, corn-2026 (GeoTIFFs)
        data/masks_full/corn_YEAR.npz, data/ndvi_joined/ndvi_2024.parquet
Writes  data/ndvi_new/ndvi_YEAR_mapMAPYEAR.parquet
        results/appeears_check_2024.csv, logs/appeears.log

WHY A SECOND SOURCE
-------------------
The Planetary Computer's copy of MOD13Q1 ends in June 2025. NASA's own
archive has the rest, and AppEEARS cuts it to an area without downloading
whole tiles. Requested in the native projection, so the pixels are the
same ones, and --check proves it before anything new is used.

WHICH CORN MAP
--------------
    2025 with the 2025 map    a season scored the way 2022 to 2024 were
    2025 with the 2024 map    what could have been done before the 2025 map
    2026 with the 2025 map    the prediction; the 2026 map is not out yet
"""

import argparse
import re
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import tilegrid as tg
from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
SRC, MASKS = ROOT / "data" / "appeears", ROOT / "data" / "masks_full"
OUT = ROOT / "data" / "ndvi_new"
RUNS = [("corn-2025", 2025, 2025), ("corn-2025", 2025, 2024), ("corn-2026", 2026, 2025)]
# AppEEARS names files by calendar date (20250322T000000) or by day of
# year (doy2025081000000), depending on how the request was made.
NAME = re.compile(r"_(NDVI|pixel_reliability)_(?:doy(\d{7})|(\d{8})T)")


def images(folder):
    """{date: (NDVI file, reliability file)} for one request."""
    found = {}
    for f in sorted((SRC / folder).rglob("*.tif")):
        m = NAME.search(f.name)
        if m:
            day = (pd.to_datetime(m[2], format="%Y%j") if m[2]
                   else pd.to_datetime(m[3], format="%Y%m%d"))
            found.setdefault(day.strftime("%Y-%m-%d"), {})[m[1]] = f
    if not found:
        raise SystemExit(f"no MOD13Q1 GeoTIFFs in {SRC / folder}")
    half = [d for d, v in found.items() if len(v) != 2]
    if half:
        raise SystemExit(f"{folder}: NDVI or reliability missing for {half}")
    return {d: (v["NDVI"], v["pixel_reliability"]) for d, v in sorted(found.items())}


def corner(src):
    """Column and row of the image's corner on the global 250 m grid."""
    t = src.transform
    if abs(t.a - tg.RES) > 0.01 or abs(t.e + tg.RES) > 0.01:
        raise SystemExit(f"{src.name}: pixels are {t.a:.2f} m, not {tg.RES:.2f}; "
                         f"was the request made in the native projection?")
    c, r = (t.c - tg.LEFT) / tg.RES, (tg.TOP - t.f) / tg.RES
    if max(abs(c - round(c)), abs(r - round(r))) > 0.05:
        raise SystemExit(f"{src.name}: image is not aligned with the MODIS grid")
    return round(c), round(r)


def county_ndvi(folder, year, map_year, found, dates=None):
    path = MASKS / f"corn_{map_year}.npz"
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; run 33 with --every-county first")
    with np.load(path) as z:
        masks = {k: z[k] for k in z.files}
    rows, t0 = [], time.time()
    use = {d: f for d, f in images(folder).items() if dates is None or d in dates}
    for i, (date, (fn, fr)) in enumerate(use.items(), 1):
        if int(date[:4]) != year:
            raise SystemExit(f"{folder}: found an image for {date}")
        with rasterio.open(fn) as a, rasterio.open(fr) as b:
            c, r = corner(a)
            if (c, r) != corner(b) or a.shape != b.shape:
                raise SystemExit(f"{date}: the two layers do not line up")
            ndvi, rel = a.read(1).astype("float64"), b.read(1)
            bad = ndvi == (a.nodata if a.nodata is not None else -3000)
            # AppEEARS may store the raw integers or the scaled values
            if np.abs(ndvi[~bad]).max(initial=0) > 2:
                ndvi *= 1e-4
        for fips, pieces in found.items():
            num = den = 0.0
            usable = total = 0
            for h, v, r0, c0, inside in pieces:
                rr, cc = v * tg.N + r0 - r, h * tg.N + c0 - c
                if rr < 0 or cc < 0 or rr + inside.shape[0] > ndvi.shape[0] \
                        or cc + inside.shape[1] > ndvi.shape[1]:
                    raise SystemExit(f"{fips} falls outside the {date} image")
                s = np.s_[rr:rr + inside.shape[0], cc:cc + inside.shape[1]]
                good = inside & ~bad[s] & np.isin(rel[s], (0, 1))
                w = np.where(good, masks[f"{fips}_h{h:02d}v{v:02d}"], 0.0)
                num += float((np.where(good, ndvi[s], 0) * w).sum())
                den += float(w.sum())
                usable += int(good.sum())
                total += int(inside.sum())
            rows.append((fips, year, date, num / den if den > 0 else np.nan, usable, total))
        print(f"    {date}  {i}/{len(use)}   {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame(rows, columns=["fips", "year", "date", "ndvi", "usable_px",
                                       "county_px"])


def check(found):
    old = pd.read_parquet(ROOT / "data" / "ndvi_joined" / "ndvi_2024.parquet")
    print("--- 2024 from AppEEARS against the extraction already in use ---")
    new = county_ndvi("corn-check-2024", 2024, 2024, found, dates=set(old.date))
    j = new.merge(old, on=["fips", "date"], suffixes=("", "_old"), validate="one_to_one")
    gap = (j.ndvi - j.ndvi_old).abs()
    same = (j.usable_px == j.usable_px_old).mean()
    print(f"  {len(j):,} county-dates, {j.fips.nunique()} counties, "
          f"{j.date.nunique()} dates")
    print(f"  same number of usable pixels in {same:.1%}")
    print(f"  NDVI difference: median {gap.median():.5f}, 99th percentile "
          f"{gap.quantile(.99):.5f}, largest {gap.max():.4f}")
    j.assign(gap=gap).round(5).to_csv(ROOT / "results" / "appeears_check_2024.csv",
                                      index=False)
    ok = len(j) > 0 and gap.quantile(.99) < 0.005
    print(f"  verdict: {'the two sources agree' if ok else 'THEY DIFFER, do not go on'}")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    tee_to("appeears")
    counties = gpd.read_file(ROOT / "data" / "counties.gpkg")
    found = {r.fips: tg.pieces(r.geometry) for r in counties.itertuples()}
    if args.check:
        check(found)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for folder, year, map_year in RUNS:
        print(f"--- {year} with the {map_year} corn map ---")
        d = county_ndvi(folder, year, map_year, found)
        d.to_parquet(OUT / f"ndvi_{year}_map{map_year}.parquet", index=False)
        peak = d.groupby("date").ndvi.mean()
        print(f"  {len(d):,} rows, {d.fips.nunique()} counties, {d.date.nunique()} dates; "
              f"mean NDVI peaks {peak.idxmax()} at {peak.max():.3f}")
    print(f"written: three files in {OUT}")


if __name__ == "__main__":
    main()
