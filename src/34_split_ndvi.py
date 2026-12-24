"""
NDVI for the whole of every county that crosses a MODIS tile edge.

    python src/34_split_ndvi.py --probe     geometry check and timing
    python src/34_split_ndvi.py             all years, resumes where it stopped
    python src/34_split_ndvi.py --join      write data/ndvi_joined, seconds

Runs in the cropyield environment, after 33 (the probe does not need 33).

Reads   data/counties.gpkg, data/masks_split, data/ndvi, MOD13Q1 from the
        Planetary Computer
Writes  data/ndvi_split/pieces_YEAR.parquet, data/ndvi_joined/ndvi_YEAR.parquet
        results/split_check.csv, logs/split_ndvi.log

Each piece of a county gives a corn-weighted sum of NDVI and a sum of
weights. Pieces share no pixels, so adding both across tiles and dividing
gives what a joined image would. Only the window around each piece is
read, not the whole tile.

--join also compares the piece 06 used with 06's own number, which should
agree closely. If it does not, the new extraction is wrong and stops.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import tilegrid as tg
from runlog import tee_to

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")

ROOT = Path(__file__).resolve().parent.parent
MASKS, OLD = ROOT / "data" / "masks_split", ROOT / "data" / "ndvi"
OUT, JOINED = ROOT / "data" / "ndvi_split", ROOT / "data" / "ndvi_joined"
YEARS = range(2008, 2025)
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
NDVI, REL = "250m_16_days_NDVI", "250m_16_days_pixel_reliability"
WORKERS, TRIES = 6, 8


def split_counties():
    c = gpd.read_file(ROOT / "data" / "counties.gpkg")
    found = {r.fips: tg.pieces(r.geometry) for r in c.itertuples()}
    return {f: p for f, p in found.items() if len(p) > 1}


def read_windows(href, h, v, windows):
    """All windows of one file, retried as a whole with a fresh token."""
    import planetary_computer as pc
    for attempt in range(1, TRIES + 1):
        try:
            with rasterio.open(pc.sign(href)) as src:
                want = tg.tile_transform(h, v)
                if (src.width, src.height) != (tg.N, tg.N) or \
                        max(abs(a - b) for a, b in zip(src.transform[:6], want[:6])) > 1:
                    raise SystemExit(f"h{h:02d}v{v:02d}: file grid is not the expected one")
                return [src.read(1, window=w, masked=True) for w in windows]
        except Exception as e:                       # noqa: BLE001
            if attempt == TRIES:
                raise
            wait = min(15 * attempt, 120)
            print(f"      read failed ({type(e).__name__}), retry {attempt}/{TRIES - 1} "
                  f"in {wait} s", flush=True)
            time.sleep(wait)


def one_file(item, h, v, here, masks):
    windows = [Window(c0, r0, a.shape[1], a.shape[0]) for _, r0, c0, a in here]
    ndvi = read_windows(item.assets[NDVI].href, h, v, windows)
    rel = read_windows(item.assets[REL].href, h, v, windows)
    rows = []
    for (fips, _, _, inside), n, q in zip(here, ndvi, rel):
        good = (inside & ~np.ma.getmaskarray(n) & ~np.ma.getmaskarray(q)
                & np.isin(np.ma.getdata(q), (0, 1)))
        w = np.where(good, masks[f"{fips}_h{h:02d}v{v:02d}"] if masks else 1.0, 0.0)
        rows.append({"fips": fips, "tile": f"h{h:02d}v{v:02d}",
                     "date": item.properties["start_datetime"][:10],
                     "num": float((n.filled(0) * 1e-4 * w).sum()), "den": float(w.sum()),
                     "usable_px": int(good.sum()), "county_px": int(inside.sum())})
    return rows


def items_for(cat, h, v, year):
    found = [i for i in cat.search(
        collections=["modis-13Q1-061"],
        query={"modis:horizontal-tile": {"eq": h}, "modis:vertical-tile": {"eq": v}},
        datetime=f"{year}-04-01/{year}-10-31").items() if i.id.startswith("MOD")]
    by_date = {i.properties["start_datetime"]: i for i in sorted(found, key=lambda i: i.id)}
    return [by_date[k] for k in sorted(by_date)]


def extract(probe):
    import pystac_client
    cat = pystac_client.Client.open(STAC)
    split = split_counties()
    by_tile = {}
    for f, ps in split.items():
        for h, v, r0, c0, inside in ps:
            by_tile.setdefault((h, v), []).append((f, r0, c0, inside))
    print(f"split counties {len(split)}, pieces {sum(map(len, by_tile.values()))}, "
          f"tiles {len(by_tile)}")
    if probe:
        (h, v), here = max(by_tile.items(), key=lambda kv: len(kv[1]))
        its = items_for(cat, h, v, 2020)
        print(f"probe: h{h:02d}v{v:02d}, {len(here)} pieces, {WORKERS} dates in 2020")
        t0 = time.time()
        with ThreadPoolExecutor(WORKERS) as ex:
            rows = sum(ex.map(lambda i: one_file(i, h, v, here, None), its[:WORKERS]), [])
        el = time.time() - t0
        old = pd.read_parquet(OLD / "ndvi_2020.parquet")
        j = pd.DataFrame(rows).merge(old, on=["fips", "date"], suffixes=("", "_06"))
        same = j[j.county_px == j.county_px_06]
        print(f"  pieces 06 also used: {len(same)} county-dates; usable pixels equal in "
              f"{(same.usable_px == same.usable_px_06).sum()}")
        files = sum(len(items_for(cat, *k, 2020)) for k in by_tile) * len(YEARS)
        print(f"  {el:.0f} s for {WORKERS} dates; about {files} tile-dates in all, so "
              f"roughly {el / WORKERS * files / 3600:.1f} hours")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [y for y in YEARS if not (OUT / f"pieces_{y}.parquet").exists()]
    print(f"years to do: {todo}")
    lacking = [y for y in todo if not (MASKS / f"corn_{y}.npz").exists()]
    if lacking:
        raise SystemExit(f"no split masks for {lacking}; run 33 first")
    t0, done, total = time.time(), 0, len(todo) * len(by_tile)
    for y in todo:
        with np.load(MASKS / f"corn_{y}.npz") as z:
            masks = {k: z[k] for k in z.files}
        rows = []
        for (h, v), here in sorted(by_tile.items()):
            its = items_for(cat, h, v, y)
            with ThreadPoolExecutor(WORKERS) as ex:
                for r in ex.map(lambda i: one_file(i, h, v, here, masks), its):
                    rows += r
            done += 1
            el = (time.time() - t0) / 60
            print(f"    {y} h{h:02d}v{v:02d} {len(its)} dates   {el:6.1f} min, "
                  f"~{el / done * (total - done):6.1f} min left", flush=True)
        d = pd.DataFrame(rows).assign(year=y)
        d.to_parquet(OUT / f"pieces_{y}.parquet", index=False)
        print(f"  {y} written: {len(d):,} rows", flush=True)


def join():
    JOINED.mkdir(parents=True, exist_ok=True)
    checks = []
    for y in YEARS:
        old = pd.read_parquet(OLD / f"ndvi_{y}.parquet")
        p = pd.read_parquet(OUT / f"pieces_{y}.parquet")
        s = p.groupby(["fips", "date"], as_index=False)[
            ["num", "den", "usable_px", "county_px"]].sum()
        s["ndvi"] = s.num / s.den.where(s.den > 0)
        # only counties the original extraction covered
        s = s[s.fips.isin(old.fips)]
        a = set(map(tuple, old[old.fips.isin(s.fips)][["fips", "date"]].to_numpy()))
        b = set(map(tuple, s[["fips", "date"]].to_numpy()))
        if a - b:
            raise SystemExit(f"{y}: {len(a - b)} county-dates missing from the pieces")
        new = pd.concat([old[~old.fips.isin(s.fips)],
                         s.assign(year=y)[["fips", "year", "date", "ndvi", "usable_px",
                                           "county_px"]]], ignore_index=True)
        new.to_parquet(JOINED / f"ndvi_{y}.parquet", index=False)
        p["piece"] = p.num / p.den.where(p.den > 0)
        c = p.merge(old, on=["fips", "date"], suffixes=("", "_06"))
        c = c[c.county_px == c.county_px_06].merge(
            s[["fips", "date", "ndvi", "county_px"]].rename(
                columns={"ndvi": "joined", "county_px": "all_px"}), on=["fips", "date"])
        checks.append(c.assign(year=y)[["fips", "year", "date", "tile", "county_px",
                                        "all_px", "ndvi", "piece", "joined"]])
    c = pd.concat(checks, ignore_index=True)
    c["seen"] = c.county_px / c.all_px
    c.round(5).to_csv(ROOT / "results" / "split_check.csv", index=False)
    gap = (c.piece - c.ndvi).abs()
    print(f"same piece, new against 06: {len(c):,} county-dates, median difference "
          f"{gap.median():.5f}, 99th percentile {gap.quantile(.99):.5f}, "
          f"largest {gap.max():.4f}")
    if gap.quantile(.99) > 0.01:
        raise SystemExit("the new extraction does not reproduce 06; do not use it")
    k = c.drop_duplicates(["fips", "year"])
    print(f"share of the county 06 measured: under half in {(k.seen < .5).sum()} of "
          f"{len(k)} county-years, under a quarter in {(k.seen < .25).sum()}")
    move = (c.joined - c.ndvi).abs()
    print(f"whole county against 06's piece: mean change {move.mean():.4f}, "
          f"95th percentile {move.quantile(.95):.4f}, largest {move.max():.4f}")
    print(f"written: {JOINED}, results/split_check.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--join", action="store_true")
    args = ap.parse_args()
    tee_to("split_ndvi")
    join() if args.join else extract(args.probe)


if __name__ == "__main__":
    main()
