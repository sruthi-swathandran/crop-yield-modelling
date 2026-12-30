"""
How low was the sun in the 2025 and 2026 images?

    python src/43_sun_angle.py

Runs in the cropyield environment, under a minute. PREDICTION_2026.md
promises this beside the predictions: Terra was drifting to an earlier
overpass, and a lower sun can change NDVI by itself.

Reads   data/appeears/corn-sun-angle (GeoTIFFs), data/masks_full
Writes  results/sun_angle.csv, results/sun_angle_by_state.csv

The angle is from overhead, averaged over corn in every county, for the
midsummer composites all three seasons have. The forest check in 16 is a
different set of places, so 2024 is measured here again to compare with.
"""

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

import tilegrid as tg
from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
SRC, RESULTS = ROOT / "data" / "appeears" / "corn-sun-angle", ROOT / "results"
NAME = re.compile(r"sun_zenith_angle_(?:doy(\d{7})|(\d{8})T)")


def main() -> None:
    tee_to("sun_angle")
    files = {}
    for f in sorted(SRC.rglob("*.tif")):
        m = NAME.search(f.name)
        if m:
            d = pd.to_datetime(m[1] or m[2], format="%Y%j" if m[1] else "%Y%m%d")
            files[(d.year, (d.dayofyear - 81) // 16 + 1)] = f
    if not files:
        raise SystemExit(f"no sun angle GeoTIFFs in {SRC}")
    both = sorted(set.intersection(*({c for y, c in files if y == s}
                                     for s in (2024, 2025, 2026))))
    if not both:
        raise SystemExit(f"no composite is present in all three seasons: {sorted(files)}")
    print(f"composites compared: {both} (9 starts on 27 or 28 July)")
    counties = gpd.read_file(ROOT / "data" / "counties.gpkg")
    found = {r.fips: (r.state_alpha, tg.pieces(r.geometry)) for r in counties.itertuples()}
    with np.load(ROOT / "data" / "masks_full" / "corn_2025.npz") as z:
        masks = {k: z[k] for k in z.files}
    rows = []
    for (year, comp), f in sorted(files.items()):
        if comp not in both:
            continue
        with rasterio.open(f) as s:
            t = s.transform
            c, r = round((t.c - tg.LEFT) / tg.RES), round((tg.TOP - t.f) / tg.RES)
            a = s.read(1).astype("float64")
            bad = a == (s.nodata if s.nodata is not None else -10000)
        if np.abs(a[~bad]).max() > 200:            # stored as hundredths of a degree
            a *= 0.01
        for fips, (st, pieces) in found.items():
            num = den = 0.0
            for h, v, r0, c0, inside in pieces:
                rr, cc = v * tg.N + r0 - r, h * tg.N + c0 - c
                w = np.s_[rr:rr + inside.shape[0], cc:cc + inside.shape[1]]
                m = np.where(inside & ~bad[w], masks[f"{fips}_h{h:02d}v{v:02d}"], 0.0)
                num, den = num + float((m * np.where(bad[w], 0, a[w])).sum()), den + m.sum()
            if den > 0:
                rows.append((year, comp, st, fips, num / den))
    d = pd.DataFrame(rows, columns=["year", "composite", "state", "fips", "sun_zenith"])
    d["sun_zenith"] = d.sun_zenith.astype("float64")
    y = d.groupby("year").sun_zenith.agg(["mean", "min", "max"]).round(1)
    print("\n--- degrees from overhead, midsummer, mean over counties ---")
    print(y.to_string())
    s = d.groupby(["state", "year"]).sun_zenith.mean().unstack().round(1)
    print("\n" + s.to_string())
    y.to_csv(RESULTS / "sun_angle.csv")
    s.to_csv(RESULTS / "sun_angle_by_state.csv")
    more = [int(v) for v in (2025, 2026) if y.loc[v, "mean"] > y.loc[2024, "mean"]]
    print(f"\nseasons with a lower sun than 2024: {more or 'none'}")
    print("written: results/sun_angle.csv, results/sun_angle_by_state.csv")


if __name__ == "__main__":
    main()
