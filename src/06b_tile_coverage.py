"""
How much of each county can a single MODIS tile see?

    python src/06b_tile_coverage.py

Seconds, no downloads. Geometry only.

06 reads each county from one MODIS tile, so a county crossing a tile
edge is measured from the part inside that tile. This reports, for each
county, the share of its area inside the tile that covers it best. It is
the best case: 06 takes the first tile that matches, which may not be
that one, and does not record which it used.

Reads   data/counties.gpkg and both model tables
Writes  results/tile_coverage.csv
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
SINUSOIDAL = "+proj=sinu +R=6371007.181 +units=m +no_defs"   # the MODIS grid
SIZE, LEFT, TOP = 1111950.519667, -20015109.354, 10007554.677


def main() -> None:
    use = set()
    for name in ("model_table", "model_table_recent"):
        use |= set(pd.read_parquet(ROOT / "data" / f"{name}.parquet").fips)
    g = gpd.read_file(ROOT / "data" / "counties.gpkg").to_crs(SINUSOIDAL)
    g = g[g.fips.isin(use)]
    rows = []
    for c in g.itertuples():
        inside = {}
        for h in range(8, 14):
            for v in range(3, 7):
                tile = box(LEFT + h * SIZE, TOP - (v + 1) * SIZE,
                           LEFT + (h + 1) * SIZE, TOP - v * SIZE)
                share = c.geometry.intersection(tile).area / c.geometry.area
                if share > 0:
                    inside[f"h{h:02d}v{v:02d}"] = share
        if abs(sum(inside.values()) - 1) > 1e-6:
            raise SystemExit(f"{c.fips}: tile shares do not add to 1")
        best = max(inside, key=inside.get)
        rows.append({"fips": c.fips, "county": c.county_name, "state": c.state_alpha,
                     "tiles": len(inside), "best_tile": best,
                     "best_share": round(inside[best], 4)})
    r = pd.DataFrame(rows).sort_values("best_share")
    r.to_csv(ROOT / "results" / "tile_coverage.csv", index=False)
    print(f"counties {len(r)}")
    for cut in (0.99, 0.75, 0.60):
        print(f"  more than {1 - cut:.0%} outside the best tile: "
              f"{(r.best_share < cut).sum()}")
    print(r.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
