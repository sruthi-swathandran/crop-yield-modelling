"""
The MODIS 250 m tile grid, worked out from its definition.

Tiles share one grid, so a county crossing a tile edge splits into pieces
with no pixel counted twice. Each piece is a window of one tile plus the
pixels whose centre falls inside the county, the same rule 06 used.
"""

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import geometry_mask

CRS = ("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
SIZE, LEFT, TOP, N = 1111950.519667, -20015109.354, 10007554.677, 4800
RES = SIZE / N


def tile_transform(h, v):
    return Affine(RES, 0, LEFT + h * SIZE, 0, -RES, TOP - v * SIZE)


def pieces(geom):
    """Every (h, v, row, col, inside) for a county given in EPSG:4326."""
    g = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(CRS)
    minx, miny, maxx, maxy = g.total_bounds
    out = []
    for h in range(int((minx - LEFT) // SIZE), int((maxx - LEFT) // SIZE) + 1):
        for v in range(int((TOP - maxy) // SIZE), int((TOP - miny) // SIZE) + 1):
            t = tile_transform(h, v)
            c0, r0 = ~t * (minx, maxy)
            c1, r1 = ~t * (maxx, miny)
            c0, r0 = max(int(np.floor(c0)), 0), max(int(np.floor(r0)), 0)
            c1, r1 = min(int(np.ceil(c1)), N), min(int(np.ceil(r1)), N)
            if c1 <= c0 or r1 <= r0:
                continue
            inside = geometry_mask(g, (r1 - r0, c1 - c0),
                                   t * Affine.translation(c0, r0), invert=True)
            if inside.any():
                out.append((h, v, r0, c0, inside))
    return out
