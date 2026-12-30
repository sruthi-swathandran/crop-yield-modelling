"""
Put back the August 2024 image the Planetary Computer does not have.

    python src/38_fill_2024.py

Runs in the cropyield environment, about 25 minutes, after
37_appeears_ndvi.py --check says the two sources agree.

Its catalogue has no Terra MOD13Q1 for the 16 days from 12 August 2024.
Every other year has that composite. So all 2024 counties were predicted
without composite 10, in the stretch of the season the model leans on
most, and their season totals were interpolated across the gap. NASA's
archive has the image, and the 2024 check request covers it.

Only 2024 changes, so only what uses 2024 is rerun: the out-of-time
tests, Sentinel-2 against MODIS, irrigation and weather on 2022 to 2024,
county history, the figures and the map. Training on 2008 to 2021 is not
touched.

Reads   data/appeears/corn-check-2024, data/masks_full/corn_2024.npz
Writes  data/ndvi_joined/ndvi_2024.parquet (the old one is kept in
        data/gap_2024, with the old tables and results)
        results/fill_2024_effect.csv, then whatever the scripts write
"""

import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

import tilegrid as tg
from runlog import tee_to

m37 = importlib.import_module("37_appeears_ndvi")

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, OLD = ROOT / "data", ROOT / "results", ROOT / "data" / "gap_2024"
STATE = OLD / "done.json"
NDVI = DATA / "ndvi_joined" / "ndvi_2024.parquet"
DATE = "2024-08-12"
STEPS = ["07_features.py --years 2022-2024 --yields data/nass_corn_yields_recent.csv "
         "--out data/model_table_recent.parquet",
         "15_out_of_time.py", "15_out_of_time.py --common-counties", "18_compare_s2.py",
         "30_irrigation_future.py", "31_county_history.py", "32_weather.py",
         "32_weather.py --swaps", "12_figures.py", "22_export_web.py"]


def set_aside():
    if STATE.exists():
        return
    if OLD.exists():
        shutil.rmtree(OLD)
    OLD.mkdir()
    for f in [NDVI, DATA / "model_table_recent.parquet", *DATA.glob("predictions_*.parquet")]:
        shutil.copy2(f, OLD / f.name)
    shutil.copytree(RESULTS, OLD / "results")
    STATE.write_text("[]")
    print("  old 2024 data and results are kept in data/gap_2024")


def fill():
    old = pd.read_parquet(OLD / "ndvi_2024.parquet")
    if DATE in set(old.date):
        raise SystemExit(f"{DATE} is already there; nothing to fill")
    counties = gpd.read_file(DATA / "counties.gpkg")
    found = {r.fips: tg.pieces(r.geometry) for r in counties.itertuples()}
    new = m37.county_ndvi("corn-check-2024", 2024, 2024, found, dates={DATE})
    if new.fips.nunique() != old.fips.nunique():
        raise SystemExit("the image does not cover every county")
    # a sound August value sits near its neighbours in time
    w = old.pivot(index="fips", columns="date", values="ndvi")
    mid = (w["2024-07-27"] + w["2024-08-28"]) / 2
    j = new.set_index("fips").ndvi
    print(f"  {DATE}: mean NDVI {j.mean():.3f}; late July {w['2024-07-27'].mean():.3f}, "
          f"late August {w['2024-08-28'].mean():.3f}; the interpolation it replaces "
          f"was off by {(j - mid).abs().mean():.3f} on average")
    pd.concat([old, new[old.columns]], ignore_index=True).to_parquet(NDVI, index=False)


def compare():
    rows = []
    for name, keys in (("future_by_year", ["scheme", "model", "year"]),
                       ("history_scores", ["test", "model"])):
        a = pd.read_csv(OLD / "results" / f"{name}.csv")
        b = pd.read_csv(RESULTS / f"{name}.csv")
        j = a.merge(b, on=keys, suffixes=("_before", "_after"))
        if name == "future_by_year":
            j = j[(j.year == 2024) & j.model.isin(["gbm_detrended", "gbm_raw", "ridge",
                                                   "lue_1"])]
            j["what"] = "2024, " + j.scheme + ", " + j.model
        else:
            j = j[j.test == "2022 to 2024"]
            j["what"] = "2022 to 2024, " + j.model
        rows.append(j[["what", "rmse_before", "rmse_after", "bias_before", "bias_after"]])
    r = pd.concat(rows, ignore_index=True)
    r.to_csv(RESULTS / "fill_2024_effect.csv", index=False)
    print("\n--- before and after the August image ---")
    print(r.round(2).to_string(index=False))
    s = [pd.read_parquet(p / "predictions_s2.parquet") for p in (OLD, DATA)]
    print("\n--- Iowa 2024 with the year held out, mean error of boosting ---")
    for when, p in zip(("before", "after"), s):
        q = p[(p.model == "gbm") & (p.scheme == "year") & (p.year == 2024)]
        print(f"  {when:<7}", (q.y_pred - q.y_true).groupby(q.sensor).mean().round(1)
              .to_dict())


def main() -> None:
    tee_to("fill_2024")
    chk = RESULTS / "appeears_check_2024.csv"
    if not chk.exists() or pd.read_csv(chk).gap.quantile(.99) >= 0.005:
        raise SystemExit("run 37_appeears_ndvi.py --check first; it has to agree")
    set_aside()
    done = json.loads(STATE.read_text())
    if "fill" not in done:
        fill()
        done.append("fill")
        STATE.write_text(json.dumps(done))
    for i, cmd in enumerate(STEPS, 1):
        if cmd in done:
            continue
        print(f"\n===== {i}/{len(STEPS)}  {cmd.split(' --y')[0]} =====", flush=True)
        t = time.time()
        script, *extra = cmd.split()
        if subprocess.run([sys.executable, str(ROOT / "src" / script), *extra],
                          cwd=ROOT).returncode:
            raise SystemExit(f"\n{script} stopped with an error. Run this again to retry.")
        done.append(cmd)
        STATE.write_text(json.dumps(done))
        print(f"===== done in {(time.time() - t) / 60:.1f} min =====", flush=True)
    compare()
    print(f"\nall {len(STEPS)} steps done")


if __name__ == "__main__":
    main()
