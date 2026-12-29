"""
Rebuild every result on the NDVI that measures split counties in full.

    python src/36_rebuild.py --check    list the steps, change nothing
    python src/36_rebuild.py            run, or carry on where it stopped

Runs in the cropyield environment, about two hours, no downloads. Needs
34_split_ndvi.py --join and 35_split_effect.py.

First it copies the current tables, predictions and results to
data/one_tile, then puts the corrected model tables in their place, then
runs the scripts in order. A step that fails stops the run; running this
again starts from that step.

Not rerun: 21, whose previous-year corn masks exist for one tile per
county only, and 23 and 24, which use no MODIS data.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, OLD = ROOT / "data", ROOT / "results", ROOT / "data" / "one_tile"
STATE = OLD / "rebuild_done.json"
# (command, rough minutes, a file it must write)
STEPS = [
    ("09_baseline_gbm.py", 22, "results/gbm_scores.csv"),
    ("10_lue_model.py", 1, "results/comparison.csv"),
    ("11_robustness.py", 8, "results/robust_rmse.csv"),
    ("13_tuning.py", 42, "results/tuning_scores.csv"),
    ("15_out_of_time.py", 1, "results/future_scores.csv"),
    ("15_out_of_time.py --common-counties", 1, "results/future_scores_common.csv"),
    ("16_drift_check.py", 2, "results/drift_trend_comparison.csv"),
    ("18_compare_s2.py", 2, "results/s2_scores.csv"),
    ("19_lue_ladder.py", 3, "results/ladder_scores.csv"),
    ("20_inseason_lue.py", 3, "results/inseason_lue.csv"),
    ("25_spatial_uncertainty.py", 1, "results/spatial_uncertainty.csv"),
    ("26_prediction_intervals.py", 5, "results/interval_coverage.csv"),
    ("27_conformal_intervals.py", 6, "results/conformal_coverage.csv"),
    ("28_irrigation.py --analyse", 1, "results/irrigation_tests.csv"),
    ("29_irrigation_feature.py", 9, "results/irrigation_feature_scores.csv"),
    ("30_irrigation_future.py", 1, "results/irrigation_future_scores.csv"),
    ("31_county_history.py", 1, "results/history_scores.csv"),
    ("32_weather.py", 7, "results/weather_scores.csv"),
    ("32_weather.py --swaps", 5, "results/weather_swaps.csv"),
    ("12_figures.py", 1, "figures/schemes.png"),
    ("22_export_web.py", 1, "docs/data.json"),
]


def set_aside():
    """Copy what exists now, once. Never overwrites an earlier copy."""
    for f in ("model_table_joined.parquet", "model_table_recent_joined.parquet"):
        if not (DATA / f).exists():
            raise SystemExit(f"data/{f} is missing; run 35 first")
    if STATE.exists():
        return
    if OLD.exists():
        shutil.rmtree(OLD)                 # a copy that never finished
    OLD.mkdir()
    files = [DATA / "model_table.parquet", DATA / "model_table_recent.parquet",
             DATA / "lue_inputs.parquet", *DATA.glob("predictions_*.parquet")]
    for f in files:
        shutil.copy2(f, OLD / f.name)
    shutil.copytree(RESULTS, OLD / "results")
    for name in ("model_table", "model_table_recent"):
        a = pd.read_parquet(OLD / f"{name}.parquet")
        b = pd.read_parquet(DATA / f"{name}_joined.parquet")
        if len(a) != len(b) or list(a.columns) != list(b.columns):
            raise SystemExit(f"{name}: corrected table has a different shape")
    STATE.write_text("[]")                 # only now is the copy complete
    print(f"  set aside {len(files)} data files and results/ in data/one_tile")


def swap_in():
    for name in ("model_table", "model_table_recent"):
        shutil.copy2(DATA / f"{name}_joined.parquet", DATA / f"{name}.parquet")
    print("  corrected model tables are in place")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        done = json.loads(STATE.read_text()) if STATE.exists() else []
        for cmd, mins, _ in STEPS:
            print(f"  {'done' if cmd in done else 'to do':<6} {cmd:<40} ~{mins} min")
        return
    tee_to("rebuild")
    set_aside()
    done = json.loads(STATE.read_text())
    if not done:
        swap_in()
    t0 = time.time()
    for i, (cmd, mins, out) in enumerate(STEPS, 1):
        if cmd in done:
            continue
        left = sum(m for c, m, _ in STEPS if c not in done)
        print(f"\n===== {i}/{len(STEPS)}  {cmd}   about {left} min left in all =====",
              flush=True)
        t = time.time()
        script, *extra = cmd.split()
        # each script prints straight to this window and to its own log
        r = subprocess.run([sys.executable, str(ROOT / "src" / script), *extra], cwd=ROOT)
        if r.returncode:
            raise SystemExit(f"\n{cmd} stopped with an error. Everything before it is "
                             f"saved; run this script again to retry from here.")
        f = ROOT / out
        if not f.exists() or f.stat().st_mtime < t - 2:
            raise SystemExit(f"\n{cmd} finished without writing {out}; stopped.")
        done.append(cmd)
        STATE.write_text(json.dumps(done, indent=1))
        print(f"===== {cmd} done in {(time.time() - t) / 60:.1f} min =====", flush=True)

    # the corrected runs must agree with 35, which made the same change
    a = pd.read_csv(RESULTS / "split_effect.csv")
    a = a[(a.place == "every county") & (a.model == "boosting")].set_index("scheme").after
    b = pd.read_csv(RESULTS / "robust_rmse.csv")
    b = b[b.model == "gbm_detrended"].set_index("scheme").rmse
    gap = (a.reindex(["random", "year", "state", "both_state"]) - b).abs().max()
    print(f"\nagainst 35's corrected scores: largest difference {gap:.6f} bushels "
          f"{'(agrees)' if gap < 1e-3 else '(DOES NOT AGREE: check)'}")
    print(f"all {len(STEPS)} steps done, {(time.time() - t0) / 60:.0f} min this run")


if __name__ == "__main__":
    main()
