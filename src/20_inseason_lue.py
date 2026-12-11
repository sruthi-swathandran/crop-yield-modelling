"""
An in-season light use efficiency model: light absorbed so far, plus an
estimate of the light still to come.

    python src/20_inseason_lue.py

Runs in the cropyield environment, a few minutes.

Reads   data/model_table.parquet, data/weather_composites.parquet,
        results/in_season.csv
Writes  results/inseason_lue.csv, logs/inseason_lue.log

WHY
---
11 cut the season short and refitted every model on what was known by
each cutoff. The light use efficiency model scored 95 bushels at the end
of June, against 33 for gradient boosting, because it summed only the
light absorbed so far: in June that is a small fraction of the season,
and how small varies with planting date and weather. 11 said a fair
in-season version would add the expected light for the rest of the
season. This is it.

THE ESTIMATE
------------
For a county at cutoff c, composites after c up to 12 are filled with

  that county's mean fAPAR and mean PAR for each composite, over the
  training years only, recomputed inside every fold

in two versions:

  lue_clim     the rest of the season assumed average for the county
  lue_scaled   the average fAPAR curve scaled by how this season's
               fAPAR so far compares with the same composites' average,
               the ratio clipped to 0.5 to 2 so a few cloud-filled early
               composites cannot run away with it

PAR for the rest of the season is always the county's average: at the
cutoff, the rest of the season's sunshine is unknown.

A county whose state is held out has no training years of its own, so
it gets the mean curve across all training counties instead. That is
the honest version of what such a county would face.

At cutoff 12 nothing is estimated and both versions must reproduce 10's
lue_1; the script checks that first.
"""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
lue = importlib.import_module("10_lue_model")
rob = importlib.import_module("11_robustness")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CUTOFFS = [6, 8, 10, 12]
SEASON = list(lue.SEASON)                 # composites 4..12
SCHEMES = ["year", "both_state"]
LABEL = {6: "late June", 8: "late July", 10: "late August", 12: "full LUE season"}


def per_composite(df):
    """fAPAR and PAR for composites 4..12, exactly as 10 builds them."""
    curve = df[base.CURVE].to_numpy(dtype="float64")
    n02, n98 = lue.end_members(df)
    filled = np.apply_along_axis(lue.fill_curve, 1, curve)
    fpar = (lue.FPAR_MAX - lue.FPAR_MIN) * (lue.sr(filled) - lue.sr(n02)) \
        / (lue.sr(n98) - lue.sr(n02)) + lue.FPAR_MIN
    fpar = np.clip(fpar, lue.FPAR_MIN, lue.FPAR_MAX)
    w = pd.read_parquet(lue.WEATHER)
    sw = (w.pivot_table(index=["fips", "year"], columns="composite", values="sw_mj_m2")
          .reindex(pd.MultiIndex.from_frame(df[["fips", "year"]])))[list(range(1, 15))].to_numpy()
    cols = [c - 1 for c in SEASON]
    return fpar[:, cols], lue.PAR_FRACTION * sw[:, cols]


def to_bu(apar):
    return lue.HI * lue.RUE * apar * 10 / lue.KG_HA_DRY_PER_BU_AC


def estimate(fpar, par, fips, tr, c, scaled):
    """APAR for the season as known at cutoff c, for every row, using
    climatology from the training rows only."""
    j = [k for k, comp in enumerate(SEASON) if comp <= c]     # observed composites
    later = [k for k, comp in enumerate(SEASON) if comp > c]
    so_far = (fpar[:, j] * par[:, j]).sum(axis=1)
    if not later:
        return so_far
    ftr = pd.DataFrame(fpar[tr], index=fips[tr]).groupby(level=0).mean()
    ptr = pd.DataFrame(par[tr], index=fips[tr]).groupby(level=0).mean()
    f_all, p_all = fpar[tr].mean(axis=0), par[tr].mean(axis=0)
    # copy=True: under pandas 3's copy-on-write, to_numpy() can return a
    # read-only view, and the fallback below writes into these arrays.
    fc = ftr.reindex(fips).to_numpy(copy=True)
    pc_ = ptr.reindex(fips).to_numpy(copy=True)
    missing = np.isnan(fc).any(axis=1)
    fc[missing], pc_[missing] = f_all, p_all
    if scaled and j:
        ratio = fpar[:, j].sum(axis=1) / np.maximum(fc[:, j].sum(axis=1), 1e-6)
        ratio = np.clip(ratio, 0.5, 2.0)[:, None]
    else:
        ratio = 1.0
    rest = (ratio * fc[:, later] * pc_[:, later]).sum(axis=1)
    return so_far + rest


def main() -> None:
    tee_to("inseason_lue")
    df = base.load()
    fpar, par = per_composite(df)
    fips = df.fips.to_numpy()
    y = df[base.TARGET].to_numpy()
    nbrs = {}

    # Check: at cutoff 12 the estimate is the plain light use efficiency
    # input, so predictions must equal 10's lue_1.
    ref = pd.read_parquet(ROOT / "data" / "predictions_lue.parquet")
    ref = ref[(ref.scheme == "year") & (ref.model == "lue_1")].y_pred.to_numpy()
    mine = np.full(len(df), np.nan)
    for _, tr, te in rob.folds(df, "year", nbrs):
        x = to_bu(estimate(fpar, par, fips, tr, 12, True))
        mine[te] = rob.through_origin(x[tr], y[tr], x[te])
    gap = float(np.nanmax(np.abs(mine - ref)))
    print(f"check: cutoff 12 against 10's lue_1, largest difference {gap:.2e} bu/acre")
    if gap > 1e-6:
        raise SystemExit("cutoff 12 does not reproduce lue_1; stop")

    rows = []
    for scheme in SCHEMES:
        for c in CUTOFFS:
            preds = {"lue_so_far": np.full(len(df), np.nan),
                     "lue_clim": np.full(len(df), np.nan),
                     "lue_scaled": np.full(len(df), np.nan)}
            for _, tr, te in rob.folds(df, scheme, nbrs):
                j = [k for k, comp in enumerate(SEASON) if comp <= c]
                so_far = to_bu((fpar[:, j] * par[:, j]).sum(axis=1))
                clim = to_bu(estimate(fpar, par, fips, tr, c, False))
                scl = to_bu(estimate(fpar, par, fips, tr, c, True))
                for name, x in (("lue_so_far", so_far), ("lue_clim", clim),
                                ("lue_scaled", scl)):
                    preds[name][te] = rob.through_origin(x[tr], y[tr], x[te])
            for m, p in preds.items():
                rows.append({"scheme": scheme, "cutoff": c, "known_by": LABEL[c],
                             "model": m, "rmse": float(np.sqrt(np.mean((p - y) ** 2)))})
            print(f"  {scheme} cutoff {c} done", flush=True)
    res = pd.DataFrame(rows)

    # Gradient boosting at the same cutoffs, from 11, for comparison.
    ins = pd.read_csv(RESULTS / "in_season.csv")
    g = ins[ins.model.isin(["gbm_detrended", "trend_only"])].rename(columns={"model": "m"})
    pd.set_option("display.width", 140)
    print("\n--- RMSE by cutoff ---")
    tab = res.pivot_table(index=["scheme", "model"], columns="cutoff", values="rmse")
    print(tab.round(1).to_string())
    print("\n  for comparison, from 11 (cutoffs 6, 8, 10, 14):")
    print(g.pivot_table(index=["scheme", "m"], columns="cutoff", values="rmse").round(1).to_string())

    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "inseason_lue.csv", index=False)
    print(f"\nwritten: {RESULTS / 'inseason_lue.csv'}")


if __name__ == "__main__":
    main()
