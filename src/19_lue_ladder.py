"""
In 2012, was it integration over the season or the physics that helped
the light use efficiency model?

    python src/19_lue_ladder.py

Runs in the cropyield environment, a few minutes.

Reads   data/model_table.parquet, data/weather_composites.parquet,
        data/counties.gpkg
Writes  results/ladder_scores.csv, results/ladder_2012.csv, logs/ladder.log

THE QUESTION 11 LEFT OPEN
-------------------------
In the 2012 drought, with a year and a state held out, the light use
efficiency model scored 31.1 and k x peak NDVI 53.6, with one fitted
parameter each. The README could not say which part of the model made
the difference: summing over the season, or the physics of turning
greenness into absorbed light.

THE LADDER
----------
Four models, every one of the form yield = k x something, with k fitted
on the training folds and nothing else fitted. Each rung adds one
ingredient to the one below:

  peak         k x peak NDVI                          (11's peak_k)
  ndvi_sum     k x NDVI summed over composites 4-12   + integration
  ndvi_scaled  k x NDVI rescaled linearly between the
               fAPAR end members, then summed          + removing the bare-soil baseline
  fapar_sum    k x fAPAR summed over composites 4-12  + the simple-ratio stretch
  apar_sum     k x fAPAR x PAR summed, same window    + sunlight  (= 10's lue_1)

The fAPAR transform does two things at once. It puts bare soil, NDVI
about 0.24, at zero instead of letting it add a constant to every
composite of the sum. And through the simple ratio (1 + NDVI)/(1 - NDVI)
it stretches the top of the scale, where NDVI saturates over dense
canopy. ndvi_scaled does only the first, so the step from it to
fapar_sum isolates the second.

The season window, the cloud filling and the fAPAR end members are 10's,
unchanged, so the top rung reproduces lue_1 exactly; the script checks
that before reporting anything.

Wherever the 2012 error falls between two rungs is the ingredient that
did the work. If it falls between peak and ndvi_sum, integration did
it and the physics added nothing; if between fapar_sum and apar_sum, it
was the sunlight term.

Intervals: all years resample seasons; 2012 alone resamples districts
within 2012, as in 11.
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
SCHEMES = ["random", "year", "region", "state", "both", "both_state"]
RUNGS = ["peak", "ndvi_sum", "ndvi_scaled", "fapar_sum", "apar_sum"]
SEED = 41


def main() -> None:
    tee_to("ladder")
    df = base.load()
    inp = lue.lue_inputs(df)
    cols = [c - 1 for c in lue.SEASON]
    filled = np.apply_along_axis(lue.fill_curve, 1, df[base.CURVE].to_numpy(dtype="float64"))
    n02, n98 = lue.end_members(df)
    scaled = np.clip((filled - n02) / (n98 - n02), 0, 1)
    df = df.assign(
        peak=df.ndvi_peak.to_numpy(),
        ndvi_sum=filled[:, cols].sum(axis=1),
        ndvi_scaled=scaled[:, cols].sum(axis=1),
        fapar_sum=inp.fpar_mean.to_numpy() * len(cols),
        apar_sum=inp.apar_total.to_numpy(),
    )
    nbrs = rob.district_neighbours(df)
    y = df[base.TARGET].to_numpy()

    long = []
    for scheme in SCHEMES:
        preds = {r: np.full(len(df), np.nan) for r in RUNGS}
        for _, tr, te in rob.folds(df, scheme, nbrs):
            for r in RUNGS:
                x_tr, x_te = df[r].to_numpy()[tr], df[r].to_numpy()[te]
                preds[r][te] = rob.through_origin(x_tr, y[tr], x_te)
        for r, p in preds.items():
            long.append(df[["fips", "year", "region"]].assign(
                scheme=scheme, model=r, y_true=y, y_pred=p))
        print(f"  {scheme} done", flush=True)
    long = pd.concat(long, ignore_index=True)

    # The top rung must be 10's lue_1, or the ladder is not measuring
    # what it says. lue_1 is k x lue_0, and lue_0 is apar_sum times a
    # constant, so the predictions must agree to rounding.
    ref = pd.read_parquet(ROOT / "data" / "predictions_lue.parquet")
    ref = ref[(ref.scheme == "year") & (ref.model == "lue_1")].reset_index(drop=True)
    mine = long[(long.scheme == "year") & (long.model == "apar_sum")].reset_index(drop=True)
    gap = float(np.abs(ref.y_pred.to_numpy() - mine.y_pred.to_numpy()).max())
    print(f"\n  check: top rung against 10's lue_1, largest difference {gap:.2e} bu/acre")
    if gap > 1e-6:
        raise SystemExit("top rung does not reproduce lue_1; stop")

    # --- all years ---------------------------------------------------
    rng = np.random.default_rng(SEED)
    years = sorted(df.year.unique())
    counts = rob.boot_counts(len(years), rng)
    boots = rob.boot_rmse(long, "year", counts, years)
    rows = []
    for (s, m), b in boots.items():
        g = long[(long.scheme == s) & (long.model == m)]
        lo, hi = rob.ci(b)
        rows.append({"scheme": s, "model": m, "lo95": lo, "hi95": hi,
                     "rmse": float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))})
    scores = pd.DataFrame(rows)
    scores["model"] = pd.Categorical(scores.model, RUNGS, ordered=True)
    pd.set_option("display.width", 140)
    print("\n--- all years, RMSE ---")
    print(scores.pivot_table(index="model", columns="scheme", values="rmse",
                             observed=True)[SCHEMES].round(1).to_string())

    # --- 2012, and each step up the ladder ------------------------
    l12 = long[long.year == 2012]
    regions = sorted(l12.region.unique())
    rc = rob.boot_counts(len(regions), np.random.default_rng(SEED + 1))
    b12 = rob.boot_rmse(l12, "region", rc, regions)
    rows12 = []
    for s in ["year", "both", "both_state"]:
        for i, r in enumerate(RUNGS):
            g = l12[(l12.scheme == s) & (l12.model == r)]
            e = g.y_pred - g.y_true
            lo, hi = rob.ci(b12[(s, r)])
            row = {"scheme": s, "model": r, "rmse_2012": float(np.sqrt(np.mean(e ** 2))),
                   "lo95": lo, "hi95": hi, "bias_2012": float(e.mean())}
            if i > 0:
                prev = RUNGS[i - 1]
                d = b12[(s, r)] - b12[(s, prev)]
                dlo, dhi = rob.ci(d)
                row.update({"step_from": prev,
                            "step": row["rmse_2012"] - rows12[-1]["rmse_2012"],
                            "step_lo95": dlo, "step_hi95": dhi,
                            "clear": "yes" if (dlo > 0 or dhi < 0) else "no"})
            rows12.append(row)
    r12 = pd.DataFrame(rows12)
    print("\n--- 2012, intervals resample districts within 2012 ---")
    print("  step: change in 2012 RMSE from the rung below; negative helps")
    print(r12.round(1).to_string(index=False))

    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "ladder_scores.csv", index=False)
    r12.to_csv(RESULTS / "ladder_2012.csv", index=False)
    print(f"\nwritten: {RESULTS / 'ladder_scores.csv'}, {RESULTS / 'ladder_2012.csv'}")


if __name__ == "__main__":
    main()
