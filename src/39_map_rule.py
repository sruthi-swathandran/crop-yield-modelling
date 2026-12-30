"""
What does it cost to train on each season's own corn map and predict with
last year's?

    python src/39_map_rule.py

Runs in the cropyield environment, under a minute. No downloads.

A prediction made before February has only the previous year's crop map.
21 measured what that costs when training used previous-year maps too.
Training on same-year maps and predicting with an older one is a third
case, and it is the one PREDICTION_2026.md uses. This compares all three
with each season held out, and sets the width of the 80% range from the
case actually used.

Previous-year maps were extracted for 2009 to 2021 only, one MODIS tile
per county, so every case here uses that extraction and is scored on
those seasons. 2008 is in the training data wherever training uses
same-year maps, as it is for the real prediction. It cannot be where
training uses previous-year maps, because there is no 2007 map. The first
version of this script left 2008 out of every case, which made the range
wider than it should have been.

Reads   data/one_tile/model_table.parquet, data/model_table_lag1.parquet,
        results/irrigation_share.csv
Writes  results/map_rule.csv, results/map_rule_width.csv, logs/map_rule.log
"""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")
irr = importlib.import_module("29_irrigation_feature")
his = importlib.import_module("31_county_history")

ROOT = Path(__file__).resolve().parent.parent
RESULTS, KEYS = ROOT / "results", ["fips", "year"]
T, COLS = base.TARGET, base.FEATURES + ["irrigated_share"]
CASES = {"same year, same year": ("cur", "cur"),
         "same year, previous year": ("cur", "lag"),
         "previous year, previous year": ("lag", "lag")}
USED, SEED = "same year, previous year", 839


def main() -> None:
    tee_to("map_rule")
    t = {}
    for name, path in (("cur", "one_tile/model_table.parquet"),
                       ("lag", "model_table_lag1.parquet")):
        base.TABLE = ROOT / "data" / path
        t[name] = irr.add_features(base.load())
    first = t["cur"][t["cur"].year == 2008]
    both = t["cur"][KEYS].merge(t["lag"][KEYS])
    t = {k: both.merge(v, on=KEYS) for k, v in t.items()}
    y, d = t["cur"][T].to_numpy(), both.assign(state_alpha=t["cur"].state_alpha)
    e = {c: np.full(len(both), np.nan) for c in CASES}
    for season in np.sort(both.year.unique()):
        te = (both.year == season).to_numpy()
        for c, (a, b) in CASES.items():
            train = t[a][~te]
            if a == "cur":
                train = pd.concat([first, train], ignore_index=True)
            past = his.history(train, t["cur"][te]) - y[te]
            e[c][te] = (np.asarray(rob.gbm(train, t[b][te], COLS)[0]) - y[te] + past) / 2
    for c in CASES:
        d[c] = e[c]
    d = d.dropna().reset_index(drop=True)
    print(f"scored on {len(d):,} county-years, {d.year.min()} to {d.year.max()}, "
          f"average of county history and boosting with irrigated share")
    print("\n--- maps for training, then for predicting ---")
    rows, calm = [], d.year != 2012
    for c in CASES:
        rows.append({"maps": c, "rmse": his.rmse(d[c]), "bias": d[c].mean(),
                     "rmse_without_2012": his.rmse(d[c][calm]), "n": len(d)})
    r = pd.DataFrame(rows)
    print(r.round(2).to_string(index=False))
    b = his.two_way(d, list(CASES), np.random.default_rng(SEED))
    other = "previous year, previous year"
    lo, hi = np.percentile(b[USED] - b[other], [2.5, 97.5])
    print(f"  case used minus previous-year maps throughout: "
          f"{his.rmse(d[USED]) - his.rmse(d[other]):+.2f} [{lo:+.2f}, {hi:+.2f}]")
    r.to_csv(RESULTS / "map_rule.csv", index=False)

    print("\n--- half-width of an 80% range: 80th percentile of the error's size ---")
    w = pd.DataFrame([{"maps": c, "half_width": float(np.quantile(d[c].abs(), 0.8))}
                      for c in CASES])
    print(w.round(1).to_string(index=False))
    # each season scored with a width set by the others
    inside = np.zeros(len(d), bool)
    for s in d.year.unique():
        k = (d.year == s).to_numpy()
        inside[k] = d[USED].abs()[k] <= np.quantile(d[USED].abs()[~k], 0.8)
    print(f"  width set by the other seasons covers {inside.mean():.1%}, and "
          f"{inside[(d.year == 2012).to_numpy()].mean():.1%} in 2012")
    w["used"] = w.maps == USED
    w.to_csv(RESULTS / "map_rule_width.csv", index=False)
    print("written: results/map_rule.csv, results/map_rule_width.csv")


if __name__ == "__main__":
    main()
