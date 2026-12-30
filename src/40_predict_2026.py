"""
The rehearsal on 2025 and the prediction for 2026, by the rules in
PREDICTION_2026.md (tag prediction-2026-rules).

    python src/40_predict_2026.py --states      USDA's November state yields
    python src/40_predict_2026.py --rehearse    2025, scored
    python src/40_predict_2026.py --publish     2026, written with a checksum

Runs in the cropyield environment, under a minute each. Needs 37, 38,
08_fetch_radiation.py --new, and for the rehearsal
    01_fetch_yields.py --years 2025-2025 --out data/nass_corn_yields_2025.csv

Reads   both model tables, data/ndvi_new, data/masks_full, the weather
        files, results/irrigation_share.csv, data/nass_state_november.csv
Writes  results/rehearsal_2025_scores.csv, _gaps.csv, _by_state.csv,
        _predictions.csv
        predictions/corn_2026.csv, predictions/corn_2026.json

Nothing about the model is decided here. The published number is the
average of county history and boosting with irrigated share, and the range
is 23.6 bushels either side.
"""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from runlog import tee_to

base = importlib.import_module("09_baseline_gbm")
rob = importlib.import_module("11_robustness")
oot = importlib.import_module("15_out_of_time")
irr = importlib.import_module("29_irrigation_feature")
his = importlib.import_module("31_county_history")
wx = importlib.import_module("32_weather")
f07 = importlib.import_module("07_features")

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, PUB = ROOT / "data", ROOT / "results", ROOT / "predictions"
T, F, KEYS = base.TARGET, base.FEATURES, ["fips", "year"]
S, W = ["irrigated_share"], wx.W
HALF = 23.6
MAIN = "prediction"
OTHERS = ["county history", "boosting", "boosting with irrigated share",
          "average with weather", "history matched to USDA"]
STATES = ["IA", "IL", "IN", "MN", "MO", "NE", "OH", "SD"]
NOVEMBER = DATA / "nass_state_november.csv"
SEED = 840


def fetch_states():
    from dotenv import load_dotenv
    m28 = importlib.import_module("28_irrigation")
    load_dotenv(ROOT / ".env")
    key = os.getenv("NASS_API_KEY")
    if not key:
        raise SystemExit("NASS_API_KEY not found. Put it in .env at the repo root.")
    parts = []
    for y in (2025, 2026):
        d = m28.request(key, f"state corn yields, November {y}", source_desc="SURVEY",
                        commodity_desc="CORN", util_practice_desc="GRAIN",
                        statisticcat_desc="YIELD", agg_level_desc="STATE", year=y,
                        reference_period_desc="YEAR - NOV FORECAST")
        if len(d):
            parts.append(d[d.state_alpha.isin(STATES)])
    if not parts:
        raise SystemExit("no November state yields came back; nothing written")
    d = pd.concat(parts, ignore_index=True)
    d = d[d.unit_desc == "BU / ACRE"]
    d["state_yield"] = m28.number(d.Value)
    d["year"] = d.year.astype(int)
    d = d[["year", "state_alpha", "state_yield", "reference_period_desc", "load_time"]]
    if d.duplicated(["year", "state_alpha"]).any() or d.state_yield.isna().any():
        print(d.to_string())
        raise SystemExit("duplicate or missing state yields")
    print(d.pivot(index="state_alpha", columns="year", values="state_yield").to_string())
    d.to_csv(NOVEMBER, index=False)
    print(f"written: {NOVEMBER.name}")


def features(ndvi):
    """07's features from county NDVI, without needing a yield."""
    n = ndvi.copy()
    doy = pd.to_datetime(n.date).dt.dayofyear
    if ((doy - f07.FIRST_DOY) % 16 != 0).any():
        raise SystemExit("a date is off the 16-day grid")
    n["composite"] = (doy - f07.FIRST_DOY) // 16 + 1
    n = n[n.composite.between(1, f07.N_COMPOSITES)]
    got = sorted(n.composite.unique())
    if got != list(range(1, f07.N_COMPOSITES + 1)):
        raise SystemExit(f"composites present: {got}; an image is missing")
    if n.duplicated(["fips", "year", "composite"]).any():
        raise SystemExit("duplicate county-dates")
    wide = n.pivot(index=KEYS, columns="composite", values="ndvi")
    wide.columns = [f"ndvi_{int(c):02d}" for c in wide.columns]
    rows = []
    for (fips, year), g in n.sort_values("composite").groupby(KEYS):
        r = f07.phenology(g.composite.to_numpy(), g.ndvi.to_numpy(dtype="float64"))
        if r is not None:
            rows.append({"fips": fips, "year": year, **r})
    out = pd.DataFrame(rows).merge(wide.reset_index(), on=KEYS)
    return out.rename(columns={"composites_above_0.7": "composites_above_07"})


def check_features(table):
    """The function above must give what the model was trained on."""
    n = pd.read_parquet(DATA / "ndvi_joined" / "ndvi_2023.parquet")
    j = features(n).merge(table, on=KEYS, suffixes=("", "_t"))
    gap = max((j[c] - j[f"{c}_t"]).abs().max() for c in F)
    if len(j) < 400 or gap > 1e-9:
        raise SystemExit(f"features do not match the model table ({gap:.2e})")
    print(f"  features rebuilt for 2023 match the model table in {len(j)} counties")


def weather():
    parts = [pd.read_parquet(DATA / f"weather_composites{x}.parquet")
             for x in ("", "_recent", "_new") if
             (DATA / f"weather_composites{x}.parquet").exists()]
    w, out = pd.concat(parts, ignore_index=True), []
    for s, comps in wx.STAGES.items():
        q = w[w.composite.isin(comps)]
        out.append(q.groupby(KEYS).agg(**{f"tmax_{s}": ("tmax_c", "mean"),
                                          f"rain_{s}": ("precip_mm", "sum")}))
    return pd.concat(out, axis=1).reset_index()


def corn_area(map_year):
    with np.load(DATA / "masks_full" / f"corn_{map_year}.npz") as z:
        s = pd.Series({k: float(z[k].sum()) for k in z.files})
    return s.groupby(s.index.str[:5]).sum()


def table():
    t = pd.concat([base.load(), oot.load_recent()], ignore_index=True)
    return t


def predict(all_past, ndvi, season, map_year, state_yields):
    """Every model for one season, trained on the seasons before it."""
    past = all_past[all_past.year < season]
    if past.year.max() != season - 1:
        raise SystemExit(f"training ends in {past.year.max()}, not {season - 1}")
    now = features(ndvi)
    names = pd.read_csv(DATA / "nass_corn_yields.csv", dtype={"fips": str})[
        ["fips", "county_name", "state_alpha"]].drop_duplicates("fips")
    now = now.merge(names, on="fips")
    both = irr.add_features(pd.concat([past, now], ignore_index=True)).merge(
        weather(), on=KEYS, how="left", validate="one_to_one")
    tr, te = both[both.year < season], both[both.year == season].reset_index(drop=True)
    if tr[W].isna().any().any():
        raise SystemExit("weather is missing for a training season")
    if te[W].isna().any().any():
        raise SystemExit(f"weather is missing for {season}; run 08 with --new")
    out = te[["fips", "county_name", "state_alpha", "year"]].copy()
    out["county history"] = his.history(tr, te)
    for name, cols in (("boosting", F), ("boosting with irrigated share", F + S),
                       ("with weather", F + S + W)):
        out[name] = np.asarray(rob.gbm(tr, te, cols)[0])
    none = out["county history"].isna()
    if none.any():
        print(f"  {none.sum()} counties have no past yield and are not predicted")
    out = out[~none].reset_index(drop=True)
    out[MAIN] = (out["county history"] + out["boosting with irrigated share"]) / 2
    out["average with weather"] = (out["county history"] + out.pop("with weather")) / 2
    area = out.fips.map(corn_area(map_year))
    want = out.state_alpha.map(state_yields)
    if want.isna().any() or area.isna().any():
        raise SystemExit("a state yield or a county's corn area is missing")
    part = (out["county history"] * area).groupby(out.state_alpha).sum()
    level = out.state_alpha.map(part / area.groupby(out.state_alpha).sum())
    out["history matched to USDA"] = out["county history"] + want - level
    print(f"  trained on {len(tr):,} county-years, {tr.year.min()} to {tr.year.max()}; "
          f"{len(out)} counties predicted for {season} with the {map_year} corn map")
    return out


def score(pred, actual, label):
    d = pred.merge(actual, on="fips", how="left", validate="one_to_one")
    never = d[T].isna().sum()
    d = d.dropna(subset=[T]).reset_index(drop=True)
    print(f"\n--- {label}: {len(d)} counties scored, {never} predicted but without a "
          f"published yield ---")
    e = pd.DataFrame({m: d[m] - d[T] for m in [MAIN] + OTHERS})
    scores = [{"test": label, "model": m, "rmse": his.rmse(e[m]), "bias": e[m].mean(),
               "n": len(d), "never_scored": never} for m in e]
    print(pd.DataFrame(scores)[["model", "rmse", "bias"]].round(1).to_string(index=False))
    inside = e[MAIN].abs() <= HALF
    by = pd.DataFrame({"n": inside.groupby(d.state_alpha).size(),
                       "covered": inside.groupby(d.state_alpha).mean(),
                       "rmse": e[MAIN].groupby(d.state_alpha).apply(his.rmse),
                       "bias": e[MAIN].groupby(d.state_alpha).mean()}).reset_index()
    print(f"\n  inside the 80% range: {inside.mean():.1%}")
    print(by.round(2).to_string(index=False))
    q = pd.concat([d[["fips", "year", "state_alpha"]], e], axis=1)
    b = his.two_way(q, list(e), np.random.default_rng(SEED), seasons=False)
    gaps = []
    print("\n  gap in error, resampling states; negative means the prediction is better")
    for m in OTHERS:
        lo, hi = np.percentile(b[MAIN] - b[m], [2.5, 97.5])
        est = his.rmse(e[MAIN]) - his.rmse(e[m])
        verdict = "tie" if lo <= 0 <= hi else ("better" if est < 0 else "worse")
        print(f"    against {m:<32} {est:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  {verdict}")
        gaps.append({"test": label, "against": m, "gap": est, "lo95": lo, "hi95": hi,
                     "verdict": verdict})
    return (pd.DataFrame(scores), pd.DataFrame(gaps),
            by.assign(test=label, overall=inside.mean()), d.assign(test=label))


def state_yields(season):
    s = pd.read_csv(NOVEMBER)
    return s[s.year == season].set_index("state_alpha").state_yield


def rehearse():
    t = table()
    check_features(t)
    y = pd.read_csv(DATA / "nass_corn_yields_2025.csv", dtype={"fips": str})
    y = y[y.year == 2025][["fips", T]]
    parts = []
    for map_year, label in ((2024, "2025, 2024 corn map"), (2025, "2025, 2025 corn map")):
        n = pd.read_parquet(DATA / "ndvi_new" / f"ndvi_2025_map{map_year}.parquet")
        parts.append(score(predict(t, n, 2025, map_year, state_yields(2025)), y, label))
    for name, k in (("scores", 0), ("gaps", 1), ("by_state", 2), ("predictions", 3)):
        pd.concat([p[k] for p in parts]).round(4).to_csv(
            RESULTS / f"rehearsal_2025_{name}.csv", index=False)
    print("\nwritten: four rehearsal_2025 tables in results/")


def publish():
    if not (RESULTS / "rehearsal_2025_scores.csv").exists():
        raise SystemExit("the rehearsal comes first")
    if (PUB / "corn_2026.csv").exists():
        raise SystemExit("predictions/corn_2026.csv exists; it is not overwritten")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip()
    if git("status", "--porcelain", "src"):
        raise SystemExit("commit src/ first, so the code version can be recorded")
    t = table()
    check_features(t)
    y = pd.read_csv(DATA / "nass_corn_yields_2025.csv", dtype={"fips": str})
    new = features(pd.read_parquet(DATA / "ndvi_new" / "ndvi_2025_map2025.parquet"))
    new = y[y.year == 2025].merge(new, on=KEYS)
    new["region"] = new.state_alpha + "-" + new.asd.astype(str)
    t = pd.concat([t, new], ignore_index=True)
    n = pd.read_parquet(DATA / "ndvi_new" / "ndvi_2026_map2025.parquet")
    p = predict(t, n, 2026, 2025, state_yields(2026))
    p["low_80"], p["high_80"] = p[MAIN] - HALF, p[MAIN] + HALF
    p = p[["fips", "county_name", "state_alpha", "year", MAIN, "low_80", "high_80"]
          + OTHERS].sort_values("fips").round(1)
    PUB.mkdir(exist_ok=True)
    out = PUB / "corn_2026.csv"
    # one line ending everywhere, so the checksum is the same on any machine
    out.write_bytes(p.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    info = {"file": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "counties": len(p), "code_version": git("rev-parse", "HEAD"),
            "rules": "PREDICTION_2026.md at tag prediction-2026-rules",
            "made_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (PUB / "corn_2026.json").write_bytes(json.dumps(info, indent=2).encode() + b"\n")
    print(p.groupby("state_alpha")[[MAIN] + OTHERS].mean().round(1).to_string())
    print(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for a in ("states", "rehearse", "publish"):
        g.add_argument(f"--{a}", action="store_true")
    args = ap.parse_args()
    tee_to("predict_2026")
    fetch_states() if args.states else rehearse() if args.rehearse else publish()


if __name__ == "__main__":
    main()
