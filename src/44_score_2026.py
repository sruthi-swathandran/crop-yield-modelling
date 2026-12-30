"""
Score the 2026 predictions, by the rules in PREDICTION_2026.md.

    python src/44_score_2026.py --downloaded 2027-05-05

Written on 30 December 2026, before USDA published any 2026 county yields.
Runs in the cropyield environment, seconds. --downloaded is the day the
yields were fetched, which the rules ask to be recorded. First fetch them:

    python src/01_fetch_yields.py --years 2026-2026 --out data/nass_corn_yields_2026.csv

Reads   predictions/corn_2026.csv and .json, data/nass_corn_yields_2026.csv
Writes  results/score_2026_scores.csv, _gaps.csv, _by_state.csv,
        _counties.csv, results/score_2026_first_release.csv (the yields used)

It stops if the predictions no longer match their checksum, and it will
not score twice: the rules use USDA's first release, and later revisions
are to be reported separately.
"""

import argparse
import hashlib
import importlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

from runlog import tee_to

m40 = importlib.import_module("40_predict_2026")
ROOT = Path(__file__).resolve().parent.parent
RESULTS, PUB = ROOT / "results", ROOT / "predictions"
YIELDS = ROOT / "data" / "nass_corn_yields_2026.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloaded", required=True, type=date.fromisoformat)
    day = ap.parse_args().downloaded
    tee_to("score_2026")
    info = json.loads((PUB / "corn_2026.json").read_text())
    raw = (PUB / "corn_2026.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["sha256"]:
        raise SystemExit("the predictions do not match their checksum; restore the file "
                         "from the tag prediction-2026")
    first = RESULTS / "score_2026_first_release.csv"
    if first.exists():
        raise SystemExit("already scored on the first release; report revisions separately")
    y = pd.read_csv(YIELDS, dtype={"fips": str})
    y = y[y.year == 2026]
    if y.empty or y.duplicated("fips").any():
        raise SystemExit("no 2026 yields in the file, or more than one for a county")
    p = pd.read_csv(PUB / "corn_2026.csv", dtype={"fips": str})
    extra = sorted(set(y.fips) - set(p.fips))
    states = y.groupby("state_alpha").size()
    print(f"USDA county yields for 2026, downloaded {day}: {len(y)} counties in "
          f"{len(states)} states")
    missing = sorted(set(m40.STATES) - set(states.index))
    if missing:
        raise SystemExit(f"nothing yet for {missing}; wait until all eight are published")
    if extra:
        print(f"  {len(extra)} published counties were not predicted: {extra}")
    s, g, b, d = m40.score(p, y[["fips", m40.T]], "2026")
    for name, t in (("scores", s), ("gaps", g), ("by_state", b), ("counties", d)):
        t.assign(yields_downloaded=day).round(4).to_csv(
            RESULTS / f"score_2026_{name}.csv", index=False)
    y.assign(downloaded=day).to_csv(first, index=False)
    v = g[g.against == "county history"].iloc[0]
    print(f"\nBy the rules: {v.verdict.upper()} against county history, "
          f"{v.gap:+.1f} [{v.lo95:+.1f}, {v.hi95:+.1f}] bushels")
    print("written: five score_2026 tables in results/")


if __name__ == "__main__":
    main()
