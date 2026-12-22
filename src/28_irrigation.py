"""
Does irrigation explain why the model underestimated Nebraska in 2012?

    python src/28_irrigation.py             fetch from NASS, then analyse
    python src/28_irrigation.py --analyse   analyse the saved fetch again

Runs in the cropyield environment, a few minutes. The fetch needs
NASS_API_KEY in .env.

Reads   data/predictions_robust.parquet, data/predictions_conformal.parquet,
        data/counties.gpkg
Writes  data/nass_irrigation_census.csv, data/nass_yield_by_practice.csv
        results/irrigation_share.csv, results/irrigation_tests.csv,
        results/irrigation_coverage.csv, results/irrigation_yields_2012.csv,
        logs/irrigation.log

THE HYPOTHESIS
--------------
With a year and a state held out, gradient boosting underestimated the
32 Nebraska counties west of 99 W by 58 bushels in 2012. The README
suggested irrigation: irrigated corn kept its yield while the landscape
browned, and a model trained without Nebraska has seen little of that.

THE MEASURE
-----------
Irrigated share = irrigated corn-for-grain acres harvested / all
corn-for-grain acres harvested, Census of Agriculture, by county.
The main test uses the 2007 census. The 2012 census is itself touched by
the drought: dryland corn that failed was not harvested for grain, which
pushes the irrigated share up exactly where the drought was worst. 2012
and 2017 are reported as checks.

A county with a total but no irrigated record is counted as zero. A
withheld figure, (D), is missing, never zero.

WHAT WOULD SUPPORT IT, SET DOWN BEFORE RUNNING
----------------------------------------------
Error is predicted minus actual, so an underestimate is negative.

1  In Nebraska in 2012 the error falls as irrigated share rises.
2  The slope is steeper in 2012 than in the other 13 seasons. If it is
   the same every year, irrigation explains a standing bias against
   Nebraska and not the drought.
3  The slope survives comparing counties only with others in the same
   district. Nebraska gets drier westward and irrigation rises with it,
   so without this step irrigation could be standing in for longitude.
4  Irrigated yields fell less in 2012 than non-irrigated yields in the
   same counties. This uses NASS survey yields and no model at all.
5  Interval coverage is lower where irrigated share is higher.

1 without 3 would leave irrigation and longitude inseparable. Intervals
resample districts, and Nebraska has only eight, so they are rough.
"""

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
CENSUS_CSV = DATA / "nass_irrigation_census.csv"
YIELD_CSV = DATA / "nass_yield_by_practice.csv"
URL = "https://quickstats.nass.usda.gov/api/api_GET/"
STATES = ["IA", "IL", "IN", "NE", "MN", "OH", "MO", "SD"]
CENSUS_YEARS = [2007, 2012, 2017]
MAIN = 2007
TOTAL = "CORN, GRAIN - ACRES HARVESTED"
IRRIGATED = "CORN, GRAIN, IRRIGATED - ACRES HARVESTED"
B, SEED = 5000, 128


# --- fetching --------------------------------------------------------

def request(key, label, **params):
    """One request. Errors are reported without the URL, which holds the key."""
    import requests
    for attempt in range(1, 5):
        problem = None
        try:
            r = requests.get(URL, params={"key": key, "format": "JSON", **params},
                             timeout=180)
            if r.status_code == 200:
                rows = r.json().get("data", [])
                print(f"  {label}: {len(rows):,} records", flush=True)
                return pd.DataFrame(rows)
            problem = f"HTTP {r.status_code}"
            if r.status_code == 400:       # NASS's answer when nothing matches
                print(f"  {label}: HTTP 400, no matching records", flush=True)
                return pd.DataFrame()
        except (requests.RequestException, ValueError) as e:
            problem = type(e).__name__
        print(f"  {label}: {problem}, attempt {attempt}/4", flush=True)
        time.sleep(5 * attempt)
    raise SystemExit(f"{label}: no answer after 4 attempts. Rerun to try again.")


def number(s):
    """NASS strings to numbers. (Z) means under half a unit; (D) is withheld."""
    s = s.astype(str).str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(s.mask(s == "(Z)", "0"), errors="coerce")


def with_fips(d):
    d = d[d.county_code.astype(str).str.zfill(3) != "998"].copy()
    d["fips"] = (d.state_fips_code.astype(str).str.zfill(2)
                 + d.county_code.astype(str).str.zfill(3))
    d["year"] = d.year.astype(int)
    return d


def fetch():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = os.getenv("NASS_API_KEY")
    if not key:
        raise SystemExit("NASS_API_KEY not found. Put it in .env at the repo root.")

    print("--- Census of Agriculture, corn for grain, acres harvested ---")
    parts = []
    for i, st in enumerate(STATES, 1):
        for desc in (TOTAL, IRRIGATED):
            d = request(key, f"{i}/{len(STATES)} {st} "
                             f"{'irrigated' if desc == IRRIGATED else 'total'}",
                        source_desc="CENSUS", agg_level_desc="COUNTY",
                        state_alpha=st, short_desc=desc, domain_desc="TOTAL")
            if len(d):
                parts.append(d)
            time.sleep(1)
    if not parts:
        raise SystemExit("No census records came back; nothing written.")
    d = with_fips(pd.concat(parts, ignore_index=True))
    d = d[d.year.isin(CENSUS_YEARS)]
    print("  records kept, by item and census:")
    print(d.groupby(["short_desc", "year"]).size().unstack(fill_value=0).to_string())
    census = d[["fips", "state_alpha", "county_name", "year", "short_desc", "Value"]]

    print("--- Survey yields by practice, Nebraska ---")
    parts = []
    for practice in ("IRRIGATED", "NON-IRRIGATED"):
        d = request(key, f"NE {practice.lower()}", source_desc="SURVEY",
                    agg_level_desc="COUNTY", state_alpha="NE",
                    commodity_desc="CORN", util_practice_desc="GRAIN",
                    statisticcat_desc="YIELD", prodn_practice_desc=practice)
        if len(d):
            parts.append(d)
        time.sleep(1)
    cols = ["fips", "year", "prodn_practice_desc", "unit_desc", "Value"]
    prac = (with_fips(pd.concat(parts, ignore_index=True))[cols] if parts
            else pd.DataFrame(columns=cols))
    census.to_csv(CENSUS_CSV, index=False)
    prac.to_csv(YIELD_CSV, index=False)
    print(f"  written: {CENSUS_CSV.name}, {YIELD_CSV.name}")


# --- analysis --------------------------------------------------------

def shares(census):
    """One row per county and census. Missing and zero are kept apart."""
    c = census.assign(v=number(census.Value))
    dup = c.duplicated(["fips", "year", "short_desc"]).sum()
    if dup:
        raise SystemExit(f"{dup} duplicate census rows; the item filter is wrong.")
    w = c.pivot(index=["fips", "year"], columns="short_desc", values="v")
    listed = c.assign(one=1).pivot(index=["fips", "year"], columns="short_desc",
                                   values="one")
    for col in (TOTAL, IRRIGATED):
        if col not in w:
            raise SystemExit(f"No '{col}' records; the item name may have changed.")
    irr = w[IRRIGATED].mask(listed[IRRIGATED].isna() & w[TOTAL].notna(), 0.0)
    out = pd.DataFrame({"total": w[TOTAL], "irrigated": irr,
                        "assumed_zero": listed[IRRIGATED].isna() & w[TOTAL].notna()})
    out["share"] = (out.irrigated / out.total.where(out.total > 0))
    if (out.share > 1.0001).any():
        raise SystemExit("Irrigated acres exceed total acres somewhere.")
    return out.reset_index()


def centre(v, groups=None):
    """Subtract the mean, or each group's own mean."""
    v = np.asarray(v, float)
    if groups is None:
        return v - v.mean()
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    return v - (np.bincount(g, v) / np.bincount(g))[g]


def slope(x, y, groups=None):
    """Least-squares slope, within groups when given."""
    x, y = centre(x, groups), centre(y, groups)
    ss = (x ** 2).sum()
    return (x * y).sum() / ss if ss > 1e-12 else np.nan


def slope_given_lon(d, col):
    """Slope on share within districts, with longitude held constant too."""
    X = np.column_stack([centre(d.share, d.block), centre(d.lon, d.block)])
    return np.linalg.lstsq(X, centre(getattr(d, col), d.block), rcond=None)[0][0]


def boot(d, stat, rng):
    """Interval from resampling districts whole, relabelled so that a
    district drawn twice counts as two."""
    cols = {c: d[c].to_numpy(float) for c in ("share", "lon", "error", "other", "excess")}
    where = [np.flatnonzero((d.region == r).to_numpy()) for r in sorted(d.region.unique())]
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(where), len(where))
        ix = np.concatenate([where[k] for k in pick])
        block = np.repeat(np.arange(len(pick)), [len(where[k]) for k in pick])
        vals.append(stat(SimpleNamespace(block=block, **{c: v[ix] for c, v in cols.items()})))
    return np.nanpercentile(vals, [2.5, 97.5])


def analyse():
    import geopandas as gpd
    rng = np.random.default_rng(SEED)
    census = pd.read_csv(CENSUS_CSV, dtype={"fips": str})
    sh = shares(census)
    RESULTS.mkdir(exist_ok=True)
    sh.to_csv(RESULTS / "irrigation_share.csv", index=False)

    p = pd.read_parquet(DATA / "predictions_robust.parquet")
    p = p[(p.scheme == "both_state") & (p.model == "gbm_detrended")].copy()
    p["state"] = p.region.str[:2]
    p["error"] = p.y_pred - p.y_true
    geo = gpd.read_file(DATA / "counties.gpkg").to_crs(5070)
    lon = dict(zip(geo.fips, geo.centroid.to_crs(4326).x))
    p["lon"] = p.fips.map(lon)

    print(f"\n--- irrigated share of corn for grain, {MAIN} census ---")
    m = sh[sh.year == MAIN].merge(p[["fips", "state"]].drop_duplicates(), on="fips")
    print(m.groupby("state").agg(
        counties=("share", "size"), withheld=("share", lambda s: s.isna().sum()),
        assumed_zero=("assumed_zero", "sum"), median=("share", "median"),
        highest=("share", "max")).round(3).to_string())

    ne = p[p.state == "NE"]
    n12 = ne[ne.year == 2012]
    print(f"\nNebraska 2012: {len(n12)} counties; west of 99 W "
          f"{(n12.lon < -99).sum()}, mean error "
          f"{n12[n12.lon < -99].error.mean():+.1f} (README: 32 and -58)")

    rows = []
    print("\n--- tests 1 to 3: change in error per 10 points of irrigated share ---")
    print("  negative means more irrigated counties are underestimated more")
    for cy in CENSUS_YEARS:
        s = sh[sh.year == cy].set_index("fips").share
        d = ne.assign(share=ne.fips.map(s)).dropna(subset=["share"])
        d12 = d[d.year == 2012]
        if len(d12) < 20:
            print(f"  census {cy}: only {len(d12)} counties, skipped")
            continue
        # each county's 2012 error less its own average in other seasons,
        # so the same counties are compared with themselves
        other = d[d.year != 2012].groupby("fips").error.mean()
        ex = d12.assign(other=d12.fips.map(other)).dropna(subset=["other"])
        ex = ex.assign(excess=ex.error - ex.other, block=ex.region)
        tests = [
            ("1 2012 error", ex, lambda q: 0.1 * slope(q.share, q.error)),
            ("  other seasons", ex, lambda q: 0.1 * slope(q.share, q.other)),
            ("2 2012 minus other seasons", ex, lambda q: 0.1 * slope(q.share, q.excess)),
            ("3 2012 error, within district", ex,
             lambda q: 0.1 * slope(q.share, q.error,
                                   q.block)),
            ("3 2012 minus others, within district", ex,
             lambda q: 0.1 * slope(q.share, q.excess,
                                   q.block)),
        ]
        print(f"  census {cy}{' (main)' if cy == MAIN else ''}: {len(ex)} counties, "
              f"{ex.region.nunique()} districts, share against longitude "
              f"r = {ex.share.corr(ex.lon):+.2f}, share against 2012 error "
              f"r = {ex.share.corr(ex.error):+.2f}")
        for name, q, f in tests:
            est = f(q)
            lo, hi = boot(q, f, rng)
            clear = "yes" if lo * hi > 0 else "no"
            print(f"    {name:<38} {est:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  clear: {clear}",
                  flush=True)
            rows.append({"census": cy, "test": name.strip(), "bu_per_10_points": est,
                         "lo95": lo, "hi95": hi, "clear": clear, "counties": len(q)})
        # Added after the first run: districts are wide enough to have a
        # drier side, so longitude is held constant within them as well.
        rng_lon = np.random.default_rng(SEED + cy)
        for name, col in (("3b 2012 error, district and longitude", "error"),
                          ("3b 2012 minus others, same", "excess")):
            f = lambda q, col=col: 0.1 * slope_given_lon(q, col)
            est = f(ex)
            lo, hi = boot(ex, f, rng_lon)
            clear = "yes" if lo * hi > 0 else "no"
            print(f"    {name:<38} {est:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  clear: {clear}",
                  flush=True)
            rows.append({"census": cy, "test": name, "bu_per_10_points": est,
                         "lo95": lo, "hi95": hi, "clear": clear, "counties": len(ex)})
        if cy == MAIN:
            west = ex.lon < -99
            k = slope(ex.share, ex.error)
            kd = slope(ex.share, ex.error, ex.region)
            gap = ex.error[west].mean() - ex.error[~west].mean()
            dshare = ex.share[west].mean() - ex.share[~west].mean()
            print(f"    west minus east: error {gap:+.1f} bu, irrigated share "
                  f"{100 * dshare:+.0f} points")
            print(f"    share of that gap irrigation would account for: "
                  f"{100 * k * dshare / gap:.0f}% at the overall slope, "
                  f"{100 * kd * dshare / gap:.0f}% at the within-district slope")
            rows.append({"census": cy, "test": "west minus east error, bu",
                         "bu_per_10_points": gap, "counties": len(ex)})
            rows.append({"census": cy, "test": "gap explained, within-district slope",
                         "bu_per_10_points": kd * dshare / gap,
                         "counties": len(ex)})
    pd.DataFrame(rows).rename(columns={"bu_per_10_points": "value"}).to_csv(
        RESULTS / "irrigation_tests.csv", index=False)

    print("\n--- test 4: Nebraska yields by practice, same counties, no model ---")
    y = pd.read_csv(YIELD_CSV, dtype={"fips": str})
    y = y[y.unit_desc == "BU / ACRE"]
    y = y.assign(v=number(y.Value)).dropna(subset=["v"])
    prac = []
    if y.duplicated(["fips", "year", "prodn_practice_desc"]).any():
        raise SystemExit("Duplicate yields by practice; the filter is wrong.")
    w = y.pivot(index=["fips", "year"], columns="prodn_practice_desc", values="v")
    if {"IRRIGATED", "NON-IRRIGATED"} <= set(w.columns):
        w = w[["IRRIGATED", "NON-IRRIGATED"]].dropna().reset_index()
        base = w[w.year.between(2008, 2011)].groupby("fips")[
            ["IRRIGATED", "NON-IRRIGATED"]].mean()
        now = w[w.year == 2012].set_index("fips")[["IRRIGATED", "NON-IRRIGATED"]]
        j = now.join(base, rsuffix="_base", how="inner")
        print(f"  counties reporting both in 2012 and in 2008 to 2011: {len(j)}")
        for c in ("IRRIGATED", "NON-IRRIGATED"):
            if len(j):
                a, b = j[c].mean(), j[c + "_base"].mean()
                print(f"    {c.lower():<14} 2008-2011 {b:6.1f}   2012 {a:6.1f}   "
                      f"change {a - b:+6.1f} ({100 * (a / b - 1):+.0f}%)")
                prac.append({"practice": c.lower(), "counties": len(j),
                             "mean_2008_2011": b, "mean_2012": a})
        pd.DataFrame(prac).to_csv(RESULTS / "irrigation_yields_2012.csv", index=False)
    else:
        print("  NASS returned no counties with both practices; test not possible")

    print("\n--- test 5: interval coverage by irrigated share, year and state held out ---")
    q = pd.read_parquet(DATA / "predictions_conformal.parquet")
    q = q[(q.scheme == "both_state") & (q.state_alpha == "NE")].copy()
    q["share"] = q.fips.map(sh[sh.year == MAIN].set_index("fips").share)
    q = q.dropna(subset=["share"])
    county = q.drop_duplicates("fips").set_index("fips").share
    third = pd.qcut(county.rank(method="first"), 3,
                    labels=["least irrigated", "middle", "most irrigated"])
    q["third"] = q.fips.map(third)
    q["covered"] = (q.y_true >= q.lo_block) & (q.y_true <= q.hi_block)
    q["above"] = q.y_true > q.hi_block
    q["below"] = q.y_true < q.lo_block
    q["season"] = np.where(q.year == 2012, "2012", "other seasons")
    cov = q.groupby(["season", "third"], observed=True).agg(
        share=("share", "mean"), covered=("covered", "mean"),
        yield_above=("above", "mean"), yield_below=("below", "mean"),
        n=("covered", "size")).round(3)
    print(cov.to_string())
    cov.reset_index().to_csv(RESULTS / "irrigation_coverage.csv", index=False)
    print("\nwritten: irrigation_share.csv, irrigation_tests.csv, "
          "irrigation_coverage.csv in results/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true",
                    help="skip the fetch and use the saved files")
    args = ap.parse_args()
    tee_to("irrigation")
    t0 = time.time()
    if not args.analyse:
        fetch()
    analyse()
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
