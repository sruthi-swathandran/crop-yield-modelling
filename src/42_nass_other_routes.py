"""
USDA's yields when nass.usda.gov refuses the connection.

    python src/42_nass_other_routes.py

Runs in the cropyield environment, under a minute.

On 30 December 2026 the Quick Stats API, the NASS download page and USDA's
report library all refused this connection. The figures are public domain:

State yields    USDA's November Crop Production reports of 14 November 2025
                and 10 November 2026. Extracted from the reports' text by
                an AI assistant that could reach them, and kept in
                results/usda_november_state_yields.csv with each state's
                harvested area and production, whose arithmetic is checked
                here, and the address of each report.
County yields   github.com/ProductOfAmerica/usda-county-yields, an open
                project that copies NASS's bulk file on a schedule. It is
                not USDA, so its 2022 to 2024 yields are compared with the
                ones the USDA API gave before anything is written.

Writes  data/nass_corn_yields_2025.csv, data/nass_state_november.csv, the
        same two files as 41 or 01 and 40 --states
        results/nass_routes.json, where each came from
Reads   results/usda_november_state_yields.csv
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from runlog import tee_to

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIPS = {"17": "IL", "18": "IN", "19": "IA", "27": "MN", "29": "MO", "31": "NE",
        "39": "OH", "46": "SD"}
MIRROR = "https://cdn.jsdelivr.net/gh/ProductOfAmerica/usda-county-yields@main/data"


def get(url):
    try:
        r = requests.get(url, timeout=120)
    except requests.RequestException as e:
        raise SystemExit(f"{url}\n  could not be reached ({type(e).__name__}); "
                         f"nothing written") from None
    if r.status_code != 200:
        raise SystemExit(f"{url}\n  answered HTTP {r.status_code}; nothing written")
    return r


def november():
    """The 16 state yields, checked against USDA's own arithmetic."""
    d = pd.read_csv(ROOT / "results" / "usda_november_state_yields.csv")
    off = (d.harvested_1000_acres * d.yield_bu_acre - d.production_1000_bu).abs()
    want = {(y, s) for y in (2025, 2026) for s in FIPS.values()}
    if set(zip(d.year, d.state_alpha)) != want or len(d) != 16 or off.max() > 1:
        raise SystemExit("the state yields are incomplete or do not multiply out")
    print("  area times yield equals production in all 16 rows")
    return d


def counties():
    index = get(f"{MIRROR}/index.json").json()
    print(f"  copied from {index['source']['url'].rsplit('/', 1)[1]}")
    rows = []
    for fips, st in FIPS.items():
        d = get(f"{MIRROR}/states/{fips}/crops/corn.json").json()
        for code, c in d["counties"].items():
            s = [x for x in c["series"] if x.get("canonical") and
                 x["statistic"] == "YIELD" and x["unit"] == "BU / ACRE"]
            if len(s) > 1:
                raise SystemExit(f"{fips}{code}: more than one headline yield series")
            if s and code != "998":
                rows += [(fips + code, st, int(y), float(v), s[0].get("cv", {}).get(y))
                         for y, v in s[0]["values"].items() if int(y) >= 2022]
    return (pd.DataFrame(rows, columns=["fips", "state_alpha", "year", "yield_bu_acre",
                                        "cv_pct"]), index["source"])


def main() -> None:
    tee_to("nass_other_routes")
    print("--- state yields from the November reports ---")
    s = november()
    print(s.pivot(index="state_alpha", columns="year", values="yield_bu_acre").to_string())

    print("\n--- county yields ---")
    c, source = counties()
    old = pd.read_csv(DATA / "nass_corn_yields_recent.csv", dtype={"fips": str})
    past = c[c.year <= 2024]
    j = old.merge(past, on=["fips", "year"], how="outer", suffixes=("_api", ""),
                  indicator=True)
    both = j[j._merge == "both"]
    gap = (both.yield_bu_acre_api - both.yield_bu_acre).abs()
    print(f"  2022 to 2024 against the USDA API: in both {len(both):,}, only from the API "
          f"{(j._merge == 'left_only').sum()}, only here {(j._merge == 'right_only').sum()}")
    print(f"  yields that differ: {(gap > 1e-9).sum()}, largest difference {gap.max():.1f}")
    if len(both) < 0.98 * len(old) or (gap > 1e-9).mean() > 0.02:
        raise SystemExit("  this source does not reproduce the API; nothing written")

    new = c[c.year == 2025].copy()
    if new.empty:
        raise SystemExit("  no 2025 county yields here; nothing written")
    names = pd.concat([pd.read_csv(DATA / f, dtype={"fips": str}) for f in
                       ("nass_corn_yields.csv", "nass_corn_yields_recent.csv")])[
        ["fips", "county_name", "asd", "asd_desc"]].drop_duplicates("fips")
    n = len(new)
    new = new.merge(names, on="fips")
    print(f"  2025: {n} counties with a yield, {n - len(new)} of them never seen before "
          f"and left out; " + ", ".join(f"{k} {v}" for k, v in
                                        new.groupby("state_alpha").size().items()))
    new[["fips", "state_alpha", "county_name", "asd", "asd_desc", "year", "yield_bu_acre",
         "cv_pct"]].sort_values("fips").to_csv(DATA / "nass_corn_yields_2025.csv",
                                               index=False)
    s.rename(columns={"yield_bu_acre": "state_yield"})[
        ["year", "state_alpha", "state_yield"]].to_csv(
        DATA / "nass_state_november.csv", index=False)
    (ROOT / "results" / "nass_routes.json").write_text(json.dumps({
        "read_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "state_yields": sorted(s.report.unique()), "county_yields": MIRROR,
        "county_yields_copied_from": source["url"],
        "years_2022_to_2024": {"compared": len(both), "differ": int((gap > 1e-9).sum())}},
        indent=2) + "\n")
    print("written: data/nass_corn_yields_2025.csv, data/nass_state_november.csv")


if __name__ == "__main__":
    main()
