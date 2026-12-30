"""
The same USDA yields from the bulk file, for when the API refuses.

    python src/41_nass_bulk.py

Runs in the cropyield environment, several minutes: the file is read once,
in pieces. Reading only, no key and no requests.

On 30 December 2026 the Quick Stats API answered every request with
"403 Forbidden" from its gateway, before looking at the key. USDA also
publishes the whole crops database for download at
https://www.nass.usda.gov/datasets (qs.crops_DATE.txt.gz, about 1 GB).
Save it in data/ as it is, without unzipping.

Reads   data/qs.crops_*.txt.gz (the newest), data/nass_corn_yields_recent.csv
Writes  data/nass_corn_yields_2025.csv, data/nass_state_november.csv, the
        two files 01 and 40 --states would have written

The county yields for 2022 to 2024 are read the same way and compared with
the ones the API gave, so a wrong filter cannot pass unnoticed.
"""

import time
from pathlib import Path

import pandas as pd

from runlog import tee_to

DATA = Path(__file__).resolve().parent.parent / "data"
STATES = ["IA", "IL", "IN", "NE", "MN", "OH", "MO", "SD"]
NEED = ["SOURCE_DESC", "COMMODITY_DESC", "UTIL_PRACTICE_DESC", "PRODN_PRACTICE_DESC",
        "STATISTICCAT_DESC", "UNIT_DESC", "DOMAIN_DESC", "AGG_LEVEL_DESC", "STATE_ALPHA",
        "STATE_FIPS_CODE", "COUNTY_CODE", "COUNTY_NAME", "ASD_CODE", "ASD_DESC", "YEAR",
        "REFERENCE_PERIOD_DESC", "LOAD_TIME", "VALUE", "CV_%"]


def number(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "", regex=False),
                         errors="coerce")


def read(path):
    """Corn grain yields for the eight states, 2022 on, all practices."""
    keep, seen, t0 = [], 0, time.time()
    head = pd.read_csv(path, sep="\t", nrows=5, dtype=str)
    missing = [c for c in NEED if c not in head.columns]
    if missing:
        raise SystemExit(f"{path.name} has no columns {missing}; it holds "
                         f"{list(head.columns)}")
    for c in pd.read_csv(path, sep="\t", usecols=NEED, dtype=str, chunksize=1_000_000,
                         quoting=3, encoding="utf-8", encoding_errors="replace"):
        seen += len(c)
        keep.append(c[(c.SOURCE_DESC == "SURVEY") & (c.COMMODITY_DESC == "CORN")
                      & (c.UTIL_PRACTICE_DESC == "GRAIN")
                      & (c.STATISTICCAT_DESC == "YIELD")
                      & (c.UNIT_DESC == "BU / ACRE") & (c.DOMAIN_DESC == "TOTAL")
                      & (c.PRODN_PRACTICE_DESC == "ALL PRODUCTION PRACTICES")
                      & c.STATE_ALPHA.isin(STATES) & (number(c.YEAR) >= 2022)])
        print(f"    {seen / 1e6:5.0f} million rows read, {sum(map(len, keep)):,} kept   "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    d = pd.concat(keep, ignore_index=True)
    d["year"], d["value"] = number(d.YEAR).astype(int), number(d.VALUE)
    return d


def counties(d, years):
    c = d[(d.AGG_LEVEL_DESC == "COUNTY") & (d.REFERENCE_PERIOD_DESC == "YEAR")
          & d.year.isin(years) & (d.COUNTY_CODE.str.zfill(3) != "998")
          & d.value.notna()].copy()
    c["fips"] = c.STATE_FIPS_CODE.str.zfill(2) + c.COUNTY_CODE.str.zfill(3)
    c["asd"] = c.STATE_FIPS_CODE.str.zfill(2) + c.ASD_CODE.str.zfill(2)
    c["cv_pct"] = number(c["CV_%"])
    c = c.rename(columns={"STATE_ALPHA": "state_alpha", "COUNTY_NAME": "county_name",
                          "ASD_DESC": "asd_desc", "value": "yield_bu_acre"})
    if c.duplicated(["fips", "year"]).any():
        raise SystemExit("more than one yield for a county and year; the filter is wrong")
    return c[["fips", "state_alpha", "county_name", "asd", "asd_desc", "year",
              "yield_bu_acre", "cv_pct"]].sort_values(["fips", "year"])


def main() -> None:
    tee_to("nass_bulk")
    files = sorted(DATA.glob("qs.crops_*.txt.gz"))
    if not files:
        raise SystemExit("no data/qs.crops_*.txt.gz; download it from "
                         "https://www.nass.usda.gov/datasets")
    print(f"reading {files[-1].name}")
    d = read(files[-1])

    print("\n--- 2022 to 2024 against the yields the API gave ---")
    old = pd.read_csv(DATA / "nass_corn_yields_recent.csv", dtype={"fips": str})
    j = old.merge(counties(d, [2022, 2023, 2024]), on=["fips", "year"], how="outer",
                  suffixes=("_api", "_bulk"), indicator=True)
    both = j[j._merge == "both"]
    gap = (both.yield_bu_acre_api - both.yield_bu_acre_bulk).abs()
    print(f"  in both {len(both):,}, only from the API {(j._merge == 'left_only').sum()}, "
          f"only in the bulk file {(j._merge == 'right_only').sum()}")
    print(f"  yields that differ: {(gap > 1e-9).sum()}, largest difference {gap.max():.1f}")
    if len(both) < 0.98 * len(old) or (gap > 1e-9).mean() > 0.02:
        raise SystemExit("the bulk file does not reproduce the API; nothing written")

    print("\n--- November state yields ---")
    s = d[(d.AGG_LEVEL_DESC == "STATE") & d.year.isin([2025, 2026])
          & (d.REFERENCE_PERIOD_DESC == "YEAR - NOV FORECAST")].rename(
        columns={"STATE_ALPHA": "state_alpha", "value": "state_yield",
                 "REFERENCE_PERIOD_DESC": "reference_period_desc",
                 "LOAD_TIME": "load_time"})
    s = s[["year", "state_alpha", "state_yield", "reference_period_desc", "load_time"]]
    if len(s):
        print(s.pivot(index="state_alpha", columns="year", values="state_yield").to_string())
    if len(s) != 16 or s.state_yield.isna().any():
        print("  periods present:", sorted(d[d.AGG_LEVEL_DESC == "STATE"]
                                           .REFERENCE_PERIOD_DESC.unique()))
        raise SystemExit(f"expected 16 state yields, found {len(s)}; nothing written")

    c = counties(d, [2025])
    print(f"\n--- 2025 county yields ---\n  {len(c)} counties: "
          + ", ".join(f"{k} {v}" for k, v in c.groupby("state_alpha").size().items()))
    if c.empty:
        raise SystemExit("no 2025 county yields in this file; nothing written")
    c.to_csv(DATA / "nass_corn_yields_2025.csv", index=False)
    s.to_csv(DATA / "nass_state_november.csv", index=False)
    print("written: data/nass_corn_yields_2025.csv, data/nass_state_november.csv")


if __name__ == "__main__":
    main()
