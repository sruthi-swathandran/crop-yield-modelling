"""
Unit tests for the pure functions the pipeline depends on.

    pip install pytest
    pytest tests -q

None of these touch data/, so they run in a second on a fresh clone.
They exist because the pipeline's own checks are runtime assertions
inside scripts that take hours: valuable, but they only fire on a full
rebuild. These fire on every commit.

The fold tests matter most. Every headline in this project is a
comparison between holdout schemes, so a fold generator that leaked a
row would not produce an error anywhere; it would quietly shrink the
gap the project is about.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

base = importlib.import_module("09_baseline_gbm")
lue = importlib.import_module("10_lue_model")
rob = importlib.import_module("11_robustness")
m07 = importlib.import_module("07_features")


# ------------------------------------------------------------------
# folds
# ------------------------------------------------------------------

@pytest.fixture
def panel():
    """Four states, three districts each, five counties per district,
    six seasons. Small enough to check exhaustively."""
    rows = []
    for st in ["IA", "IL", "NE", "MN"]:
        for d in range(3):
            for c in range(5):
                for y in range(2016, 2022):
                    rows.append({"fips": f"{st}{d}{c}", "state_alpha": st,
                                 "region": f"{st}-{d}", "year": y,
                                 "yield_bu_acre": 150.0 + y - 2016})
    return pd.DataFrame(rows)


ALL_SCHEMES = ["random", "year", "region", "region_buffer", "state",
               "both", "both_state"]


@pytest.mark.parametrize("scheme", ALL_SCHEMES)
def test_train_and_test_are_disjoint(panel, scheme):
    nbrs = {r: [] for r in panel.region.unique()}
    for _, tr, te in rob.folds(panel, scheme, nbrs):
        assert not (tr & te).any(), f"{scheme}: a row is in train and test"
        assert te.any(), f"{scheme}: an empty test fold"


@pytest.mark.parametrize("scheme", ALL_SCHEMES)
def test_every_row_is_tested_exactly_once(panel, scheme):
    nbrs = {r: [] for r in panel.region.unique()}
    seen = np.zeros(len(panel), int)
    for _, _, te in rob.folds(panel, scheme, nbrs):
        seen += te
    assert (seen == 1).all(), (
        f"{scheme}: {(seen != 1).sum()} rows tested {set(seen[seen != 1])} times")


def test_both_state_excludes_the_whole_year_and_the_whole_state(panel):
    """The scheme that carries the headline. Training must drop every row
    of the held-out season and every row of the held-out state, not just
    the rows where the two coincide."""
    nbrs = {r: [] for r in panel.region.unique()}
    for label, tr, te in rob.folds(panel, "both_state", nbrs):
        year, state = panel.year[te].iloc[0], panel.state_alpha[te].iloc[0]
        assert (panel.year[tr] != year).all(), f"{label}: a training row is in the held-out year"
        assert (panel.state_alpha[tr] != state).all(), f"{label}: a training row is in the held-out state"


def test_region_buffer_drops_neighbours_from_training(panel):
    """The fold that overturned the first spatial conclusion. A named
    neighbour must be absent from training, while still being tested in
    its own fold."""
    nbrs = {r: [] for r in panel.region.unique()}
    nbrs["IA-0"] = ["IA-1", "IL-0"]
    for label, tr, te in rob.folds(panel, "region_buffer", nbrs):
        if label != "IA-0":
            continue
        assert set(panel.region[te]) == {"IA-0"}
        assert not panel.region[tr].isin(["IA-0", "IA-1", "IL-0"]).any()
        break
    else:
        pytest.fail("no IA-0 fold")


def test_year_fold_holds_out_exactly_one_season(panel):
    nbrs = {r: [] for r in panel.region.unique()}
    for _, tr, te in rob.folds(panel, "year", nbrs):
        assert panel.year[te].nunique() == 1
        assert panel.year[te].iloc[0] not in set(panel.year[tr])


# ------------------------------------------------------------------
# phenology, from 07
# ------------------------------------------------------------------

def test_phenology_refuses_a_gappy_season():
    comp = np.arange(1, 15)
    v = np.full(14, np.nan)
    v[:7] = 0.5                                  # seven usable, one short
    assert m07.phenology(comp, v) is None
    v[7] = 0.5
    assert m07.phenology(comp, v) is not None


def test_phenology_finds_the_peak_and_its_position():
    comp = np.arange(1, 15)
    v = np.array([.2, .25, .3, .4, .55, .7, .82, .88, .9, .85, .7, .5, .35, .25])
    r = m07.phenology(comp, v)
    assert r["ndvi_peak"] == pytest.approx(0.9)
    assert r["ndvi_peak_composite"] == 9


def test_phenology_rates_use_composite_numbers_not_positions():
    """A cloud-lost composite in the middle must not make two others
    look closer together than they are."""
    comp = np.arange(1, 15)
    full = np.array([.2, .3, .4, .5, .6, .7, .8, .9, .8, .7, .6, .5, .4, .3])
    gappy = full.copy()
    gappy[4] = np.nan                            # drop one on the way up
    a, b = m07.phenology(comp, full), m07.phenology(comp, gappy)
    assert b["greenup_rate"] == pytest.approx(a["greenup_rate"], abs=1e-9)


def test_phenology_of_a_flat_curve_has_no_growth():
    comp = np.arange(1, 15)
    r = m07.phenology(comp, np.full(14, 0.6))
    assert r["greenup_rate"] == pytest.approx(0.0)
    assert r["ndvi_amplitude"] == pytest.approx(0.0)


def test_phenology_leaves_a_missing_start_missing():
    comp = np.arange(1, 15)
    v = np.linspace(0.2, 0.9, 14)
    v[:3] = np.nan                               # all three early composites cloudy
    r = m07.phenology(comp, v)
    assert np.isnan(r["ndvi_start"])


# ------------------------------------------------------------------
# the light use efficiency pieces, from 10
# ------------------------------------------------------------------

def test_bushel_conversion_matches_the_hand_calculation():
    # 56 lb/bu x 0.45359237 kg/lb x (1 - 0.155) moisture / 0.40468564 ha/acre
    assert lue.KG_HA_DRY_PER_BU_AC == pytest.approx(
        56 * 0.45359237 * 0.845 / 0.40468564, rel=1e-12)
    assert lue.KG_HA_DRY_PER_BU_AC == pytest.approx(53.04, abs=0.01)


def test_simple_ratio_is_monotone_and_matches_hand_values():
    x = np.linspace(-0.95, 0.95, 200)
    assert np.all(np.diff(lue.sr(x)) > 0)
    assert lue.sr(0.0) == pytest.approx(1.0)
    assert lue.sr(0.5) == pytest.approx(3.0)
    assert lue.sr(0.85) == pytest.approx(1.85 / 0.15)


def test_fill_curve_holds_the_ends_flat():
    v = np.array([np.nan, np.nan, 0.4, 0.6, np.nan, 0.8, np.nan, np.nan])
    f = lue.fill_curve(v)
    assert np.isfinite(f).all()
    assert f[0] == f[1] == pytest.approx(0.4)    # before the first value
    assert f[-1] == f[-2] == pytest.approx(0.8)  # after the last
    assert f[4] == pytest.approx(0.7)            # interpolated between


def test_through_origin_recovers_a_known_scale():
    x = np.linspace(1, 10, 50)
    assert rob.through_origin(x, 2.5 * x, np.array([4.0]))[0] == pytest.approx(10.0)


def test_trend_line_recovers_a_known_slope():
    df = pd.DataFrame({"year": np.arange(2008, 2022),
                       "yield_bu_acre": 100 + 3.0 * (np.arange(2008, 2022) - 2008)})
    line = base.trend(df)
    assert line([2008]) == pytest.approx(100.0)
    assert line([2022]) - line([2021]) == pytest.approx(3.0)


# ------------------------------------------------------------------
# scoring
# ------------------------------------------------------------------

def test_score_on_a_perfect_prediction():
    y = np.array([100.0, 150.0, 200.0])
    s = base.score(y, y.copy())
    assert s["rmse"] == pytest.approx(0.0)
    assert s["mae"] == pytest.approx(0.0)
    assert s["r2"] == pytest.approx(1.0)


def test_score_rmse_and_bias_by_hand():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])             # errors +2, -2, +3
    s = base.score(y, p)
    assert s["rmse"] == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert s["bias"] == pytest.approx(1.0)
