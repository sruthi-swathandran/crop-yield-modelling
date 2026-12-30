# Methods and full results

The long version of the [README](README.md): all eighteen findings, how each was
tested, what went wrong along the way, and how to rebuild everything.

**Contents**

- [Findings](#findings)
- [The question](#the-question)
- [Data](#data)
  - [Two sources for the corn map](#two-sources-for-the-corn-map)
  - [Counties that cross a satellite tile edge](#counties-that-cross-a-satellite-tile-edge)
  - [The missing image of August 2024](#the-missing-image-of-august-2024)
  - [Terra's drift, and why 2025 is missing](#terras-drift-and-why-2025-is-missing)
  - [Why MODIS and not Sentinel-2](#why-modis-and-not-sentinel-2)
- [Models](#models)
  - [The light use efficiency model](#the-light-use-efficiency-model)
- [Results](#results)
  - [How much a random split flatters](#how-much-a-random-split-flatters)
  - [Space against time](#space-against-time)
  - [Flexible against linear](#flexible-against-linear)
  - [Does the physical model transfer better?](#does-the-physical-model-transfer-better)
  - [2012](#2012)
  - [What is known before harvest](#what-is-known-before-harvest)
  - [What the model uses](#what-the-model-uses)
  - [Tuning](#tuning)
  - [Detrending](#detrending)
  - [Seasons the model never saw](#seasons-the-model-never-saw)
  - [Has the drift changed the NDVI?](#has-the-drift-changed-the-ndvi)
  - [Sentinel-2 against MODIS](#sentinel-2-against-modis)
  - [Would 10 metres, and a 10 metre crop mask, have done better?](#would-10-metres-and-a-10-metre-crop-mask-have-done-better)
  - [How honest are the prediction intervals?](#how-honest-are-the-prediction-intervals)
  - [Telling the model about irrigation](#telling-the-model-about-irrigation)
  - [Does the irrigation gain last?](#does-the-irrigation-gain-last)
  - [What does the satellite add to a county's history?](#what-does-the-satellite-add-to-a-countys-history)
  - [2025, by rules fixed in advance](#2025-by-rules-fixed-in-advance)
  - [Does weather help?](#does-weather-help)
- [Corrections made along the way](#corrections-made-along-the-way)
- [Limits](#limits)
- [Possible further work](#possible-further-work)
  - [Sentinel-2 composited like MODIS](#sentinel-2-composited-like-modis)
  - [A drift test with an independent sensor](#a-drift-test-with-an-independent-sensor)
  - [2025, and after Terra](#2025-and-after-terra)
- [Setup](#setup)
  - [Pipeline](#pipeline)
  - [Tests](#tests)
- [References](#references)

---

## Findings

All errors are root mean squared error in bushels per acre, against a mean
yield of 161. Brackets are 95% intervals from resampling whole seasons.

1. **A random split understates the error by a third.** Gradient boosting
   scores 14.4 [13.6, 15.3] on random folds and 21.6 [19.6, 23.8] when a whole
   year and a whole state are held out together.
2. **A spatial holdout that leaves neighbours in training measures almost
   nothing.** Holding out a single district made space look easy (16.4).
   Excluding the district's neighbours as well raised that to 19.3, and holding
   out a whole state to 20.0, against 18.7 for an unseen year. Which of state
   and year is harder cannot be settled with eight states; that the leaking
   version was flattering the model can.
3. **Under strict spatial holdouts, gradient boosting is no better than ridge
   regression.** Boosting wins clearly on random folds (by 3.6). With a whole
   state, or a year and a state, held out the two are indistinguishable. With
   neighbouring districts removed the lead is 0.7, and it could be zero once
   states are resampled. Finding 16 covers what changes once
   irrigation is added.
4. **The light use efficiency model barely degrades when held out, but neither
   does any model with one or two parameters.** Its stability comes from having
   few parameters rather than from its physics, and it is less accurate than
   gradient boosting under every scheme.
5. **The light use efficiency model held up in the 2012 drought, against the
   prediction made before it was run, and the reason is NDVI saturation, not
   physics.** It matched gradient boosting there, and a one-parameter model on
   peak NDVI did far worse. A ladder of one-parameter models traces 21 of the
   26 bushels gained to one step: the simple-ratio transform inside fAPAR,
   which undoes NDVI's saturation over dense canopy. Sunlight added nothing.
6. **Most of the skill is available by late July and nearly all of it by late
   August.** By late June there is almost none. Using last year's corn map, the
   one a forecaster would actually have in July, costs 2 to 3 bushels from late
   July on.
7. **Removing the yield trend changed the direction of the error, not its size.**
   Within 2008 to 2021 the two versions were never clearly apart. On 2022 to 2024 they
   scored 21.5 with the trend removed and 21.0 without, a difference that could be
   zero. The first overestimated by 12 bushels, the second underestimated by 11 and by
   more each year.
8. **Tuned the usual way, the model expected 14.0 bushels of error and got 21.5
   on a held-out year and state.** Tuning on random inner folds picked the
   largest, finest trees allowed in all 37 folds and improved only the random
   score.
   Tuning on held-out inner folds picked small trees and cost 1.7 on the random
   score. Neither kind of tuning measurably improved the held-out score, but the
   second kind reported an honest estimate of it (22.3 against 21.3).
9. **On three seasons after the training period, the held-out-year estimates
   proved 8% to 15% optimistic.** Gradient boosting scored 21.5 on 2022 to
   2024 against the 18.7 that holding out years had promised, and 23.4 with
   the state held out as well, against 21.6. The first is just above the earlier
   interval and the second inside it.
10. **Terra's drifting orbit has not measurably changed the NDVI.** Over
    pure, stable forest the sun stood 3 to 6 degrees lower at overpass in 2022
    to 2024, and forest NDVI stayed inside its normal year-to-year range. A
    shift larger than about 0.018 would have shown. Forest NDVI also rose over
    2008 to 2021, by somewhere between a third of corn's rise and the whole of
    it, so the greening of corn in the record cannot be credited to the crop.
11. **Sentinel-2 at 20 m did not predict Iowa county yields better than MODIS
    at 250 m.** With same-season data in training, MODIS was better by about
    1.2 bushels, clearly so on random folds. With seasons held out it was ahead by 1.2 to 1.5, a lead that
    could be zero. Neither coped with 2024, a record crop above every training
    year, which MODIS underestimated by 12 and Sentinel-2 by 17.
12. **Nor did 10 m imagery with a 10 m crop mask.** In 2024, the one season
    USDA publishes the crop map at 10 m, sharpening the imagery changed county
    NDVI by 0.0000 and sharpening the mask by -0.0009. A 30 m mask already
    traces Iowa corn fields, which are far larger than 30 m. The mixed-pixel
    mechanism does show up, with a mask effect of 0.0022 in the counties with
    least corn against 0.0002 in those with most, but it is negligible
    everywhere.
13. **An 80% prediction interval covered 56% of counties in an unseen year and
    state.** Quantile gradient boosting was overconfident even on random folds
    (70%). Conformal calibration on random rows fixed the random folds (80%)
    and left the strict scheme at 66%. Calibrating on whole held-back seasons
    raised that to 74.6% [70.7, 78.5], still short, with intervals half as wide
    again as the originals.
14. **Irrigation explains part of the model's failure in Nebraska in 2012.** In
    counties reporting both, non-irrigated corn lost 62% of its yield and
    irrigated corn lost none. Within the same district, every 10 points of
    irrigated share went with 6.4 [4.6, 7.4] bushels more underestimation.
    That accounts for between a quarter and a third of the gap between western and eastern
    Nebraska.
15. **Adding each county's irrigated share cut the error in places the model had
    never seen.** With a year and a state held out it fell from 21.6 to 18.9, a
    gain of 2.7 [0.7, 4.8] with seasons and states resampled. I had predicted
    little or no gain in Nebraska there; it was 7.1 [5.4, 8.7]. Longitude in its place made things worse, so location
    alone does not explain it.
16. **On 2022 to 2024 the gain from irrigated share was smaller, and most of it came
    from South Dakota.** The error fell from 21.5 to 20.6, and from 23.4 to 21.6 with
    the state held out. Without South Dakota the falls were 0.1, which could be zero,
    and 0.6 [0.2, 1.1]. With the share in both models, boosting beat ridge in every
    scheme from 2008 to 2021 except the strictest, where the lead of 1.2 could be zero.
17. **On 2022 to 2024 a county's own history did as well as the satellite model,
    and averaging the two beat both.** History scored 20.7, the satellite 21.4
    and the average 18.8. In the 2012 drought history alone missed by 59.6 and
    the satellite by 28.1, so the satellite adds most when a season is unusual.
18. **Rain and temperature added little that can be credited to the weather.** In
    an unseen year the error went from 18.7 to 18.5, all of it from 2012 and not
    distinguishable from zero. On random folds it fell by 2.1, but weather from the
    wrong season did nearly as well (2.0), because it still labels the season.

Each is set out with its evidence below.

---

## The question

Most satellite yield models report one accuracy figure from a random split.
Neighbouring counties share weather, soil and management, so a random split puts
near-identical observations on both sides of the fold and the model is partly
recalling neighbours rather than generalising.

A user applying a model to a new season, or to a region with no training data,
is asking a different question from the one a random split answers. So every
model here is scored under seven schemes:

| Scheme | Held out | Folds |
|---|---|---|
| Random | Random fifth of rows | 5 |
| Year | One season | 14 |
| District | One agricultural statistics district (about ten counties) | 71 |
| District and neighbours | A district, with every district touching it removed from training | 71 |
| State | One state | 8 |
| Year and district | One season and one district together | 965 |
| Year and state | One season and one state together | 112 |

Every row is predicted exactly once under every scheme, and every model sees the
same folds, so differences between models are differences between models.

All of this is an end-of-season estimate. Each season's features use that year's
corn map, which USDA publishes the following February, and NDVI through October.
The in-season test below asks what is known earlier.

---

## Data

| Source | What | Period |
|---|---|---|
| USDA NASS Quick Stats | County corn grain yields, bushels per acre | 2008 to 2024 |
| USDA NASS Quick Stats, Census of Agriculture | Irrigated and total corn for grain, acres harvested by county | 2007, 2012, 2017 |
| USDA Cropland Data Layer, via the Planetary Computer | Annual corn mask, 30 m | 2008 to 2021 |
| USDA Cropland Data Layer, via Source Cooperative | Annual corn mask, 30 m | 2022 to 2024 |
| MODIS MOD13Q1 (Terra) | NDVI, 250 m, 16-day composites | 2008 to 2024 |
| NASA POWER | Daily shortwave radiation, temperature, rainfall | 2008 to 2024 |
| Sentinel-2 Level-2A, via the Planetary Computer | Red, near infrared and scene classification at 20 m, Iowa | 2017 to 2024 |
| US Census cartographic boundaries | Counties | 2023 |

2008 to 2021 is the training and cross-validation period. 2022 to 2024 is held
back entirely, for the out-of-time test. The Sentinel-2 comparison is its own
experiment, on Iowa alone, 2017 to 2024.

Nothing in `data/` is committed. Every source is public and the scripts in
`src/` rebuild it.

County NDVI is a weighted mean in which each 250 m pixel counts in proportion to
the share of it that the Cropland Data Layer marks as corn that year, using only
pixels MODIS rates as reliable. The masks change every year, so the feature is
NDVI over that year's corn, not over a fixed area.

### Two sources for the corn map

The Planetary Computer's copy of the Cropland Data Layer ends in 2021. For 2022
on, the masks come from Source Cooperative's copy of the full 2008 to 2025
record, an Icechunk Zarr store described as bit-identical to USDA's rasters.

Swapping sources was checked before it was used. 2021 was rebuilt from the new
source for all 742 counties and compared with the original masks. In 671, no
pixel differed by more than 0.01. In the other 71, a few pixels differed, 97% of them outside the county
outline, where no weight is ever applied. The cause was on the original side:
05 cut the corn map at each county's bounding box with no margin, so MODIS
pixels across that edge were averaged from a sliver. Widening the new source's
margin from 60 m to 500 m changed none of the differing pixels. The largest
share of in-county corn weight affected anywhere was 0.031%, which moves a
county's NDVI by well under 0.001. The 2008 to 2021 masks are kept as built so
published results reproduce, and the 2022 to 2024 masks use the margin.

The new store needs icechunk 2, which needs Python 3.12, so it is read from a
separate small environment (`environment-cdl.yml`). Everything else runs in the
main environment, unchanged.

### Counties that cross a satellite tile edge

MODIS arrives in square tiles, and 80 of the 742 counties extracted touch more than
one. The first extraction read each county from a single tile, the first one that
matched, and that was often the smaller side: of 1,288 county-years for these
counties, 767 were measured from less than half the county and 463 from less than a
quarter. An AI-assisted review raised the problem, and pixel counts saved by the
extraction showed how large it was.

`33_split_masks.py` and `34_split_ndvi.py` measure each side in its own tile and add
the corn-weighted sums, which is exact because tiles share one grid and no pixel is
counted twice. Where both extractions measured the same side, their NDVI differs by
0.0001 at the median and 0.004 at most. Measuring the whole county moved a
county-date's NDVI by 0.014 on average and by 0.23 at most.

Gradient boosting before and after, with everything else unchanged
(`35_split_effect.py`):

| RMSE | Every county, before | Every county, after | Split counties, before | Split counties, after |
|---|---|---|---|---|
| Random folds | 14.8 | 14.4 | 16.3 | 13.2 |
| Unseen year | 19.1 | 18.7 | 20.2 | 18.4 |
| Unseen state | 20.4 | 20.0 | 19.1 | 17.5 |
| Unseen year and state | 22.0 | 21.6 | 21.0 | 19.5 |
| Unseen year and state, with irrigated share | 19.7 | 18.9 | 20.0 | 17.2 |
| 2022 to 2024 | 21.4 | 21.2 | 21.8 | 21.1 |

None of the six main comparisons changed direction. The prediction written before
the test was that no headline error would move by more than 0.3 bushels, and that was
wrong: the largest moved by 0.8. Every result in this document has been recomputed
on the corrected data (`36_rebuild.py`), except the test of last year's corn map,
which says so where it appears.

### The missing image of August 2024

The Planetary Computer's copy of MOD13Q1 has no Terra image for the 16 days from 12
August 2024. Every other season here has that composite, and NASA's own archive has it.
Until 30 December 2026 every 2024 prediction was made without it: the value was blank
and the season totals were interpolated across the gap.

It was found while preparing the 2025 test and restored from NASA's archive
(`38_fill_2024.py`). The two archives were first compared on three summer 2024 dates in
all 742 counties: 99% of NDVI differences were below 0.0009 (`37_appeears_ndvi.py
--check`).

| 2024 only, RMSE and mean error | Before | After |
|---|---|---|
| Boosting, detrended | 17.9, -3 | 18.9, +8 |
| Boosting, raw yield | 36.3, -32 | 24.8, -19 |
| Ridge | 20.7, +1 | 20.4, +4 |
| Iowa with the year held out, MODIS | 42.2, -40 | 18.6, -12 |
| Iowa with the year held out, Sentinel-2 | 23.2, -17 | 23.2, -17 |

Two findings did not survive: that Sentinel-2 coped better with a record crop, and that
removing the yield trend made a large difference on new seasons. Results from 2008 to
2021 are not affected.

### Terra's drift, and why 2025 is missing

Terra, which carries the MODIS sensor used here, had its last orbit correction
in February 2020 and has drifted to an earlier overpass since. MOD13Q1 records
the sun's zenith angle for each pixel, which rises when the overpass is earlier.
For the late July composite over Story County, Iowa, it held between 28° and 30°
from 2008 to 2022, then rose to 32.0° in 2023 and 35.2° in 2024.

Whether that changes the NDVI was tested directly, under "Has the drift
changed the NDVI?" below. It has not, measurably.

The Planetary Computer's MOD13Q1 stops on 26 June 2025, so there is no 2025
season to test on. NASA's own archive would have it, at the cost of an
Earthdata account, for the most drifted year of all.

### Why MODIS and not Sentinel-2

The Cropland Data Layer on the Planetary Computer stops at 2021 and Sentinel-2
starts in 2017, which leaves five seasons. Yield responds to weather, weather
varies between years, and five years is too few to learn that from. 2012 also
falls outside the window, and it is the most informative season here: mean yield
across these states fell from 143 bushels per acre in 2011 to 111.

At county scale the extra resolution is averaged away over millions of pixels,
and MOD13Q1 arrives composited and cloud-screened where Sentinel-2 needs its own
cloud masking and gap filling. Whether finer imagery helps anyway is a fair
question, and it is tested directly on Iowa under "Sentinel-2 against MODIS".

---

## Models

| Model | Inputs | Fitted parameters |
|---|---|---|
| Gradient boosting (LightGBM) | 14-composite NDVI curve and 10 phenology features | Hundreds |
| Ridge regression | The same 24 features | 25 |
| Light use efficiency, `lue_1` | fAPAR from NDVI, radiation from NASA POWER | 1 |
| k × peak NDVI | Peak NDVI | 1 |
| Linear on peak NDVI | Peak NDVI | 2 |
| Trend line | Year | 2 |

Gradient boosting and ridge predict departures from a linear yield trend fitted
inside each training fold. Hyperparameters are fixed and identical across
schemes. Tuning them on random folds would favour the random scheme, so tuning
is a separate, nested experiment, reported below.

The trend line is the bar to clear. A model that cannot beat a straight line in
year has learned nothing from the satellite.

### The light use efficiency model

Monteith's framework:

```
biomass = RUE x sum(fAPAR x PAR)        over the season
grain   = HI x biomass
```

The physical constants come from the literature rather than from this data:

| Constant | Value | Source |
|---|---|---|
| Radiation use efficiency | 3.8 g dry matter per MJ absorbed PAR | Lindquist et al. 2005, irrigated maize, recommended for yield without growth limits |
| Harvest index | 0.55 | Ruiz et al. 2023, US hybrids released 1983 to 2020, 0.52 to 0.58 |
| PAR share of shortwave | 0.48 | Published ratios run from about 0.41 to 0.50 |

fAPAR follows Sellers et al. (1994): linear in the simple ratio of NDVI, scaled
between the 2nd and 98th percentiles of this dataset's NDVI. Those end members
use NDVI alone and never see a yield. The season runs from composite 4 to 12,
about 9 May to 29 September, chosen from Corn Belt phenology before any model
was run.

Three versions were fitted. `lue_0` uses the literature constants with nothing
fitted. `lue_1` adds one scalar `k`, fitted on each training fold, that absorbs
any constant bias. `lue_2` lets `k` change linearly over time; it improved on
`lue_1` by 0.01 bushels and is not discussed further.

With nothing fitted, the model predicts 207 bushels per acre against an actual
161, and correlates with yield at +0.78. Overprediction is expected, since the
radiation use efficiency is an optimum from irrigated plots. The implied biomass,
19.9 t/ha, is realistic for Corn Belt maize. Fitted on training folds, `k` stays
between 0.76 and 0.77 in all 965 folds of the year and district scheme.

---

## Results

### How much a random split flatters

Gradient boosting, detrended:

| Scheme | RMSE | 95% interval | Share of mean yield |
|---|---|---|---|
| Random | 14.4 | 13.6 to 15.3 | 9% |
| District | 16.4 | 15.4 to 17.5 | 10% |
| Year | 18.7 | 16.8 to 20.9 | 12% |
| District and neighbours | 19.3 | 17.8 to 21.1 | 12% |
| Year and district | 19.7 | 17.7 to 21.8 | 12% |
| State | 20.0 | 18.4 to 22.1 | 12% |
| Year and state | 21.6 | 19.6 to 23.8 | 13% |

The hardest scheme is 49% worse than the random one [41% to 57%].

![RMSE by holdout scheme for gradient boosting, ridge regression and the light use efficiency model](figures/schemes.png)

Much of the error under a held-out year is shared by every county in that
season. With one year held out at a time, the mean error per season runs from
18 bushels under to 13 over:

![Mean error per held-out season](figures/bias_by_year.png)

### Space against time

With only the single-district holdout, an unseen season looked clearly harder
than an unseen place: 18.7 against 16.4, a difference of 2.4 [1.3, 3.5].

That comparison was flattering the spatial side. A held-out district's
neighbours were still in training. Removing them as well cost 2.9 [2.3, 3.7].
Holding out a whole state cost 3.7 [2.8, 4.7] over the district holdout.

The earlier conclusion, that temporal leakage matters more than spatial leakage,
was an artefact of a weak spatial test. With an adequate one, the gap closes:
an unseen state (20.0) and an unseen year (18.7) are little more than a bushel
apart.

**How far that last comparison can be pushed.** Every interval above comes from
resampling the fourteen seasons, which is right for a claim about seasons and
says nothing about which eight states happened to be in the study. Repeating
each comparison with the spatial dimension resampled too, by weighting each
season-and-state cell by the product of its draw counts, and separately by a
leave-one-state-out jackknife:

| Comparison | Seasons resampled | Seasons and states | Jackknife over states |
|---|---|---|---|
| Buffered district minus plain district | +2.9 [2.3, 3.7] | +2.9 [1.7, 4.7] | +2.9 [1.2, 4.7] |
| Unseen state minus unseen district | +3.7 [2.8, 4.7] | +3.7 [1.7, 6.2] | +3.7 [1.0, 6.3] |
| Unseen year minus unseen district | +2.4 [1.3, 3.5] | +2.4 [0.8, 4.3] | +2.4 [0.8, 4.0] |
| Cost of the operational holdout | +7.1 [5.7, 8.6] | +7.1 [4.7, 9.9] | +7.1 [4.5, 9.7] |
| **Unseen state minus unseen year** | **+1.3 [0.5, 2.0]** | **+1.3 [-1.7, 4.6]** | **+1.3 [-2.6, 5.1]** |

Of eight comparisons tested this way, one verdict changes, and it is the
state-against-year ranking. With eight states it cannot be told from zero. So
the claim this section supports is that **proper spatial holdouts are much
harder than a leaking one**, not that place beats season: everything about the
leak survives spatial uncertainty, and the finer ranking does not.

Eight states is few clusters, so the wider intervals are themselves rough, and
all of them are conditional on these eight states. `25_spatial_uncertainty.py`
produces the table from the saved predictions without refitting anything.

### Flexible against linear

| Scheme | Gradient boosting | Ridge | Difference | Clear? |
|---|---|---|---|---|
| Random | 14.4 | 18.0 | -3.6 [-4.5, -2.8] | yes |
| District | 16.4 | 18.7 | -2.3 [-3.1, -1.5] | yes |
| Year | 18.7 | 19.8 | -1.0 [-1.5, -0.4] | yes |
| District and neighbours | 19.3 | 20.0 | -0.7 [-1.1, -0.1] | yes |
| State | 20.0 | 20.1 | -0.1 [-0.5, 0.4] | no |
| Year and district | 19.7 | 20.2 | -0.6 [-1.2, 0.1] | no |
| Year and state | 21.6 | 21.4 | +0.2 [-0.4, 0.9] | no |

These intervals resample seasons. With states resampled as well, two
leads no longer exclude zero: an unseen year (-1.0 [-2.1, +0.1]) and a district with
its neighbours removed (-0.7 [-2.1, +0.7]).

Gradient boosting's advantage over a linear model sits in the schemes where
neighbouring counties leak. Where they are properly excluded, it shrinks to
less than a bushel or disappears.
With these NDVI features, the extra flexibility is mostly being spent on
recognising places it has effectively already seen. Adding irrigated share
changes that; see "Does the irrigation gain last?".

### Does the physical model transfer better?

The hypothesis written before the model was run: gradient boosting wins on
random folds, and the light use efficiency model degrades less when held out,
because parameters with physical meaning should carry further.

How much worse each model gets from random folds to year and state held out:

| Model | Parameters | Random | Year and state | Bushels lost | Ratio |
|---|---|---|---|---|---|
| Gradient boosting | hundreds | 14.4 | 21.6 | +7.1 [5.8, 8.6] | 1.49 |
| Ridge | 25 | 18.0 | 21.4 | +3.3 [2.6, 4.2] | 1.18 |
| Linear on peak NDVI | 2 | 22.5 | 24.3 | +1.8 | 1.08 |
| Trend line | 2 | 32.4 | 34.1 | +1.7 | 1.05 |
| k × peak NDVI | 1 | 27.9 | 29.0 | +1.1 [0.9, 1.4] | 1.04 |
| Light use efficiency | 1 | 24.9 | 25.2 | +0.3 [0.2, 0.4] | 1.01 |

![Rise in error from random folds to year and state held out, by model](figures/degradation.png)

The light use efficiency model does degrade least, in bushels and as a ratio.
But both columns track the number of fitted parameters, and models with no
physics in them, one parameter on peak NDVI or a trend line, are nearly as
stable. Against its closest control, k × peak NDVI, the light use efficiency
model is 3.0 to 3.8 bushels better in every scheme, but none of those intervals
excludes zero.

**The ratio has a confound the bushels column does not.** A ratio of
RMSE(strict) to RMSE(random) is mechanically compressed for a model whose error
is mostly irreducible: the trend line starts at 32.4 and has little
fold-specific variance left to inflate. Parameter count and the share of error
that is variance are nearly collinear across this set of models, so both
explanations fit. The one pair that separates them is weak support for
parameter count: two parameters on peak NDVI give 1.08 against one parameter's
1.04. The bushels column carries the same ordering without the confound, which
is why it is given first.

Its stability is mostly that of a model with one parameter. It also stays less
accurate than gradient boosting everywhere, by 3.7 [1.9, 5.5] even under the
hardest scheme, and a two-parameter line on peak NDVI has lower error than it
under every scheme (not tested as a paired difference).

What the physics does buy is a calibrated scale. With nothing fitted it is
within 28% of observed yields, from published constants alone.

### 2012

Before running it, I expected the light use efficiency model to fail worst in
2012, since it sees greenness and light but not water. It didn't.

| Model, year and state held out | 2012 RMSE | Bias, relative to the model's own average |
|---|---|---|
| Light use efficiency | 30.5 [25.7, 35.6] | +10 |
| Ridge | 32.2 [28.2, 36.4] | +14 |
| Gradient boosting | 31.5 [27.7, 35.4] | +12 |
| k × peak NDVI | 53.5 [47.1, 59.8] | +40 |

These intervals resample districts within the one season, so they describe
spread across places in 2012 rather than uncertainty about droughts in general.

![Map of 2012 county errors, gradient boosting, year and state held out](figures/error_map_2012.png)

The map shows the overestimate is not uniform. Indiana, South Dakota and
Illinois are overestimated by 26 to 36 bushels on average. Nebraska west
of 99°W is the opposite: 32 counties underestimated by 60 on average.

**Irrigation explains part of that.** Much of Nebraska's corn is irrigated, and
a model trained without Nebraska has seen little of it. `28_irrigation.py` tests
the idea with the irrigated share of each county's corn from the 2007 Census of
Agriculture, chosen because the drought itself distorts the 2012 census: failed
dryland corn was never harvested for grain.

The yields alone show the mechanism, with no model involved. In the 71 Nebraska
counties reporting both:

| Bushels per acre | 2008 to 2011 | 2012 | Change |
|---|---|---|---|
| Irrigated | 185.6 | 185.7 | 0% |
| Non-irrigated | 121.8 | 46.0 | -62% |

The model's errors follow the irrigated share. This is the change in error for
every 10 points more irrigated, where negative means underestimated more:

| Comparison, 85 Nebraska counties | 2012 error | 2012 error less the county's average in other seasons |
|---|---|---|
| All counties | -9.8 [-11.7, -6.6] | -6.3 [-7.4, -3.4] |
| Within the same district | -6.4 [-7.4, -4.6] | -4.9 [-6.6, -2.1] |
| Same district, longitude held constant | -5.3 [-8.4, -2.7] | -4.7 [-7.3, -1.6] |

The second and third rows matter because Nebraska gets drier westward as
irrigation rises (r = -0.62 with longitude), so the first row could be picking
up location. The predictions for the first two rows were set down before the
data were fetched; the third row was added afterwards as a harder check. The
2012 and 2017 censuses give similar slopes. The model also underestimates
irrigated counties in ordinary seasons, by 3.5 [1.7, 5.0] per 10 points, so part
of this is a standing bias that the drought made worse.

**It does not explain all of it.** Western counties were underestimated by 58
bushels more than eastern ones and are 27 points more irrigated. At the
within-district slope that accounts for 29% of the gap, and at the slope across
all counties 45%. The rest is unexplained. Nebraska has only eight districts to
resample, so these intervals are rough, and this is a comparison between
counties, not an experiment.

The light use efficiency model and both statistical models are indistinguishable
here, and all of them overpredict the drought. The trend line alone overpredicts
2012 by about 49, so the satellite models recover roughly two thirds to four
fifths of the loss. The remainder is consistent with stress around silking
cutting yield before the canopy shows it.

The useful contrast is with k × peak NDVI, a model with the same single
parameter. It is 23 bushels worse in 2012, against 3 to 4 worse across all
years. 2012 had the most radiation of any season here (1,545 MJ/m² against a
typical 1,400, under clear skies) and the lowest fAPAR (0.25 against about
0.38). Absorbed light fell by a quarter.

**What made the difference.** A ladder of one-parameter models, each of the
form yield = k × something and each adding one ingredient to the one below,
separates the pieces. 2012, year and state held out:

| Rung | 2012 RMSE | Step from the rung below |
|---|---|---|
| k × peak NDVI | 53.5 | |
| k × NDVI summed over the season | 56.9 | +3.4 [1.3, 5.3] |
| k × NDVI rescaled to remove the bare-soil baseline, summed | 51.7 | -5.2 [-6.9, -3.5] |
| k × fAPAR summed (adds the simple-ratio stretch) | 30.6 | -21.2 [-29.7, -12.1] |
| k × fAPAR × PAR summed (adds sunlight; the light use efficiency model) | 30.5 | -0.1 [-2.4, 2.4] |

Summing over the season on its own made 2012 worse. Removing the bare-soil
baseline helped a little. Sunlight added nothing in 2012, and about a bushel
across all years. Most of the gain came from one step: the simple ratio
(1 + NDVI)/(1 - NDVI) that fAPAR is built on. NDVI saturates over dense
canopy, so a drought that thins the canopy moves it only a little near the top
of its range. The simple ratio stretches that range back out: NDVI falling from
0.85 to 0.75 is a 12% drop, while fAPAR roughly halves. The light use efficiency
model survived 2012 because it undoes NDVI's saturation, not because of its
light budget.

The 2012 comparison is one season. It shows the light use efficiency model can
cope with a drought, not that it generally copes better.

### What is known before harvest

Gradient boosting refitted using only NDVI up to each cutoff:

| Known by | Year held out | Year and state held out |
|---|---|---|
| Late June (composite 6) | 31.2 | 33.1 |
| Late July (composite 8) | 22.8 | 24.9 |
| Late August (composite 10) | 19.4 | 22.0 |
| Full season | 18.9 | 21.5 |
| Trend line, for comparison | 33.3 | 34.1 |

![Error by in-season cutoff](figures/in_season.png)

By late June the model is barely better than the trend line. By late July it has
about three quarters of its full-season skill and by late August nearly all of
it.

**With the corn map a forecaster would actually have.** Those cutoffs weight the
NDVI with that year's corn map, which USDA publishes the following February. In
July a forecaster has last year's, and in a corn and soybean rotation many of
last year's corn fields are this year's soybeans. The NDVI extraction was rerun
for 2009 to 2021 weighting each year with the previous year's map, and the same
in-season models refitted on identical rows. Last year's map makes June NDVI
0.06 lower (soybeans green up later than corn), leaves midsummer unchanged, and
makes late-season NDVI 0.02 higher (soybeans stay green after corn dries down).
This test uses the first extraction, which read each county from one MODIS tile,
for both maps, because the previous-year masks were only made that way. Its scores
are therefore a little higher than those above. With a year and a state held out:

| Known by | This year's map | Last year's map | Cost |
|---|---|---|---|
| Late June | 33.8 | 34.1 | +0.3 [-0.9, 1.3] |
| Late July | 25.9 | 28.0 | +2.1 [0.2, 4.2] |
| Late August | 23.2 | 25.7 | +2.5 [0.8, 4.8] |
| Full season | 22.8 | 25.4 | +2.6 [0.7, 5.0] |

A realistic forecast loses 2 to 3 bushels from late July on, about a tenth of
its error. Holding a year out alone gives 2.8 to 3.1. Late June loses nothing,
having almost no skill to lose.

**The light use efficiency model in season.** Cut off early, it sums only the
light absorbed so far, and scored 95 at the end of June. Adding the light still
to come makes it a fair in-season model: each remaining composite is filled
with the county's own average fAPAR and sunlight from the training years,
recomputed inside every fold. With a year and a state held out:

| Known by | Light so far only | Plus the average rest of season | Plus the rest scaled by the season so far | Gradient boosting |
|---|---|---|---|---|
| Late June | 94.8 | 38.8 | 85.6 | 33.1 |
| Late July | 45.3 | 31.5 | 43.9 | 24.9 |
| Late August | 28.9 | 26.1 | 28.5 | 22.0 |
| Full season | 25.2 | 25.2 | 25.2 | 21.5 |

Filling the rest of the season with the county's average removes the collapse,
but the model is still no better than the trend line (34.1) until late July and
trails gradient boosting at every cutoff. Scaling the rest of the season by how
this season's canopy compares so far makes it worse: early fAPAR mostly
reflects planting date and green-up timing, which say little about how large
the canopy will get. Holding a year out alone gives the same pattern.

### What the model uses

Shuffling groups of correlated features together on the held-out year, and
measuring the rise in RMSE:

| Feature group | RMSE rise |
|---|---|
| NDVI curve, composites 6 to 10 (about 10 June to 28 August) | 12.3 |
| NDVI curve, composites 1 to 5 (late March to early June) | 4.7 |
| Canopy size summaries (peak, mean, integral, amplitude) | 1.5 |
| NDVI curve, composites 11 to 14 | 0.3 |
| Green-up and senescence rates | 0.0 |
| Timing (peak date, start, end) | -0.1 |

Midsummer greenness, through silking and grain fill, carries information nothing
else replaces. The canopy size summaries score low because the curve already
holds what they summarise, which is a property of permutation importance: it
measures what a group adds, not what it contains. The early season matters more
than expected and is not yet explained; planting date, cover crops and other
crops in mixed pixels are all candidates.

### Tuning

Three versions of gradient boosting, scored on the same outer folds:

- **Fixed:** the settings used everywhere else.
- **Tuned on random inner folds:** random search over 16 settings, each judged
  on random folds of the training rows. The usual way.
- **Tuned on held-out inner folds:** the same 16 settings, each judged on inner
  folds that hold out a block of years and a block of states together, copying
  the outer test.

The tuning is nested: inside each outer fold the search sees only that fold's
training rows, and the chosen setting is scored once on outer test rows that
played no part in choosing it. The held-out outer test here deals years into
four interleaved blocks and holds out one state within one block, 32 folds in
all. It is a coarser version of the year and state scheme above, which at 112
folds would have needed about 25,000 fits.

| Outer test | Fixed | Tuned, random inner | Tuned, held-out inner |
|---|---|---|---|
| Random folds | 14.5 | 14.0 | 16.2 |
| Year and state held out | 21.4 | 21.5 | 21.3 |

Paired against fixed: tuning on random inner folds improved the random score
by 0.5 [0.3, 0.6] and changed the held-out score by +0.1 [-0.1, 0.4], nothing
measurable. Tuning on held-out inner folds made the random score worse by 1.7
[1.4, 2.0] and changed the held-out score by -0.1 [-0.4, 0.2], also nothing
measurable. An earlier version of this section, on data that measured some counties
from one side of a tile edge, reported a gain of 0.6 here. It did not survive the
correction.

What each chose explains it. Tuned on random inner folds, the search picked the
same setting in all 37 outer folds: 127 leaves with a minimum of 5 rows per
leaf, the largest and finest trees the search space allowed. Tuned on held-out inner folds, the median choice was 7
leaves with a slower learning rate. Random inner folds reward trees fine enough
to recognise individual neighbourhoods.

The larger problem is the estimate that tuning reports:

![What tuning expected against what it got](figures/tuning.png)

Tuned the usual way, the inner folds put the error at 14.0. On a held-out year
and state it was 21.5, 53% higher. Tuned on held-out inner folds, the inner
estimate was 22.3 against an actual 21.3, slightly pessimistic, which is the
safer direction to be wrong in.

Tuning properly did not lower the error measurably. The case for doing it is
the number reported at the end, which is only trustworthy if the inner folds ask the same question as the
outer ones.

### Detrending

Yields rise 2.9 bushels per acre per year across this period. Removing a fitted
trend before modelling changed RMSE by 0.1 to 0.5 bushels depending on the scheme,
with every interval spanning zero. The trend alone explains about 11% of the
variance, since most variation is between counties rather than years.

An earlier draft added that corn NDVI rises over the period (season APAR from
about 480 MJ/m² in 2008 to 560 to 580 from 2016 on), so NDVI already carries
the trend. The forest test below undercuts that: forest NDVI rose over the same
years, by somewhere between a third of corn's rise and the whole of it, so the
rise cannot be credited to the crop.

Either way, that conclusion holds only inside the record. The next section shows
it reversing once the model has to predict beyond it.

### Seasons the model never saw

Every model was trained on 2008 to 2021 and asked to predict 2022 to 2024, which
it had never seen. Two schemes: every county, and each state predicted by
models trained on the other seven. NASS published fewer county estimates each
year (613, 570 and 487 county-years), so later years rest on fewer counties.

Three test seasons are too few to resample, so the intervals below resample
districts within each season. They describe spread across places, not
uncertainty about future seasons in general.

| Model | Every county | State held out | Mean error, every county |
|---|---|---|---|
| Gradient boosting, raw yield | 21.0 [19.7, 22.3] | 24.0 [22.1, 25.9] | -11.1 |
| Gradient boosting, detrended | 21.5 [19.6, 23.5] | 23.4 [21.2, 25.8] | +12.1 |
| Ridge regression | 22.8 [20.8, 24.9] | 24.2 [21.9, 26.5] | +11.3 |
| Linear on peak NDVI | 25.3 [23.0, 27.8] | 27.0 [24.0, 30.4] | -13.4 |
| Light use efficiency | 26.0 [23.6, 28.5] | 26.2 [23.8, 28.7] | -6.9 |
| k × peak NDVI | 30.8 [29.0, 32.7] | 31.6 [29.7, 33.6] | -16.6 |
| Trend line | 32.0 [29.1, 35.0] | 33.3 [30.4, 36.4] | +4.6 |

**The earlier estimates mostly held.** Holding out years inside the record put
gradient boosting at 18.7 [16.8, 20.9]; on the future it scored 21.5, just above
that interval. Holding out a year and a state put it at 21.6 [19.6, 23.8]; on
the future with the state held out it scored 23.4, inside the interval. The held-out-year scores were 8% to 15% optimistic, a much smaller gap than the one
between random folds and either.

**That is not an artefact of a changing county population.** NASS published 613,
570 and 487 county estimates across the three test seasons, withholding where
too few farms report, which is not random with respect to county size or yield.
Only 410 counties appear in all three, and they average about three bushels
higher than the full set, so the attrition is selective. Repeating the whole
test on those 410 alone (`15_out_of_time.py --common-counties`), the per-season
bias barely moves (state held out):

| Season | Bias, all counties | Bias, the common 410 |
|---|---|---|
| 2022 | +13.0 | +11.9 |
| 2023 | +14.4 | +14.4 |
| 2024 | +6.9 | +6.1 |

Errors are slightly lower throughout on the common set, and the held-out-year
estimates look better rather than worse: 10% and 4% optimistic instead of
15% and 8%. The comparisons below hold on a constant
population as well.

**Detrending changes the direction of the error more than its size.** On these three
seasons the detrended model and the raw one cannot be told apart: +0.5 [-1.6, +2.6]
for every county and -0.6 [-2.9, +1.7] with the state held out. They fail in opposite
directions. The raw model underestimated by 11 bushels on average and by more each
year (7, 9 and 19), and the detrended one overestimated by 12:

![Mean error per test season, detrended against raw](figures/future_bias.png)

An earlier version said the raw model was 4.2 bushels worse. That came from the missing
August 2024 image, described under "Data". The growing underestimate is the pattern to
expect from a model that cannot follow a rising trend, but three seasons do not show
which choice will be better further ahead.

A tree predicts the average of training yields that fell in a leaf, so it can
never predict above the highest yields it saw. The detrended model predicts
departures from a trend line and lets the line carry the level forward. Every
model without a trend term underestimates the future (light use efficiency by
7, the peak NDVI models by 13 to 17). Peak NDVI in 2022 to 2024 (0.852 to
0.862) was no higher than in 2019 to 2021 (0.857) while yields kept rising, so
the canopy alone did not carry the rise forward.

**The trend line overshot.** Extended from 2008 to 2021, it put 2022 to 2024 at
183, 186 and 189; the counties NASS reported came in at 177, 182 and 185. The
detrended gradient boosting model overestimated 2022 and 2023 by about 14, more
than the trend line did, and 2024 by 8. Why they
ran high is not established.

**No sign of the drift in the errors.** The sun zenith angle at Story County
jumped from 29° in 2022 to 32° in 2023, and the detrended model's bias barely
moved (+13.8 to +14.1). 2024, the most drifted year, had its lowest error
(18.9). Weather differs between seasons too, so errors alone cannot settle it.
The direct test is the next section.

### Has the drift changed the NDVI?

Corn cannot answer this, because the crop changes every year. Forest mostly
does not. So the test follows NDVI over forest that stayed forest:

- **Pixels.** 250 m pixels at least 90% forest in both the 2008 and 2021
  Cropland Data Layer, judged at 30 m before averaging (classes 63 and 141 to
  143). Requiring both years removed 16.9% of the pure forest pixels: stands
  cleared in between, and pixels the two maps simply classify differently.
- **Counties.** The 80 with the most such pixels: 41 in Missouri, 20 in Ohio,
  9 in Indiana, 5 in Minnesota, 3 in South Dakota and 2 in Illinois.
- **Measure.** Mean NDVI of reliable pixels in the two midsummer composites
  (about 12 July to 12 August), as an anomaly from each county's 2008 to 2021
  mean, averaged across counties for each year.

![Forest NDVI anomaly and sun zenith at overpass by year](figures/drift_forest.png)

Over these forests the sun zenith angle at overpass averaged 25.5° from 2008
to 2021, never above 26.6°. It was 28.5° in 2022, 29.6° in 2023 and 31.6° in
2024. Forest NDVI in those years was 0.7, 0.5 and 0.3 standard deviations from
the 2008 to 2021 mean, the first two below and the last above, all well inside
the normal range. The one year that falls outside it is 2012, the drought. In
these forests the weather moves NDVI more than the overpass change has.

The test has limits. Forest NDVI varies by about ±0.018 (two standard
deviations) from year to year, so a shift smaller than that would not show.
In a pooled linear fit, 0.01 of peak NDVI is worth about 5 bushels of corn, so
a drift effect of a few bushels cannot be ruled out. Forest and crop canopies
also differ in structure, and a drift effect on one need not equal the effect
on the other.

**The forest greened too.** Over 2008 to 2021 forest NDVI rose 0.0013 a year
[0.0006, 0.0025], against 0.0023 [0.0011, 0.0050] for corn peak NDVI, both with
intervals from resampling years. The difference is 0.0011 [-0.0002, 0.0026],
from one year resample used for both series, since the two move together from
year to year (correlation 0.88). The figures are in
`results/drift_trend_comparison.csv`.

That interval does not show the two trends are equal. It allows the forest
trend to account for anywhere between **a third of corn's rise and the whole
of it**: corn could be greening at three times the forest rate and these
fourteen seasons would not separate it. What can be said is narrower, and is the part that matters here:
the greening of corn in the satellite record cannot be credited to the crop,
because land that was not farmed greened too. A first version of this test used forest from the 2021 map alone and gave
nearly identical results: the same forest trend to within 0.0001 a year, and
the same 2022 to 2024 z-scores to within 0.03.

**Flexible against linear, again.** With every county predicted, gradient
boosting beat ridge by 1.4 [0.5, 2.2]. With each state held out, the two were
indistinguishable (0.8 [-0.3, 1.9]), as they were with a state held out inside the
record.

**The light use efficiency model's edge over its control became measurable.**
Inside the record it was 3.0 to 3.8 bushels better than k × peak NDVI and never
clearly so. On the future it was 4.8 [1.7, 8.0] better with every county and
5.4 [2.2, 8.6] with the state held out. Integrating absorbed light over the
season held up beyond the record better than the single peak did. It still
trails gradient boosting by 4.5 [1.5, 7.6] with every county. With the state held out
the 2.9 bushel gap could be zero.

### Sentinel-2 against MODIS

> Holding everything else constant, does a Sentinel-2 feature set predict county
> corn yield better than a MODIS one?

The case for yes is that small pixels are mostly pure. In Story County, 43% of
20 m Sentinel-2 pixels are at least 90% corn; almost no 250 m MODIS pixel is.
The case for no is that a county average removes most of what the finer grid
resolves, and cloud-limited revisits give a noisier time series than MODIS
composites.

**Design.** All 99 Iowa counties, 2017 to 2024. Sentinel-2 Level-2A red and near
infrared were read at 20 m from their overviews, with the scene classification
layer for clouds. Each 20 m pixel was weighted by its corn fraction from the
same 30 m corn map, on the same 16-day windows as MOD13Q1. In each window the
clearest date was used, falling back to the next date when less than 30% of the
county's corn was clear. Both sensors then went through the same feature
function, so each model saw 24 features with identical names and meanings, on
the same 687 county-years and the same folds. A county-year was kept only if
Sentinel-2 had at least 8 usable windows: this dropped 22 of 95 in 2017, when
only Sentinel-2A was flying for part of the season, 3 in 2019 and none
otherwise. The extraction took about four and a half days at 20 m. A measured transfer rate
of about 0.8 million pixels a second, whatever way the files were read, made
10 m impractical.

**The two sensors agree, except at the peak.** Across county-years the two NDVI
curves correlate at 0.67 to 0.85 in spring and autumn, about 0.55 either side of
the peak, and only 0.21 in mid July, when both are near saturation and the real
differences between counties are smallest. Sentinel-2 reads about 0.07 lower on average because it is one
day, where MOD13Q1 keeps the greenest pixel of sixteen. During drydown the gap
grows with how late in the window the date falls: in mid to late September it
is 0.03 for dates in the first five days and 0.14 for dates in the last six.

**Results**, gradient boosting, root mean squared error:

| Scheme | MODIS | Sentinel-2 | Sentinel-2 minus MODIS |
|---|---|---|---|
| Random folds | 10.2 | 11.4 | +1.2 [0.2, 2.2] |
| District held out | 12.1 | 13.3 | +1.2 [-0.4, 2.5] |
| Year held out | 17.2 | 18.5 | +1.2 [-0.5, 2.9] |
| Year and district held out | 17.4 | 18.9 | +1.5 [-0.2, 3.0] |

Intervals resample the eight seasons, paired between the sensors. Ridge
regression agreed when seasons were shared, with Sentinel-2 worse by 1.4 to
2.0, and put the two within 0.6 when they were held out. A one-feature line on
peak NDVI was clearly worse with Sentinel-2 under every scheme (by 2.1 to 2.5),
since one day's peak is noisier than the best of sixteen.

**No season favours Sentinel-2 clearly:**

![Error by held-out season, MODIS against Sentinel-2](figures/s2_by_year.png)

2024 was a record Iowa crop, 211 bushels per acre in these counties against a highest
training year of 200.5. Trained on the other seven years, the MODIS model
underestimated it by 12 and the Sentinel-2 model by 17. Leaving 2024 out, Sentinel-2
minus MODIS is +0.7 [-1.0, 2.5] with the year held out and +0.9 [-0.8, 2.3] with the year
and district held out.

**A withdrawn finding.** Earlier versions said MODIS had missed 2024 by 40 bushels and
that Sentinel-2 coped better with a record crop. The MODIS data for that year lacked
its 12 August image, near the peak of the season. With the image restored the
difference disappears, and slightly reverses.

**The mechanism test leans the predicted way, without settling it.** If pixel
purity is what helps, Sentinel-2 should do relatively better where corn is
scarce and MODIS pixels are most mixed. With the year and district held out,
Sentinel-2 minus MODIS was -0.5 [-3.5, 2.7] in the third of counties with least corn,
+2.5 [-0.2, 5.1] in the middle third and +3.0 [0.3, 6.0] in the third with most. That is
the ordering the hypothesis predicts. Sentinel-2 is clearly worse where corn is most
common, and not clearly better anywhere.

**What this answers.** At county scale, with a 30 m corn map, 20 m pixels did
not buy better yield prediction than 250 m MODIS composites. The pixel purity advantage is real but small once averaged over a
county, and MODIS's 16-day compositing gives it a cleaner time series than one
clear day per window.

### Would 10 metres, and a 10 metre crop mask, have done better?

The comparison above held the crop mask at 30 m, because that is all the
Cropland Data Layer offered until 2024. From 2024 USDA publishes it at 10 m,
so one season allows the imagery and the mask to be sharpened separately.
Twenty Iowa counties spanning the state's corn-share range, 2024, all fourteen
windows, on the dates and scenes the 20 m run already used:

| Step | Change in county NDVI | Largest |
|---|---|---|
| Finer imagery, 20 m to 10 m, mask held at 30 m | -0.0000 (sd 0.0025) | 0.017 |
| Finer mask, 30 m to 10 m, imagery held at 10 m | -0.0009 (sd 0.0038) | 0.014 |

**Neither step changes the signal.** This was predicted before the run, from a
ceiling visible in one county: with the 30 m map, pixels at least 90% corn rise
only from 39.7% at 20 m to 40.9% at 10 m, against 42.1% set by how much of the
county is corn at all. Across the twenty counties the 10 m map does not raise
purity either; it lowers it slightly, 34.8% to 34.4%, because a 10 m mask in
the Cropland Data Layer's projection does not align with a 10 m Sentinel-2
pixel, so resampling mixes at every boundary rather than only at field edges.
Iowa corn fields are far larger than 30 m, and a 30 m map already traces them.

**The mixed-pixel mechanism is real, and the magnitude is not.** The mask
matters most where corn is scarce, exactly as the purity argument predicts.
Across counties the size of the mask effect correlates with corn share at
-0.89:

| Counties by corn share | Mean corn share | Size of the mask effect on NDVI |
|---|---|---|
| Least corn | 0.22 | 0.0022 |
| Middle | 0.38 | 0.0007 |
| Most corn | 0.47 | 0.0002 |

**In bushels, the prediction was half right.** Fifteen counties in one season
cannot score two feature sets against yields, so each feature set was instead
put through the same model, trained on 20 m Sentinel-2 from 2017 to 2023, to
see how far its predictions move. Finer imagery moved them by 0.1 bushels on
average. The finer mask moved them by 1.2, with one county moving 7.8, far more
than an NDVI shift of 0.0009 suggests. The sign gives it away: NDVI falls
slightly under the 10 m mask while predictions rise, so this is a gradient
boosting model crossing split thresholds rather than responding to a signal.
A tree is a step function, and tiny feature perturbations can move it
discontinuously. That is a caution about the model, not evidence for the mask.

**What this adds.** The one part of the resolution argument the 20 m comparison
could not test now has an answer: a 30 m crop mask is already enough at county
scale, and a 10 m one changes neither the signal nor, in any systematic way,
the prediction. The limits are that this is one season and twenty counties,
Iowa fields are unusually large and regular, and the compositing difference
with MODIS is untouched.

### How honest are the prediction intervals?

A yield forecast is more useful with a range attached, so
`26_prediction_intervals.py` fits gradient boosting to the 10th and 90th
percentiles, which should bracket 80% of held-out counties.
`27_conformal_intervals.py` then applies conformalised quantile regression
(Romano et al. 2019): hold back part of the training data, measure how far the
truth falls outside the interval there, and widen by that amount. It was run
with two kinds of held-back data, a random quarter of the training rows and
three whole training seasons.

Share of held-out counties inside a nominal 80% interval:

| Held out | Raw quantiles | Calibrated on random rows | Calibrated on whole seasons |
|---|---|---|---|
| Random folds | 69.5% [67.2, 71.7] | 80.0% [78.2, 81.8] | 87.1% [85.1, 88.9] |
| Unseen year | 61.0% [55.7, 65.9] | 71.7% [66.3, 76.6] | 80.2% [74.1, 85.2] |
| Unseen state | 60.5% [57.9, 63.2] | 71.2% [68.9, 73.9] | 79.4% [76.5, 82.3] |
| Unseen year and state | 55.9% [51.0, 60.2] | 66.3% [61.9, 70.7] | 74.6% [70.7, 78.5] |

Mean width, in bushels:

| Held out | Raw quantiles | Calibrated on random rows | Calibrated on whole seasons |
|---|---|---|---|
| Random folds | 31.1 | 38.2 | 45.3 |
| Unseen year | 32.4 | 39.3 | 49.4 |
| Unseen state | 30.4 | 37.5 | 48.3 |
| Unseen year and state | 31.4 | 38.2 | 47.9 |

**The conformal guarantee held where its assumption did.** It requires the
calibration and test rows to be exchangeable. Random folds satisfy that, and
random calibration landed on 80.0%. An unseen year or state does not, and the
same method fell 8 to 14 points short. A random split therefore flatters the
uncertainty as well as the error: judged on random folds alone, these intervals
would have looked correctly calibrated.

**Calibrating on whole seasons recovered most of the gap.** It gained 8.3 points
[7.0, 10.0] over random calibration with a year and a state held out. This was
predicted before the run, as was the remaining shortfall. One result was not:
coverage of an unseen state also reached about 80%, although the calibration
seasons contain nothing from that state. Season calibration widens every
interval, to the point of covering too much on random folds (87%), so reaching
80% for an unseen state may owe more to that extra width than to having measured
the right thing.

**An average hides the hard cases.** With whole-season calibration and a year
and a state held out, coverage ran from 64% in 2009 and 2020 and 67% in 2012
to 86% in 2013, and from 60% in Nebraska to 93% in Ohio. The model did widen its
interval for 2012, to 66 bushels, and still missed a third of counties.

Nebraska's low coverage follows irrigation. Splitting its counties into thirds
by irrigated share:

| Nebraska counties | Mean irrigated share | Covered, 2012 | Covered, other seasons |
|---|---|---|---|
| Least irrigated | 25% | 70% | 81% |
| Middle | 69% | 48% | 60% |
| Most irrigated | 90% | 15% | 41% |

In the most irrigated third nearly every miss was a yield above the interval.
Irrigated share is not among the features of the model tested here. The next
section adds it.

**On 2022 to 2024** the same intervals, fitted on 2008 to 2021, covered 53% raw,
64% calibrated on random rows and 70% calibrated on whole seasons. The last two are
averages over ten calibration draws, and with whole seasons the draws ran from 63%
to 79%. The misses are one-sided: 28% of yields fell below the interval and 2%
above, because the model overestimated these seasons by 12 bushels.

### Telling the model about irrigation

`29_irrigation_feature.py` gives gradient boosting one extra number per county,
the irrigated share of its corn from the 2007 census (2012 or 2017 where 2007
was withheld). Two controls run beside it: the same shares dealt out to the
wrong counties, which shows what adding any column does, and longitude, which
shows what knowing a county's location does.

Change in RMSE against the model without the extra column, negative is better:

| Held out | RMSE without | Irrigated share | Shuffled shares | Longitude |
|---|---|---|---|---|
| Random folds | 14.4 | -1.3 [-1.9, -0.8] | -0.0 | -1.3 [-1.5, -1.0] |
| Unseen year | 18.7 | -1.7 [-2.8, -0.9] | -0.2 | -0.8 [-1.0, -0.5] |
| District and neighbours | 19.3 | -2.8 [-4.2, -1.8] | +0.0 | +0.0 [-0.2, +0.2] |
| Unseen state | 20.0 | -3.0 [-4.4, -2.1] | -0.0 | +0.5 [+0.2, +0.7] |
| Unseen year and state | 21.6 | -2.7 [-3.6, -2.0] | -0.1 | +0.6 [+0.2, +1.0] |

**A random split could not tell the two apart.** On random folds
longitude looks as good as irrigation. In an unseen state longitude makes the
model worse and irrigation gives its largest gain.

**One prediction was wrong.** Only 21 counties outside Nebraska are more than 30%
irrigated, so I expected the model to learn too little from them to help in
Nebraska when the state was held out. Its error there fell by 9.2 [6.6, 12.3]
with the state held out, and by 7.1 [5.4, 8.7] with the year held out as well.

**The gain is not only Nebraska or only 2012.** With a year and a state held out,
the error fell in all 14 seasons, and leaving out 2012 it fell from 20.5 to 18.3.
South Dakota gained nearly as much as Nebraska (27.0 to 19.9), and Iowa gained
little. Without the share, the model overestimated South Dakota by 16 bushels
and underestimated Nebraska by 15; with it, by 7 and 8. One reading is that the
model had been averaging irrigated and dryland corn that look alike from above,
and the share lets it tell them apart. That was not tested directly.

**What it does not fix.** Western Nebraska in 2012 was still underestimated by 49
bushels with a year and a state held out, against 60 before. The gap between
random folds and the strict scheme also remains: 13.2 against 18.9.

The intervals in the table above resample seasons only. With the eight states
resampled as well they widen, and boosting's gain still excludes zero everywhere.
Ridge's does not under any scheme:

| Held out | Gain for boosting | Gain for ridge |
|---|---|---|
| Random folds | -1.3 [-2.6, -0.4] | -0.8 [-1.9, +0.1] |
| Unseen year | -1.7 [-3.1, -0.6] | -0.8 [-1.9, +0.2] |
| District and neighbours | -2.8 [-6.2, -0.5] | -0.7 [-1.7, +0.3] |
| Unseen state | -3.0 [-6.1, -0.6] | -1.4 [-3.3, +0.1] |
| Unseen year and state | -2.7 [-4.8, -0.7] | -1.3 [-2.8, +0.2] |

Shuffled shares moved the error by up to 0.3 bushels, sometimes with an interval
that excluded zero, so differences of that size should not be read as real. The
breakdown by state and season was added after seeing the main result. Outside
this section and the next, every result in this document uses the model without
irrigated share.

### Does the irrigation gain last?

`30_irrigation_future.py` puts the same column through the out-of-time test, and
gives it to ridge regression as well.

| RMSE, 2022 to 2024 | Without share | With share | Change |
|---|---|---|---|
| Boosting, every county | 21.5 | 20.6 | -0.8 [-1.5, -0.2] |
| Boosting, state held out | 23.4 | 21.6 | -1.8 [-2.7, -0.9] |
| Ridge, every county | 22.8 | 22.6 | -0.2 [-0.7, +0.3] |
| Ridge, state held out | 24.2 | 23.6 | -0.6 [-1.2, +0.2] |

These intervals resample districts within the three seasons, so they do not
describe uncertainty about future seasons. The 410 counties published in all
three seasons give nearly the same changes for boosting, -0.9 and -1.7.

**South Dakota carries most of it.** Its error fell from 36.0 to 29.7, and from 44.3 to
35.1 when it was held out. Leaving it out of the scoring, the change is -0.1 [-0.4,
+0.3] for every county and -0.6 [-1.1, -0.2] with the state held out. Across every
county the gain was mostly in 2022 (22.5 to 20.5); 2023 and 2024 moved by 0.3 or less.
Inside the record the gain was spread across all 14 seasons. South Dakota is mostly
dryland, and the model had been overestimating it.

**It does not fix the overestimates.** With the share, 2022, 2023 and 2024 were still
overestimated by 13, 15 and 8 bushels.

**Boosting against ridge changes, but less firmly than first reported.** With the
share in both models, 2008 to 2021, resampling seasons and states:

| Held out | Boosting with share | Ridge with share | Difference | Without the share |
|---|---|---|---|---|
| Random folds | 13.2 | 17.3 | -4.1 [-5.6, -2.8] | -3.6 [-5.1, -2.3] |
| Unseen year | 17.0 | 19.0 | -1.9 [-3.0, -0.9] | -1.0 [-2.1, +0.1] |
| District and neighbours | 16.5 | 19.3 | -2.8 [-5.1, -0.9] | -0.7 [-2.1, +0.7] |
| Unseen state | 17.0 | 18.8 | -1.8 [-3.2, -0.2] | -0.1 [-2.1, +1.8] |
| Unseen year and state | 18.9 | 20.1 | -1.2 [-2.5, +0.2] | +0.2 [-1.5, +1.9] |

Boosting leads clearly in the first four schemes. With a year and a state held out
the lead could be zero. An earlier version of
this section resampled seasons only and claimed a lead in every scheme.

This was predicted, on the reasoning that ridge can only add a fixed amount per
point of irrigation while trees can read the same NDVI differently in irrigated
and dryland counties. The result fits that but does not prove it, and a ridge
model given interaction terms was not tried. The overall lead also hides states
where ridge is better: on 2022 to 2024 with the state held out, ridge had the
lower error in Iowa, Illinois, Indiana and Ohio, where little corn is irrigated.

The brackets resample 14 seasons, which is few, and they do not carry the
uncertainty from having only eight states. The calibration seasons were drawn
once per fold, so a different draw would move these figures somewhat.

### What does the satellite add to a county's history?

An AI-assisted review of this project pointed out that its models had only been
compared with a trend line, which gives every county the same yield.
`31_county_history.py` adds a fairer rival with no satellite data: the trend plus
each county's own average distance from it over the training years. The reviewer
had already estimated the result, so none of this was predicted in advance.

| RMSE | County history | Satellite | Satellite and irrigation | Average of history and satellite |
|---|---|---|---|---|
| 2022 to 2024 | 20.7 | 21.4 | 20.6 | 18.8 |
| Random folds | 24.8 | 14.4 | 13.1 | 16.9 |
| Year held out | 25.1 | 18.7 | 17.0 | 19.6 |
| Year held out, without 2012 | 19.8 | 17.8 | 16.6 | 16.8 |
| 2012 only | 59.6 | 28.1 | 21.8 | 40.6 |

**On 2022 to 2024 the satellite model did not beat county history.** The
difference is +0.7 [-1.7, +3.0]. Their plain average was better than either, by 2.6
[1.2, 3.9] against the satellite model and 1.9 [0.4, 3.0] against history. These
intervals resample the eight states and say nothing about other seasons. History was
better in Illinois, Indiana, Missouri and South Dakota, the satellite model in
Nebraska and Ohio, and they were within a bushel in Iowa and Minnesota.

**The satellite matters most when a season is unusual.** In 2012 history
overestimated by 48 bushels, because nothing in a county's past says a drought is
under way. The satellite model more than halved that error, and averaging history back in
made it worse by 12.5 [5.0, 18.6]. The best mix therefore depends on the season,
and choosing the weights was not tried.

**Where a state or district is held out there is no history to use,** so this
comparison does not apply to the scores for unseen places.

**Forward only.** Holding out one year still trains on the years after it, which a
forecaster would not have. Trained only on earlier years, 2014 to 2021:

| RMSE | All eight seasons | Without 2014 |
|---|---|---|
| Satellite, one year held out | 17.5 | 17.4 |
| Satellite, earlier years only | 19.8 | 18.3 |
| County history, earlier years only | 25.6 | 20.5 |
| Average, earlier years only | 20.7 | 17.1 |

Much of the gap comes from 2014, whose model had six training seasons, one of them
2012. The held-out-year scores elsewhere in this document are optimistic for a real
forecast by 1 to 2.3 bushels on this evidence.

### 2025, by rules fixed in advance

[PREDICTION_2026.md](PREDICTION_2026.md) fixed a model, a corn map, a range and a scoring
rule before anything was run on 2025. The published number is the average of county
history and boosting with irrigated share, trained on 2008 to 2024 and using the 2024
corn map. On the 461 counties with a published 2025 yield its error was 14.7 bushels,
against 15.8 for county history alone. The gap, -1.1 [-2.9, +0.6] with states resampled,
includes zero, so by the rule it is a tie. The full table is in that file.

**The satellite model ran high again.** Boosting alone scored 20.4 and overestimated by
9.9 bushels. With the 2025 corn map, the way every other season here is scored, it
overestimated by 17.6 and scored 23.8. It also overestimated
2022, 2023 and 2024, by 14, 14 and 8 bushels, when trained on 2008 to 2021. The averaging limits the damage and
does not remove the cause, which is not established. Terra's drift, a yield trend
extended too far and seasons unlike the training years are all candidates.

**The older corn map scored better this time, which should not be expected again.** It
lowered mean NDVI in June by about 0.06, and the predictions came out lower in a season
when they were too high.

### Does weather help?

`32_weather.py` adds six numbers per county and season: mean daily maximum
temperature and total rain during growth (9 May to 11 July), silking (12 July to 12
August) and grain filling (13 August to 29 September). The windows were fixed before
any model was fitted. The control gives every county its own weather from a
different season, with one swap of seasons for all counties.

| RMSE | Satellite | With weather | With the wrong season's weather | Weather alone |
|---|---|---|---|---|
| Random folds | 14.4 | 12.3 | 12.4 | 19.8 |
| Unseen year | 18.7 | 18.5 | 18.7 | 28.8 |
| Unseen state | 20.0 | 18.7 | 18.6 | 28.8 |
| Unseen year and state | 21.6 | 21.0 | 21.1 | 31.6 |
| 2022 to 2024 | 21.5 | 22.2 | 20.3 | 30.6 |

**Weather works as a label for the season.** On random folds and in an unseen state,
the wrong season's weather helps about as much as the right one. All counties in a
season share the same swap, so the numbers still identify the season, and other rows
from it are in training. With the year held out that route is closed. The gain from
real weather is then -0.3 [-2.1, +0.9] for an unseen year and -0.5 [-2.1, +0.8] for an
unseen year and state, with seasons and states resampled.

**What gain there is comes from 2012.** That year's error fell from 28.1 to 24.3.
Without 2012 the unseen-year error did not improve (17.8 against 17.9).

**Ten swaps.** On 2022 to 2024 the first wrong season beat the right one, which
prompted a check with ten different swaps:

| RMSE with weather added | Real weather | Ten wrong seasons, mean (range) | Real better than |
|---|---|---|---|
| Unseen year | 18.5 | 18.4 (17.7 to 19.4) | 4 of 10 |
| Unseen year, without 2012 | 17.9 | 17.6 (17.1 to 18.8) | 3 of 10 |
| 2022 to 2024 | 22.2 | 21.9 (20.9 to 23.1) | 3 of 10 |
| Unseen year, with irrigation | 17.2 | 17.1 (16.5 to 18.2) | 5 of 10 |
| 2022 to 2024, with irrigation | 19.7 | 21.0 (19.7 to 22.1) | 9 of 10 |

The last row is the exception: with irrigated share in the model, real weather beat
nine of ten swaps on 2022 to 2024, and averaged with county history it gave the lowest
error in this project for those seasons (18.0). It did not stand out in the same way
inside the record, and it is one good row among several tried, so it is a lead to
test on new seasons and not a result to rely on.

**Against the predictions.** Four were right in the main: a large gain on random folds
for the wrong reason, a small one in an unseen year mostly from 2012, weather alone
much worse than the satellite, and no gain from the wrong season in an unseen year.
One was wrong. Weather was expected to reduce the overestimate of 2022 and 2023, and
it rose from about 14 to 16 bushels.

The weather is one point per county from a coarse grid, and six seasonal totals say
nothing about short dry spells or about how much water the soil holds. This tests
these inputs and not weather in general.

---

## Corrections made along the way

Kept here because each one changed a number.

- **Leap years.** Searching 1 April to 31 October catches a fifteenth composite
  only in leap years. Left in, it would have added an extra value to every leap
  year's season integral, and 2012 is a leap year. Every year is now cut to the
  same fourteen composites.
- **A missing image.** Every 2024 prediction lacked the image of 12 August until 30
  December 2026. Restoring it removed two findings, on Sentinel-2 in a record year and
  on detrending. See "The missing image of August 2024".
- **Counties on a tile edge.** 80 counties were measured from one side of a MODIS
  tile edge, often the smaller. Measuring them in full lowered the main errors by 0.1
  to 0.8 bushels and removed one finding: tuning on held-out folds had appeared to
  improve the held-out score by 0.6, and on the corrected data it does not. It also
  weakened the irrigation gain on 2022 to 2024. See "Counties that cross a satellite
  tile edge".
- **The missing baseline.** Until an AI-assisted review, every model was compared with
  a trend line and none with a county's own past yields. Adding that changed the
  main claim about what the satellite contributes.
- **The irrigation intervals.** First computed by resampling seasons only, which
  made boosting's lead over ridge look clear in every scheme. Resampling states as
  well removed that claim where a state is held out.
- **The spatial holdout.** The first spatial test let neighbouring districts
  leak into training and produced a conclusion about space and time that a
  stronger test reversed.
- **Reproducibility.** The same seed gave slightly different trees on two
  machines, because LightGBM's multithreaded sums depend on thread timing. A
  fixed thread count and deterministic mode now make reruns identical, and the
  robustness script refits one scheme and stops if it does not match.
- **The harvest index.** First set to 0.50, below the published range for these
  hybrids, then corrected to 0.55 from Ruiz et al. (2023). That changes only the
  uncalibrated model.
- **Duplicate composites.** The Planetary Computer catalogue lists 2021's 14
  September composite three times, so every county got three identical rows for
  that date. Rebuilding the features without them changed no model feature
  (largest difference 0.0). 06 now keeps one item per date, and 07 stops if
  duplicates ever disagree.
- **The mask edge.** The original masks cut the corn map at the county's
  bounding box with no margin. Measured when the second source was checked, it
  affects at most 0.031% of a county's corn weight, and is described under
  "Two sources for the corn map".
- **A mislabelled Sentinel-2 batch.** From processing baseline 04.00 (2022),
  Sentinel-2 reflectance carries an offset of 1000, which the extraction
  removed whenever a scene was labelled 04.00 or later. Two county-windows came
  out with NDVI above 1. All seven 2021 scenes labelled 04.00 came from one
  reprocessing batch (12 May 2022), and their data carried no offset: red values
  had a median of 658 where real offset data would sit above 1000. The offset is
  now decided from the data, and the four affected county-windows were
  recomputed. Davis County's 1.04 became 0.42, consistent with a late-September
  date during drydown.
- **Duplicate Sentinel-2 scenes.** The catalogue lists most 2022 and 2023 scenes
  twice, under two processing baselines (2,197 and 2,633 extra). One per tile and
  sensing time is kept, the newest baseline.

---

## Limits

- **End-of-season, current-year mask.** Covered above.
- **Radiation is coarse.** NASA POWER's shortwave comes from a 1 degree grid, so
  722 counties share 140 distinct radiation series. County differences in the
  light use efficiency model come mostly from fAPAR.
- **Mixed pixels.** A 250 m pixel is 5.4 ha and seldom all corn. Corn weighting
  reduces the dilution from other crops without removing it.
- **Small search.** Tuning tried 16 settings with 3 inner folds. A larger
  search could find more, though the direction of the result is unlikely to
  change given how consistently each kind of tuning chose.
- **Counties with published yields only.** NASS withholds county estimates where
  too few farms report, and those counties are not random.
- **Weather inputs are simple.** Six seasonal averages and totals from a coarse grid,
  with no soil information.

---

## Possible further work

### Sentinel-2 composited like MODIS

Taking the greenest of several clear dates in each window, rather than the
single clearest, would remove most of the compositing difference between the
two sensors and leave pixel size as the main thing compared.

### A drift test with an independent sensor

The forest test can only see shifts larger than about 0.018 NDVI. Comparing
MODIS with VIIRS over the same corn pixels, before and after 2022, could detect
smaller ones, using an independent sensor with its own orbit history.

### 2025, and after Terra

A 2025 season needs MOD13Q1 from NASA's archive rather than the Planetary
Computer. NASA plans to wind down Terra and Aqua from late 2026 and points users
to VIIRS. Moving the pipeline to VIIRS is the natural next step and is out of
scope here.


---

## Setup

```
conda env create -f environment.lock.yml
conda activate cropyield
```

The lock file, not `environment.yml`, which pins only Python 3.11 and is kept
as the record of direct dependencies. Two things here depend on exact versions:
the determinism settings in `09_baseline_gbm.py` are LightGBM-specific, and
`11_robustness.py` stops the run if a refit differs from the saved predictions
by more than 1e-6. A fresh resolve picks a different LightGBM and that check
fails for reasons unrelated to the analysis.

A free NASS Quick Stats API key is needed, from
<https://quickstats.nass.usda.gov/api>. Put it in `.env`:

```
NASS_API_KEY=your_key_here
```

### Pipeline

| Script | Does | Runtime |
|---|---|---|
| `00_probe_nass.py` | One request, to inspect the response (optional) | seconds |
| `01_fetch_yields.py` | County corn grain yields | minutes |
| `02_fetch_boundaries.py` | County boundaries | minutes |
| `03_probe_rasters.py`, `03b_probe_satellites.py` | Check collections and assets (optional) | minutes |
| `04_probe_extraction.py` | One county end to end, the reference result (optional) | minutes |
| `05_build_corn_masks.py` | Corn fraction per MODIS pixel, every county-year | about 8 hours |
| `05b_verify_masks.py` | Check the masks against the probe (optional) | seconds |
| `06_extract_ndvi.py --all` | Corn-weighted NDVI per county and composite | about 11 hours |
| `33_split_masks.py` (cdl environment) | Corn masks for every side of counties on a tile edge, 2008 to 2024 | about an hour |
| `34_split_ndvi.py`, then `34_split_ndvi.py --join` | NDVI for those counties in full. Needs 06 for 2008 to 2024 | about 2.5 hours |
| `07_features.py` | Curve and phenology features, joined to yields | about a minute |
| `08a_probe_power.py` | One NASA POWER request (optional) | seconds |
| `08_fetch_radiation.py` | Daily radiation and weather per county | about 30 minutes |
| `09_baseline_gbm.py` | Gradient boosting under four schemes | about 22 minutes |
| `10_lue_model.py` | Light use efficiency model and comparison | seconds |
| `11_robustness.py` | Stronger holdouts, controls, intervals, in-season, importance | about 8 minutes |
| `12_figures.py` | The figures in this document | seconds |
| `13_tuning.py` | Nested tuning, three versions compared | about 45 minutes |
| `19_lue_ladder.py` | One-parameter ladder separating what helped in 2012 | a few minutes |
| `20_inseason_lue.py` | Light use efficiency in season, with expected light for the rest | a few minutes |
| `06_extract_ndvi.py --years 2009-2021 --mask-lag 1` | NDVI weighted with the previous year's corn map | about 10 hours |
| `07_features.py --years 2009-2021 --ndvi-dir data/ndvi_lag1 --out data/model_table_lag1.parquet` | Features from it | about a minute |
| `21_inseason_lagmask.py` | In-season test with last year's corn map against this year's. Needs a table from the first extraction: `07_features.py --ndvi-dir data/ndvi --out data/one_tile/model_table.parquet` | a few minutes |
| `25_spatial_uncertainty.py` | Intervals carrying spatial as well as seasonal uncertainty | under a minute |
| `15_out_of_time.py --common-counties` | The same out-of-time test on the 410 counties published in all three seasons | seconds |
| `26_prediction_intervals.py` | Quantile gradient boosting, and how often its 80% interval is right | about 5 minutes |
| `27_conformal_intervals.py` | The same intervals after conformal calibration, on random rows and on whole seasons | about 6 minutes |
| `28_irrigation.py` | Irrigated share from the Census of Agriculture against the 2012 Nebraska errors and interval coverage | about 9 minutes, or seconds with `--analyse` |
| `29_irrigation_feature.py` | Gradient boosting with irrigated share, and two controls | about 9 minutes |
| `30_irrigation_future.py` | Irrigated share on 2022 to 2024, and in ridge regression | about a minute |
| `31_county_history.py` | County history as a baseline, forward-only scores, intervals on 2022 to 2024, irrigation with states resampled | about a minute |
| `32_weather.py`, then `32_weather.py --swaps` | Weather as a model input, against weather from the wrong season | about 6 and 5 minutes |
| `06b_tile_coverage.py` | Share of each county inside its best MODIS tile (optional) | seconds |
| `33_split_masks.py --every-county 2024-2025` (cdl environment), `37_appeears_ndvi.py --check`, `38_fill_2024.py` | Restore the August 2024 image from NASA's archive | about 90 minutes |
| `39_map_rule.py` | Cost of predicting with last year's corn map, and the range for 2026 | under a minute |
| `40_predict_2026.py` | The 2025 rehearsal and the 2026 prediction, by the rules in PREDICTION_2026.md | under a minute each |
| `42_nass_other_routes.py` (or `41_nass_bulk.py`) | 2025 yields when the USDA site refuses the connection | under a minute |
| `44_score_2026.py --downloaded DATE` | Score the 2026 predictions once USDA publishes | seconds |
| `43_sun_angle.py` | Sun angle in the 2025 and 2026 images | under a minute |
| `35_split_effect.py`, `36_rebuild.py` | How the correction was measured and applied. A fresh build does not need them | about 6 and 110 minutes |
| `22_export_web.py` | Writes `docs/` data for the interactive map and the Streamlit app | seconds |

### Tests

```
pip install -r tests/requirements.txt
pytest tests -q
```

29 tests, about two seconds, no data needed. They cover the fold generators,
the phenology summaries, the light use efficiency conversions and the scoring.
The pipeline's own checks are runtime assertions inside scripts that take hours,
so they only fire on a full rebuild; these fire on every push, through
`.github/workflows/tests.yml`.

The fold tests are the ones that matter. Every headline here is a comparison
between holdout schemes, so a generator that leaked a row would raise nothing
and quietly shrink the gap the project is about. The suite was checked by
breaking three things on purpose, each caught by the test written for it: making
`both_state` exclude only the intersection of the held-out year and state rather
than both in full, dropping the neighbour exclusion from `region_buffer`, and
making the phenology rates count array positions instead of composite numbers.

The interactive map is `docs/index.html`, served by GitHub Pages from `docs/`.
The Streamlit app is live at
<https://corn-yield-explorer.streamlit.app>. To run it locally, use `pip install -r app/requirements.txt` then
`streamlit run app/streamlit_app.py`; it reads only committed files.

For the out-of-time test, after the above:

| Command | Does | Runtime |
|---|---|---|
| `python src/14a_probe_recent.py` (cdl environment) | Check the second corn map source and Terra after 2021 (optional) | minutes |
| `python src/14_build_masks_recent.py --verify-all` (cdl environment) | Rebuild 2021 from the second source and compare every county (optional) | about 30 minutes |
| `python src/14_build_masks_recent.py` (cdl environment) | Corn masks 2022 to 2024 | about 2 hours |
| `python src/06_extract_ndvi.py --years 2022-2024` | NDVI 2022 to 2024 | about 2.5 hours |
| `python src/01_fetch_yields.py --years 2022-2024 --out data/nass_corn_yields_recent.csv` | Yields 2022 to 2024, with a check for revisions | about a minute |
| `python src/08_fetch_radiation.py --recent` | Radiation 2022 to 2024 | about 25 minutes |
| `python src/07_features.py --years 2022-2024 --yields data/nass_corn_yields_recent.csv --out data/model_table_recent.parquet` | Features 2022 to 2024 | about a minute |
| `python src/15_out_of_time.py` | Train on 2008 to 2021, predict 2022 to 2024 | seconds |
| `python src/16_drift_check.py` | Forest NDVI 2008 to 2024, testing Terra's drift | about 2.5 hours |

For the Sentinel-2 comparison:

| Command | Does | Runtime |
|---|---|---|
| `python src/17a_probe_s2.py` | Scene counts, processing baselines, one timed county read (optional) | minutes |
| `python src/17b_probe_s2_cost.py` | Duplicates, dates per window, read speed (optional) | about 10 minutes |
| `python src/17c_export_corn30.py` (cdl environment) | Iowa 30 m corn maps 2017 to 2024 as GeoTIFFs | about 30 minutes |
| `python src/17_extract_s2.py` | Sentinel-2 NDVI at 20 m, every Iowa county and window, 2017 to 2024 | about 4.5 days |
| `python src/17d_probe_outlier.py`, `python src/17e_repair_offset.py` | Diagnose and repair the mislabelled 2021 batch (only for output made before the fix) | minutes |
| `python src/18_compare_s2.py` | Sentinel-2 against MODIS on identical rows, features and folds | about 2 minutes |
| `python src/23a_probe_s2_10m.py` | Time a 10 m read, measure purity, pick 20 counties | minutes |
| `python src/23b_export_corn10.py` (cdl environment) | The 10 m corn map for those counties, 2024 | minutes |
| `python src/23_extract_s2_10m.py` | Sentinel-2 at 10 m with both masks, 2024 | about 5 hours |
| `python src/24_compare_10m.py` | Separate the imagery and mask effects, and what they do to a prediction | under a minute |

17 saves after every county and resumes where it stopped.

The cdl environment is created with `conda env create -f environment-cdl.yml`.

`12_figures.py` draws the tuning, out-of-time and Sentinel-2 figures once the
scripts they depend on have run.

Scripts 05 and 06 save as they go and skip finished years when rerun. Every
script prints progress and writes a log to `logs/`.

---

## References

- Lindquist, J.L., Arkebauer, T.J., Walters, D.T., Cassman, K.G. and Dobermann, A.
  (2005). Maize radiation use efficiency under optimal growth conditions.
  *Agronomy Journal* 97, 72 to 78.
- Monteith, J.L. (1977). Climate and the efficiency of crop production in
  Britain. *Philosophical Transactions of the Royal Society B* 281, 277 to 294.
- Roberts, D.R. et al. (2017). Cross-validation strategies for data with
  temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40,
  913 to 929.
- Romano, Y., Patterson, E. and Candès, E. (2019). Conformalized quantile
  regression. *Advances in Neural Information Processing Systems* 32.
- Ruiz, A. et al. (2023). Harvest index has increased over the last 50 years of
  maize breeding. *Field Crops Research*.
- Sellers, P.J., Los, S.O., Tucker, C.J., Justice, C.O., Dazlich, D.A., Collatz,
  G.J. and Randall, D.A. (1994). A global 1 by 1 degree NDVI data set for climate
  studies. Part 2. *International Journal of Remote Sensing* 15, 3519 to 3545.
