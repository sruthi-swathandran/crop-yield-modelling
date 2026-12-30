# Predicting 2026 county corn yields before they are published

Drafted on 29 December 2026 and revised on 30 December after two rounds of
AI-assisted review. Both were before the model had been run on 2025 or 2026, and before USDA published
county yields for 2026. The rules were fixed then so that they could not be chosen
to suit the results.

## What is predicted

Corn grain yield in bushels per acre for 2026, for every county in the eight states
of this project that has the inputs. The list of counties is published with the
predictions. USDA publishes county estimates for row crops between late February and
mid-May of the following year.

The 2026 crop was already harvested when this was written. This is a prediction made
before the county figures were published, and not a forecast made before harvest.
USDA's state figures for 2026 were partly public by then. They are not an input, and
the predictions were not adjusted towards them.

The predictions file, its checksum and the code version are published in this
repository before USDA releases any 2026 county corn yields. If that deadline is
missed, this note will say so and the result will not be called a prediction.

## The model

The published number is **the plain average of two predictions**:

1. County history: a straight-line yield trend plus the county's own average distance
   from it.
2. Gradient boosting on the 24 NDVI features plus the county's irrigated share, with
   the same settings as everywhere else in this project.

### Why this one, and where it is weak

| Error, bushels per acre | This average | Boosting with irrigated share | County history |
|---|---|---|---|
| 2022 to 2024 | 18.3 | 20.6 | 20.7 |
| Each year held out, 2008 to 2021 | 18.9 | 17.0 | 25.1 |
| 2012 drought alone | 37.9 | 21.8 | 59.6 |

These scores use each season's own corn map. The 2026 prediction has to use the
previous year's map, which added about 1.4 bushels in held-out years, so its error
should be expected to be higher.

The average was chosen for its lower error on 2022 to 2024, the seasons most like the
one predicted: later than all the training data. Boosting with irrigated share alone
was better in held-out years, and much better in the 2012 drought, because county
history knows nothing about a drought under way. **If 2026 was a severe drought year,
the average should be expected to do worse than boosting alone.**

The average without irrigated share scored 18.5 on 2022 to 2024 and 19.6 in held-out
years. Adding weather gave 17.6 on 2022 to 2024, the lowest of all. It was left out
because inside the record real weather did no better than weather from the wrong
season.

These scores were computed while one image was missing from the 2024 data (12 August
2024, absent from the archive used until then). It is being restored. The choice of
model stays as written here whatever the restored scores show.

### Inputs and range

- **Training data:** every season from 2008 to the one before the season predicted.
- **Corn map:** each training season uses its own map. The season predicted uses the
  previous year's, because USDA releases each map the following February. With each
  year from 2009 to 2021 held out, this scored 20.8. Using the previous year's map
  for training as well scored 21.9 and would have meant dropping 2008. The difference
  is -1.1 bushels, with a 95% interval of -2.4 to 0.0. With same-year maps throughout,
  which is not possible before February, the score was 19.4 (`src/39_map_rule.py`).
  These tests use an earlier extraction that read each county from one image tile.
- **Range:** the 80% range is the prediction plus or minus 23.6 bushels for every
  county, and stays there whatever the rehearsal shows. That is the 80th percentile
  of the size of this model's errors in held-out years from 2009 to 2021, trained and
  predicted with the maps described above and with 2008 in the training data. Set this
  way, the range covered 80% of counties overall and 37% in 2012. This width also comes
  from the earlier extraction, so it may differ slightly from one set on the corrected
  data.
- **No corrections by hand.** Boosting overestimated 2022 and 2023 by about 14
  bushels. No adjustment is made for that.

## Published beside it, for comparison

None of these is the prediction.

1. County history alone.
2. Boosting alone, without irrigated share.
3. Boosting with irrigated share.
4. The same average with weather added to the boosting.
5. County history shifted to match USDA's state yields. In each state, one number is
   added to every county so that the average over the predicted counties equals the
   state yield in USDA's November Crop Production report for that year. The average is
   weighted by each county's corn area on the previous year's crop map. The November
   report of the same year is used for both 2025 and 2026, so neither sees a later
   figure. This uses information the others do not, and is the hardest benchmark here.

## The rehearsal

The same steps are first run on 2025, whose county yields are published, training on
2008 to 2024 and using the 2024 corn map. The result is reported whatever it is, and
does not change the model or the range. The same season scored with the 2025 map is reported
beside it.

The data or code is changed only for a fault that can be shown without looking at
accuracy, such as a missing image, a wrong date or a bad join. Each change is
described here, with the numbers from before and after. A poor score is not a fault.

## How 2026 will be scored

- Scores use the county yields in USDA's first release for 2026, downloaded on a date
  recorded with the results. Later revisions are reported separately.
- For the prediction and each comparison: root mean squared error and mean error, over
  the counties that receive a yield. The number of predicted counties that never
  receive one is reported.
- The share of counties inside the 80% range, overall and for each state. In earlier
  tests one width for every county was too wide in Indiana and Illinois and too
  narrow in South Dakota, Missouri and Nebraska, so uneven coverage is expected.
- The gap in error between the prediction and county history alone, with a 95%
  interval from resampling the eight states. **If the interval includes zero, the
  result is called a tie.** The average beat county history in all 14 held-out
  years, so this is not a hard test. The gap to comparison 5 is reported the same way.

A tie or a loss will be reported as one.

## Known risks

- **A drifting satellite, now switched off.** The images come from MODIS on Terra,
  whose overpass had been moving earlier since 2020 and which stopped collecting
  data on 1 December 2026, after the last image used here. The sun's angle in the 2025
  and 2026 images is reported beside the predictions. In this project's forest check
  the midsummer sun was 31.6 degrees from overhead in 2024, the furthest of any season
  from 2008 to 2024. Anything beyond that is untested.
- **A second archive.** Images for 2025 and 2026 come from NASA's own archive, because
  the copy used for earlier seasons ends in June 2025. The two are compared on
  summer 2024 before anything new is used, county by county and date by date. They
  pass if 99% of the differences in NDVI are below 0.005. If they fail, nothing is run
  on 2025 or 2026 until a fault of the kind described above is found and fixed. If none
  is found, no prediction is published, and this note will say so.

## Record of changes

- **29 December 2026:** first draft, not published.
- **30 December 2026, first revision, not published:** added the corn map comparison,
  the weakness in drought years, two comparisons, the tie rule, coverage by state, the
  rule on revisions, the narrower rule on faults and the risks. Set the range at 25.3
  bushels.
- **30 December 2026, second revision:** the range became 23.6, because the first
  calculation had left 2008 out of the training data by mistake. Added the expected
  cost of the older map, the pass rule for the two archives, the full definition of
  comparison 5, a fixed range and a deadline for publishing the predictions. The model
  did not change in either revision.

The published version is tagged `prediction-2026-rules` in this repository.

### Since publication

- **30 December 2026, the two archives compared:** passed. Over 742 counties and three
  dates in summer 2024, 99% of the differences in NDVI were below 0.0009, against the
  limit of 0.005.
- **30 December 2026, a fault fixed:** the missing image of 12 August 2024 was restored,
  as announced above. On 2022 to 2024 this average went from 18.3 to 18.6, boosting
  with irrigated share stayed at 20.6, the average without irrigated share went from
  18.5 to 18.8 and the one with weather from 17.6 to 18.0. County history uses no
  images and stayed at 20.7. The model and the range did not change.
- **30 December 2026, where the USDA figures came from:** USDA's sites refused the
  connection that day. The November state yields were taken from the text of its two
  Crop Production reports (`results/usda_november_state_yields.csv`). The 2025 county
  yields came from an open copy of USDA's bulk file dated 17 October 2026, whose 1,670
  yields for 2022 to 2024 all equal the ones USDA had given directly
  (`src/42_nass_other_routes.py`).
- **30 December 2026, the rehearsal on 2025: a tie with county history.** Trained on
  2008 to 2024, with the 2024 corn map, scored on 461 counties. Another 261 were
  predicted and have no published yield.

  | Bushels per acre | Error | Mean error | The prediction minus this |
  |---|---|---|---|
  | **The prediction** | **14.7** | **+4.4** | |
  | County history | 15.8 | -1.3 | -1.1 [-2.9, +0.6], tie |
  | Boosting | 20.4 | +9.9 | -5.7 [-8.8, -2.9], prediction better |
  | Boosting with irrigated share | 19.3 | +10.0 | -4.6 [-6.6, -2.7], prediction better |
  | The average with weather | 14.5 | +4.2 | +0.3 [-0.1, +0.6], tie |
  | County history matched to USDA | 16.5 | +3.3 | -1.8 [-3.5, +0.1], tie |

  The 80% range held 89% of counties, from 76% in Nebraska to 98% in Indiana. With the
  2025 corn map the error was 15.6, so the older map did not cost anything this time.
  Boosting overestimated by 10 bushels with the older map and 17 with the newer one,
  the fourth season running that it has run high. The model and the range do not
  change.
- **30 December 2026, the sun's angle: 2026 is well outside what was tested.** Over the
  corn in these counties, in the two midsummer composites, the sun averaged 33.4 degrees
  from overhead in 2024, 37.2 in 2025 and 43.5 in 2026 (`src/43_sun_angle.py`). The shift
  is similar in all eight states. The rehearsal on 2025 was itself past the previous
  furthest season. How a sun this low changes NDVI over corn was not measured here, and
  in 2025 boosting overestimated by about 10 bushels. As the rules say, nothing is
  adjusted. The satellite half of the 2026 prediction deserves less trust than the
  scores above suggest.
- **30 December 2026, 10:23 UTC, the predictions published:** 722 counties, in
  `predictions/corn_2026.csv`, tag `prediction-2026`, SHA-256 beginning `b97e883b`, made
  with code version `1e72e57`. Archived the same hour: [the file](https://web.archive.org/web/20261230104541/https://raw.githubusercontent.com/sruthi-swathandran/crop-yield-modelling/prediction-2026/predictions/corn_2026.csv),
  [its checksum](https://web.archive.org/web/20261230104627/https://raw.githubusercontent.com/sruthi-swathandran/crop-yield-modelling/prediction-2026/predictions/corn_2026.json). No USDA county yield for 2026 had been published.
- **30 December 2026, the scoring script written:** `src/44_score_2026.py`, before any
  2026 county yield was known.
