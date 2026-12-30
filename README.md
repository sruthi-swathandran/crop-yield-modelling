# Predicting county corn yields from satellite time series

How wrong is a crop yield model in a season and a state it has never seen? For
US corn, about 49% more wrong than a random train-test split suggests.

This project predicts corn yield for 721 counties in eight Corn Belt states from
MODIS satellite imagery, 2008 to 2021, and tests the result on 2022 to 2024, when
673 of them still had published yields. The same models are scored under seven ways of holding data out, to separate what
they learned from what they recognised.

**[Explore the interactive map](https://sruthi-swathandran.github.io/crop-yield-modelling/)**
of every county and season, open the [Streamlit dashboard](https://corn-yield-explorer.streamlit.app),
or read the [full methods and all eighteen findings](METHODS.md).

![Error by holdout scheme for gradient boosting, ridge regression and the light use efficiency model](figures/schemes.png)

## Main findings

Errors are root mean squared error in bushels per acre, against a mean yield of
161. Brackets are 95% intervals from resampling whole seasons.

1. **A random split hides a third of the error.** Gradient boosting scores 14.4
   [13.6, 15.3] on random folds and 21.6 [19.6, 23.8] when a whole year and a
   whole state are held out together. Neighbouring counties share weather and
   soil, so a random split lets the model recall them.
   [Details](METHODS.md#how-much-a-random-split-flatters)
2. **Satellites earn their place in bad years.** On 2022 to 2024, knowing only a
   county's past yields and the trend did as well as the satellite model, and the
   average of the two beat both. In the 2012 drought, history alone was twice as
   wrong. [Details](METHODS.md#what-does-the-satellite-add-to-a-countys-history)

   | Error on | County history | Satellite | Average |
   |---|---|---|---|
   | 2022 to 2024 | 20.7 | 21.4 | **18.8** |
   | Each year held out, 2008 to 2021 | 25.1 | **18.7** | 19.6 |
   | 2012 alone | 59.6 | **28.1** | 40.6 |

   In a state with no yield records there is no history to use, and the satellite
   model is what remains.
3. **The prediction intervals were overconfident too.** A nominal 80% interval
   covered 56% of counties in an unseen year and state. The best calibration tried
   raised that to 74.6%, and to about 70% on 2022 to 2024.
   [Details](METHODS.md#how-honest-are-the-prediction-intervals)
4. **Irrigation was a missing input.** In the 2012 drought, non-irrigated corn in
   Nebraska lost 62% of its yield and irrigated corn lost none. Adding each
   county's irrigated share cut the error for an unseen year and state from 21.6
   to 18.9. On 2022 to 2024 the gain was smaller and came mostly from South
   Dakota. [Details](METHODS.md#telling-the-model-about-irrigation)
5. **Finer imagery did not help.** On Iowa counties from 2017 to 2024, 20 m
   Sentinel-2 and 250 m MODIS could not be told apart with seasons held out, and MODIS
   was slightly better when training included the same season.
   [Details](METHODS.md#sentinel-2-against-modis)

Several results went against what I expected. Where a prediction was written
down before a test ran, METHODS.md reports it beside the result, right or wrong.

## A prediction on record

**[County corn yields for 2026](predictions/)**, predicted on 30 December 2026 for 722
counties, before USDA published any. [The rules](PREDICTION_2026.md), including how it
will be scored and what counts as a tie, were fixed first. USDA publishes county yields
between late February and mid-May 2027.

Rehearsed on 2025, the prediction's error was 14.7 bushels against 15.8 for county
history alone, a gap that could be zero, so the rules call it a tie. The 2026 images were
taken with a much lower sun than any season tested, and the prediction may run high.

Independent copies from the same day:
[the rules](https://web.archive.org/web/20261230051354/https://raw.githubusercontent.com/sruthi-swathandran/crop-yield-modelling/prediction-2026-rules/PREDICTION_2026.md),
[their code version](https://web.archive.org/web/20261230051751/https://github.com/sruthi-swathandran/crop-yield-modelling/commit/95e38ab454d83861e6d9492576810f5ab901cd7b),
[the predictions](https://web.archive.org/web/20261230104541/https://raw.githubusercontent.com/sruthi-swathandran/crop-yield-modelling/prediction-2026/predictions/corn_2026.csv),
[their checksum](https://web.archive.org/web/20261230104627/https://raw.githubusercontent.com/sruthi-swathandran/crop-yield-modelling/prediction-2026/predictions/corn_2026.json).

## How it works

1. **Mask.** The USDA Cropland Data Layer gives the share of corn in each MODIS
   pixel, for every county and year.
2. **Extract.** County NDVI is averaged over corn, weighted by that share, for 14
   composites from spring to autumn.
3. **Model.** Gradient boosting (LightGBM), ridge regression and a light use
   efficiency model built from published crop physiology.
4. **Hold out.** Random rows, years, districts, districts with their neighbours,
   states, and a year combined with a district or a state.

Yields come from USDA NASS, radiation and weather from NASA POWER, and irrigated
area from the Census of Agriculture. All of it is public.
[Sources and checks](METHODS.md#data)

## Limits

- The estimates are for the end of the season and use that year's corn map, which
  USDA publishes the following February. By late July, with the previous year's
  map, the error is 2 to 3 bushels higher than with the current one.
- NASS publishes no yield where too few farms report, so the counties here are
  not a random sample.
- Eight states and 14 seasons are few to resample, so the intervals are rough.
- Holding out one year still trains on later ones. Trained only on earlier years,
  the error for 2014 to 2021 is 19.8, against 17.5.
- In western Nebraska in 2012 yields were still underestimated by 49 bushels with
  irrigation included and the year and state held out.

## Run it

```
conda env create -f environment.lock.yml
conda activate cropyield
pip install -r tests/requirements.txt
pytest tests -q
```

The 29 tests take seconds and need no data. Rebuilding everything from source
takes days, most of it downloading imagery, and needs a free NASS API key. The
[pipeline](METHODS.md#pipeline) lists every script in order with its runtime.

| Folder | Contents |
|---|---|
| `src/` | Numbered scripts, in the order they were written |
| `results/` | The tables behind the numbers in both documents |
| `figures/` | Charts drawn from those tables |
| `docs/` | The interactive map |
| `app/` | The [Streamlit dashboard](https://corn-yield-explorer.streamlit.app) |
| `tests/` | Tests for the fold generators, features and scoring |

## Licence

The code is under the [MIT licence](LICENSE). The source data keep the terms of
the agencies that publish them.
