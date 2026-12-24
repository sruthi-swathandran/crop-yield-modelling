# Predicting county corn yields from satellite time series

How wrong is a crop yield model in a season and a state it has never seen? For
US corn, about 48% more wrong than a random train-test split suggests.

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

1. **A random split hides a third of the error.** Gradient boosting scores 14.8
   [14.0, 15.8] on random folds and 22.0 [19.9, 24.5] when a whole year and a
   whole state are held out together. Neighbouring counties share weather and
   soil, so a random split lets the model recall them.
   [Details](METHODS.md#how-much-a-random-split-flatters)
2. **Satellites earn their place in bad years.** On 2022 to 2024, knowing only a
   county's past yields and the trend did as well as the satellite model, and the
   average of the two beat both. In the 2012 drought, history alone was twice as
   wrong. [Details](METHODS.md#what-does-the-satellite-add-to-a-countys-history)

   | Error on | County history | Satellite | Average |
   |---|---|---|---|
   | 2022 to 2024 | 20.7 | 21.3 | **18.6** |
   | Each year held out, 2008 to 2021 | 25.1 | **19.1** | 19.9 |
   | 2012 alone | 59.6 | **29.4** | 41.6 |

   In a state with no yield records there is no history to use, and the satellite
   model is what remains.
3. **The prediction intervals were overconfident too.** A nominal 80% interval
   covered 56% of counties in an unseen year and state. The best calibration tried
   raised that to 74.5%, and to about 71% on 2022 to 2024.
   [Details](METHODS.md#how-honest-are-the-prediction-intervals)
4. **Irrigation was a missing input.** In the 2012 drought, non-irrigated corn in
   Nebraska lost 62% of its yield and irrigated corn lost none. Adding each
   county's irrigated share cut the error for an unseen year and state from 22.0
   to 19.7. On 2022 to 2024 the gain was smaller and came mostly from South
   Dakota. [Details](METHODS.md#telling-the-model-about-irrigation)
5. **Finer imagery did not help.** On Iowa counties from 2017 to 2023, 20 m
   Sentinel-2 and 250 m MODIS were within 0.7 bushels with seasons held out. The
   exception was 2024, a record crop, where Sentinel-2 did better.
   [Details](METHODS.md#sentinel-2-against-modis)

Several results went against what I expected. Where a prediction was written
down before a test ran, METHODS.md reports it beside the result, right or wrong.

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
  the error for 2014 to 2021 is 20.2, against 17.7.
- 75 counties cross the edge of a MODIS tile and are measured from one side of it,
  often the smaller one. A corrected extraction is under way.
- In western Nebraska in 2012 yields were still underestimated by 48 bushels with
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
