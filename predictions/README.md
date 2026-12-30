# County corn yields for 2026, predicted before publication

`corn_2026.csv` holds the prediction for each county, in bushels per acre, with its 80%
range and five comparisons. `corn_2026.json` records its checksum, the code version and
the time it was made. The rules were fixed beforehand, in
[PREDICTION_2026.md](../PREDICTION_2026.md), and the file is not changed after
publication.

| Column | Meaning |
|---|---|
| `prediction` | **The prediction.** The average of county history and boosting with irrigated share |
| `low_80`, `high_80` | The prediction minus and plus 23.6 bushels |
| `county history` | The yield trend plus the county's usual distance from it. No satellite data |
| `boosting`, `boosting with irrigated share` | The satellite model alone, without and with irrigation |
| `average with weather` | The same average with weather added to the boosting |
| `history matched to USDA` | County history shifted to match USDA's November 2026 state yields |

## Read this first

- **The 2026 images were taken with a much lower sun than any season tested.** The
  satellite's overpass had been moving earlier for years.

  | Midsummer, corn in these counties | 2024 | 2025 | 2026 |
  |---|---|---|---|
  | Sun's angle from overhead, degrees | 33.4 | 37.2 | 43.5 |

  What that does to the prediction is not known. In 2025 the satellite model on its own
  overestimated by about 10 bushels.
- **The rehearsal on 2025 was a tie.** The prediction's error was 14.7 bushels, against
  15.8 for county history alone.
- **The 2026 crop had already been harvested.** This is a prediction made before the
  county yields were published, and not a forecast made before harvest.

It will be scored on USDA's first release of 2026 county yields, expected between late
February and mid-May 2027.
