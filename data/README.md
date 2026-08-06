# Data

## Source

Hourly bike rental records, 17,379 rows and 9 columns, provided as coursework
material for *Principios de Machine Learning* (MAIA). It is a reduced and
relabelled version of the well-known [Bike Sharing Dataset][uci] published in
the UCI Machine Learning Repository, originally collected from the Capital
Bikeshare system in Washington, D.C. between 2011 and 2012.

The version used here differs from the UCI original in two ways worth knowing:
the categorical variables have been decoded into readable labels rather than
integer codes, and several columns present upstream (`dteday`, `hr`, `yr`,
`mnth`, `holiday`, `workingday`, `casual`, `registered`) have been dropped.

[uci]: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

## Files

| File | Description |
| --- | --- |
| `raw/bike_sharing_hourly.csv` | The dataset as received. Committed unchanged; treat it as read-only. |
| `processed/` | Anything the notebooks generate. Not tracked by git — it can be rebuilt. |

## Dictionary

| Column | Type | Description | Observed range |
| --- | --- | --- | --- |
| `season` | categorical | Season of the year | `Winter`, `Spring`, `Summer`, `Fall` |
| `weekday` | integer | Day of the week | `0`–`6` |
| `weathersit` | categorical | Weather condition | `Clear`, `Mist`, `Light Rain`, `Heavy Rain` |
| `temp` | float | Temperature in °C | −7.06 to 39.00 |
| `atemp` | float | Apparent ("feels like") temperature in °C | −16.00 to 50.00 |
| `hum` | float | Relative humidity, normalised | 0.00 to 1.00 |
| `windspeed` | float | Wind speed | 0.00 to 57.00 |
| `cnt` | integer | **Target.** Bikes rented in that hour | 1 to 977 |
| `time_of_day` | categorical | Part of the day | `Morning`, `Evening`, `Night` |

## Notes on data quality

Findings from an initial profiling pass, recorded here because a few of them
change how the modelling has to be approached:

1. **The supplied dictionary is wrong about `weekday`.** It documents the range
   as 1–7; the column actually contains 0–6. Which integer maps to which day is
   not stated anywhere, so the mapping is unknown — this matters if you intend
   to derive a weekend indicator.
2. **No missing values** in any column.
3. **42 duplicate rows.** These are almost certainly an artefact of dropping
   `dteday` and `hr` upstream: two genuinely different hours that happened to
   share the same weather and season now look identical. They are probably not
   errors, and dropping them would discard real observations.
4. **`weathersit` is severely imbalanced.** `Heavy Rain` appears in only 3 of
   17,379 rows. Any encoding has to survive that category being absent from a
   train or test split.
5. **`cnt` is right-skewed** — mean 189, median 142, max 977, standard deviation
   181. The target is a count, not a symmetric continuous quantity, which has
   consequences for both the choice of loss and the reading of residuals.
6. **`temp` and `atemp` measure nearly the same thing** and should be expected
   to be strongly correlated.

## Additional defects found during exploration

Not part of the supplied profiling; discovered in
[`notebooks/01-exploratory-analysis.ipynb`](../notebooks/01-exploratory-analysis.ipynb)
and recorded here so the next reader does not have to rediscover them.

7. **`temp` and `atemp` correlate at r = 0.988.** Point 6 understates it. These
   are not merely "strongly correlated" — they are effectively one column
   recorded twice, which makes their individual regression coefficients
   arbitrary.
8. **`windspeed` is partly fabricated.** Only **30 distinct values** across
   17,379 rows, of which **2,180 (12.5%) are exactly `0.00`** — a spike far too
   large to be genuine still air. The column looks discretised upstream with
   missing readings imputed as zero. Its correlation with the target is +0.09,
   the weakest of any feature.
9. **22 rows record `hum` as exactly `0.00`.** True zero relative humidity does
   not occur in Washington D.C.; this is a failed sensor recorded as a value.
   Those rows average 34 rentals and are the sole break in an otherwise clean
   monotonic relationship between humidity and demand.
10. **`temp` has a non-monotonic relationship with `cnt`.** Mean demand rises
    from ~42 rentals in the coldest bin to ~331 around 30–34 °C, then *falls* to
    ~293 in the hottest. Any linear model is structurally unable to represent
    this.
