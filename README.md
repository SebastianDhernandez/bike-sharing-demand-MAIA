# Predicting Hourly Bike Rental Demand

Regression study on 17,379 hours of bike-share records, built as the first
project of *Principios de Machine Learning* (MAIA). The goal is to predict how
many bikes are rented in a given hour from weather and calendar conditions.

<!--
  ────────────────────────────────────────────────────────────────────────────
  HOW TO USE THIS FILE

  Everything inside these HTML comments is a note to you, not to a reader.
  Delete each comment once you have written the section it describes.

  Write the README last, after the notebooks are finished. A README written up
  front is a plan; a README written afterwards is a report, and only the second
  one is worth reading.

  Two rules that matter more than anything else here:
    - Never write a number you have not personally produced. If a metric is not
      in your notebook output, it does not belong in this file.
    - Prefer a short honest finding over a long impressive-sounding one.
  ────────────────────────────────────────────────────────────────────────────
-->

## Summary

<!--
  Four or five sentences, written last. It should answer:
    - What question did you set out to answer?
    - What did you build?
    - What was the headline result, in a unit a reader understands?
    - What is the single most interesting thing you learned?

  Compare your error against the target's own spread (std ≈ 181 rentals). An
  RMSE means nothing on its own; "RMSE of X against a standard deviation of
  181" tells the reader immediately whether the model is any good.
-->

## Data

The dataset covers the Capital Bikeshare system in Washington, D.C. Each row is
one hour, described by season, day of the week, weather, temperature, humidity
and wind speed, with the number of bikes rented as the target.

Full column dictionary and data-quality notes: [`data/README.md`](data/README.md).

## Approach

<!--
  Narrate the path, not the tooling. "I standardised the numeric features and
  one-hot encoded the categoricals" is worth one line; *why* you held out the
  test set the way you did is worth a paragraph.

  Suggested shape:
    1. Exploration — what the target looks like, what drives it.
    2. Preparation — encoding, scaling, the split, and why each choice.
    3. Models — from a trivial baseline upwards, each one justified by what
       the previous one failed at.
    4. Evaluation — how you compared them, and on what.
-->

## Results

<!--
  A table of models against metrics, filled from your own runs.

  | Model | RMSE | MAE | R² |
  | --- | --- | --- | --- |

  Always include the baseline row. A model that beats "always predict the mean"
  by a little is a far more honest story than a model presented without one.

  Report test-set numbers, state clearly that they are test-set numbers, and
  quote them once — the moment you tune against the test set, it stops being a
  test set and the numbers stop meaning anything.
-->

## What I would do differently

<!--
  Keep this section. It is the one most portfolios omit, and the one that most
  clearly separates someone who understands their own work from someone who
  followed a tutorial.

  Real limitations already visible in this dataset:
    - `dteday` and `hr` were dropped upstream. Hour of day is very probably the
      strongest single predictor of rental demand, and it is unavailable here.
      Say so — it caps how well any model can do.
    - Rows are not independent: consecutive hours are correlated. A random
      train/test split leaks information across that correlation. Whether you
      handle it or not, name it.
    - `Heavy Rain` has 3 rows. Whatever the model appears to have learned about
      heavy rain, it has not learned it.
-->

## Repository layout

```
├── data/
│   ├── raw/            # the dataset as received, read-only
│   └── processed/      # generated, not tracked
├── notebooks/
│   ├── 01-exploratory-analysis.ipynb
│   ├── 02-preprocessing.ipynb
│   └── 03-modelling.ipynb
├── reports/figures/    # exported plots used in this README
├── src/data.py         # shared loading helpers
└── NOTES.md            # working log: decisions, dead ends, questions
```

## Running it

```bash
git clone https://github.com/<your-username>/bike-sharing-demand.git
cd bike-sharing-demand

python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash); use .venv/bin/activate on macOS or Linux
pip install -r requirements.txt

jupyter lab
```

Run the notebooks in numerical order.

## License

<!-- MIT is the usual choice for a portfolio project. Add a LICENSE file if you
     want one; a repo without a license is technically "all rights reserved",
     which is rarely what you intend for work you are showing off. -->
