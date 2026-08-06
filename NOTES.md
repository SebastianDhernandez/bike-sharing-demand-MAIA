# Working notes

A running log of decisions, dead ends and open questions. Not documentation —
this is the rough version, written as I go, and it is meant to stay rough.

Keeping it is worth the small effort for two reasons. It makes the README easy
to write at the end, because the reasoning is already recorded rather than
half-remembered. And in an interview, being able to say "I tried X, it did not
work, here is why" is considerably more convincing than a clean result with no
history behind it.

Suggested format — date, what you did, what happened, what you concluded:

---

## 2026-08-06 — Project setup

Set up the repository and profiled the raw data before touching any modelling.

Two things came out of the profiling that I did not expect:

- The data dictionary supplied with the project documents `weekday` as 1–7, but
  the column actually holds 0–6. I have no key for which integer is which day,
  so for now I am treating it as an unordered categorical rather than assuming
  0 = Sunday.
- `weathersit` has exactly 3 `Heavy Rain` rows out of 17,379. Noting it now so
  that I remember to check whether it survives the train/test split.

Open question: 42 rows are exact duplicates. My current thinking is that they
are two different hours that collapsed onto identical values once `dteday` and
`hr` were dropped, so they are real observations rather than errors. To revisit
before deciding whether to drop them.

---

## 2026-08-06 — Exploratory analysis (notebook 01)

Confirmed both profiling claims myself: no nulls, 42 duplicates. Settled the
open question from the setup entry — **keeping the duplicates**. They are two
different hours that collapsed onto identical values once `dteday` and `hr` were
dropped, so they are real observations, not errors. Dropping them would throw
away data to fix a problem that does not exist.

Tried the log transform on `cnt` and it did **not** work the way I expected.
Skew goes from +1,28 to −0,82 — it does not reduce the asymmetry, it flips it.
`cnt` has a floor of 1 and a big mass of very quiet hours, and `log1p` stretches
that low end into a new left tail. Trading a right skew for a left skew of the
same size buys nothing, and you still pay the inversion bias on the way back
(`expm1` of a mean-of-logs is biased low). Decided to model the raw count.

Two things in the data that are **not** in `data/README.md`:

- `windspeed` has 2.180 exact zeros (12,5%) and only **30 distinct values** in
  17.379 rows. That is not still air, that is a discretised column with missing
  readings imputed as 0.
- 22 rows have `hum` exactly 0,00. Zero relative humidity does not happen in
  D.C. Those rows average 34 rentals and are the only break in an otherwise
  clean monotonic humidity trend — a dead sensor showing up as a fake finding.

Binned the numerics against `cnt` rather than trusting the correlation
coefficients, which was worth it: **temperature turns over**. Mean demand rises
to ~331 around 30–34 °C then falls to 293. Pearson r = +0,41 hides that
completely. This is the argument for trying a tree later, written down now so I
do not rationalise it after the fact.

`time_of_day` is the strongest feature by a distance (Evening 322 vs Night 84).
Worth being clear-eyed about what it is: a 3-level proxy for hour of day, which
was dropped. The most useful column here is the last surviving trace of the most
informative one.

---

## 2026-08-06 — Preprocessing (notebook 02)

Hit a genuine conflict: **`drop="first"` and `handle_unknown="ignore"` cannot be
combined** in scikit-learn. Makes sense once you see why — an unseen category
and the dropped reference level would both encode as all-zeros and become
indistinguishable.

Had to pick one. Went with `handle_unknown="ignore"` and kept every level,
because `Heavy Rain` has 3 rows and a split that puts all of them on one side is
entirely possible. Robustness over tidy coefficients; Ridge can clean up the
collinearity. Noting it here because I expect it to have visible consequences in
03 and I want to have predicted them beforehand.

(With `random_state=42` the split gave 2 Heavy Rain rows to train and 1 to test.
Fine — but that is luck, not design, and the encoder should not depend on it.)

Saved the preprocessor **unfitted**. Nearly did not. If notebook 03 receives a
transformer already fitted on the full training set, every CV fold gets scored
using statistics computed partly from itself — same leak as the train/test one,
just one level down and much easier to miss.

---

## 2026-08-06 — Modelling (notebook 03)

**The dummy coefficients exploded to ~3,4 × 10¹⁴.** This is the consequence I
flagged yesterday, and it is more dramatic than I expected. Keeping every
one-hot level makes each block sum to 1 on every row, so it is perfectly
collinear with the intercept; OLS then has infinitely many solutions and lstsq
returns an arbitrary one with enormous opposing terms.

Important detail I nearly got wrong: **the predictions are completely fine**.
RMSE 132,7, identical to Ridge. The huge terms cancel exactly. It is
interpretability that is destroyed, not accuracy. Ridge brings the largest
coefficient down to 97,4 by picking the minimum-norm solution.

I had predicted `temp` or `atemp` would go strongly negative from the
collinearity. **It did not happen** — they split 40,1 / 22,0, both positive.
Ridge pulled them to 38,4 / 23,6. Recording the miss: collinearity guarantees
the split is arbitrary, not that a sign flips.

Regularisation bought **zero** accuracy. All three linear models: RMSE 132,7.
That is the honest result — with 22 features over 13.903 rows and a *negative*
train/test gap, there is no variance to trade away. Reporting it rather than
quietly dropping the section.

Random forest: RMSE 120,8 vs 132,7. Real gain, and it comes from the curvature I
found in 01. But the train/test gap went to **+21,6** where every linear model
sat at −5,0. Some of that is forest variance at `min_samples_leaf=1`; some is
the random-split-on-autocorrelated-rows problem coming due. **I do not think
120,8 is fully honest** and said so in the README rather than quoting it clean.

Surprise in the permutation importance: **`weekday` (7,96) beats `weathersit`
(3,67)**, which reverses what the box plots said. Took a while to work out why —
box plots measure marginal effects, the forest can use `weekday` in interaction
with `time_of_day`. Weekend mornings ≠ weekday mornings. Lesson: a flat box plot
is not evidence a feature is useless.

The error analysis is where the project actually paid off. **60% of the twenty
worst predictions are `Morning`** (34% of the test set), 0% are `Night`, and
every single one is an under-prediction — some by 500 rentals. `Morning` is one
bucket covering both the 8am peak and a dead 10am, so the model predicts the
bucket average and misses every rush hour inside it.

That is the missing `hr` column, made visible. Not a tuning problem. Everything
else in this project is a rounding error next to it.

Also checked: the linear models put out **139 negative predictions** (4%, lowest
−119,5). Negative bicycles. The forest cannot do this since it averages
observations that are all ≥ 1 — worth more than the RMSE difference, arguably.

---

<!-- Add a new dated entry each session. Write it while the reasoning is fresh;
     reconstructing it a week later never quite works. -->
