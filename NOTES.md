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

<!-- Add a new dated entry each session. Write it while the reasoning is fresh;
     reconstructing it a week later never quite works. -->
