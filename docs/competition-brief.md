# Novartis — Breast Cancer Progression Prediction: what this actually is

Research notes compiled 19 Dec 2026, two days after the competition opened.
Sources: the competition's own Overview / Data / Rules pages, the public
leaderboard, every discussion thread posted so far, the most detailed public
notebook, and ClinicalTrials.gov.

---

## 1. The task in one paragraph

Every patient in this dataset has advanced breast cancer and is on a
ribociclib-based regimen. Each one survived 99 days without documented
progression: that is the entry condition for the whole dataset
(`PROGRESSDAY > 99`), and every feature is truncated at Day 99. You get their
history and those first 99 days, and you must rank them by how soon the disease
will worsen. You are not predicting *whether*; you are predicting *who first*.
No calibration, no absolute time, no probability. Order only.

## 2. The metric decides the strategy

```
Score = ½·C(STUDYTYPE=1) + ½·C(STUDYTYPE=2)
```

Harrell's C-index, computed **separately inside each study type**, then averaged
with equal weight. Three consequences that most people will miss, in order of
how much they matter:

1. **The two halves never compare against each other.** A pair of patients from
   different studies is never a permissible pair. So you can fit a different
   model per study, rank within each, and lose nothing. The top of the public
   board already does this, and it is where the single largest reported jump
   came from (see §6).
2. **Weight ≠ population share.** The hidden test is roughly 574 registry and
   346 trial patients, but the trial's 346 carry the same 50% of the score. Each
   trial patient is worth about 1.7 registry patients. Train has zero of them.
3. **Monotone transforms are free.** Ranks, per-study percentile ranks, any
   strictly increasing map — all identical in score. Use ranks when blending.

## 3. The data

| | Train | Hidden test |
|---|---|---|
| Patients | 1,146 | ~920 |
| `STUDYTYPE = 2` (registry) | 1,146 | ~574 |
| `STUDYTYPE = 1` (trial) | **0** | ~346 |
| Labels | `PROGRESS`, `PROGRESSDAY` | none |

The `test.csv` you download holds 6 synthetic placeholder rows. It exists to
exercise schema edge cases; the real test appears only at rerun. Read files
dynamically and never hardcode row counts.

One wide patient table (295 columns) plus eight long tables keyed on `USUBJID`:
vitals, ECOG, ECG, two quality-of-life instruments (QLQ-C30 and QLQ-BR23), and
three prior-therapy tables (medication, radiotherapy, surgery). Total 676
columns, 1.16 MB. This is a small-data problem wearing a big-data costume.

Event rate in train is 52.9%, censoring 47.1%, and censoring is **late**:
median follow-up is day 553 for patients who progressed and day 1,424 for those
censored. Keeping censored rows gives 424,721 comparable pairs instead of
183,163; 56.9% of all permissible pairs involve a censored patient. Dropping
them, or regressing on `PROGRESSDAY` directly, throws away more than half the
metric and biases everything toward short follow-up.

## 4. Where the data probably comes from

The description never names the two studies. The fingerprints are specific
enough to make a strong guess, and the guess has practical consequences.

**`STUDYTYPE = 1` — almost certainly COMPLEEMENT-1 (NCT02941926).** Phase IIIb,
open-label, single-arm, ribociclib + letrozole, 3,246 patients, 2016–2022,
sponsored by Novartis. It enrolled men and pre/perimenopausal women, who receive
goserelin. That matches the one structural oddity the Data page bothers to call
out: `THERAPY5` (GnRH analogue, goserelin) is all-zero in train but active in
the trial half of test. A single-arm design also explains why there is no
treatment-arm column anywhere in the schema.

**`STUDYTYPE = 2` — most likely RIBANNA (NCT06311383).** Prospective
non-interventional German study, 2,610 patients, 265 sites, first-line
ribociclib + AI/fulvestrant versus endocrine therapy versus chemotherapy, run
by Novartis Pharmaceuticals. The competition sponsor on the Rules page is
Novartis Pharma GmbH, Nuremberg — the German entity. `THERAPY1` (fulvestrant)
and `THERAPY4` (chemotherapy) varying in train fits a registry with mixed
regimens; COMPLEEMENT-1 gave everyone letrozole.

Treat this as a well-supported hypothesis, not a fact. If it holds, it predicts
the trial half: narrower eligibility, ECOG mostly 0–1, no prior endocrine
therapy for advanced disease, a fixed visit schedule, near-complete records,
`THERAPY2` close to universal, `THERAPY1` close to absent, and a younger skew
because premenopausal women were eligible. Those are testable against the test
set's own feature distributions at rerun time, since the features are given
even though the labels are not.

## 5. The structural trap

Train is one population; scoring is half another. The Data page lists the known
shifts:

- 60 columns (`THERAPY5` + 56 `CMATC_` medication classes + others) are
  constant in train and active for trial patients. A model fitted on train has
  never seen them move.
- `CMCOUNT` quietly changes meaning. In the registry it sums only the 13
  medication classes anyone ever records; with full trial capture it counts
  something larger.
- `QRSINTERV` and `PRINTERV` are always missing for trial patients.
- Visit counts describe the hospital, not the patient. Registry patients have
  1–8 vitals visits by Day 99; 2–23% have no record at all in a given table. A
  trial protocol fixes the schedule.

Adversarial validation is impossible: train has no trial rows to discriminate
against. The best substitute anyone has published is a *stress test*: take the
registry patients who have complete records, resample their visits onto a fixed
protocol grid, inject extra recorded adverse events, blank QRS/PR, and rescore.
Features that rank patients on plain CV but collapse to exactly 0.500 under
stress (visit counts do) are recording habits, not biology.

## 6. What two days of public work has already established

Numbers from the public notebooks and threads, worth not rediscovering:

- **No single feature beats C ≈ 0.57.** The signal is thin and spread out.
  Strong regularisation beats capacity: XGBoost Cox peaks at ~150 rounds and
  gets steadily *worse* at 300 and 600.
- **Model family barely matters.** Ridge Cox, XGBoost Cox and CatBoost Cox land
  within a few thousandths of each other on identical folds. Feature *groups*
  move the score by several hundredths.
- **The 207 sparse adverse-event / history / medication category columns hurt**,
  and hurt most under stress (−0.054 C for ridge under hard stress). They encode
  which events a site happened to record.
- **Prior therapy is the one feature group that helps everywhere**: +0.012 to
  +0.017 C, on plain CV and under every stress variant. The strongest single
  columns are about *timing* — how recently the last prior medication or
  radiotherapy ended, when the first prior line started. Short treatment-free
  interval marks aggressive disease, which is textbook.
- **Trajectory features hurt.** First/min/max/slope over 1–8 noisy visits is
  mostly noise at n = 1,146. Hand-picked summaries survive where whole groups
  do not: worst ECOG plus mean systolic BP added +0.011 C and won 100% of folds
  for ridge. Quality-of-life scores added nothing once the rest was in.
- **Registry-only CV tops out around 0.63–0.65** for careful models, while the
  public board sits at 0.71. That gap is the trial half.
- **The decisive public result.** One author kept their registry predictions
  fixed and swapped only the trial predictions for the dominant public recipe.
  Public score went 0.67 → 0.69. Since the metric averages two C-indexes, a
  +0.02 board move means roughly +0.04 in trial C alone. The same author's
  careful, stress-test-approved model *loses* on trial patients to a wider,
  less disciplined recipe. Their reading: features that are noise on 1–8
  irregular registry visits may be real signal on a fixed protocol schedule
  where every patient is measured identically.

## 7. The leaderboard is mostly noise right now

Forty-nine teams are tied at 0.71 and the board shows two decimals. A published
simulation resampling registry patients at public-test size found the *same*
model scoring anywhere from 0.565 to 0.643 across the middle 90% of draws. A
model genuinely better by 0.006 won only 70% of the time at public size. Only
about 21% of a simulated public medal zone kept its place. Changing fold seeds
alone moves CV by 0.0014–0.021 depending on the model family.

So: public rank today carries close to zero information, and anyone reading
0.0014 CV gains as progress is fitting noise. Rank-blending several families
narrowed the seed spread from 0.021 to 0.008 in one reported run, which is a
reason to blend beyond any accuracy gain.

## 8. My honest read on competing

The good part: 1.16 MB of data, 9-hour CPU notebooks, no GPU arms race, no
pretrained-model advantage, three months, and seven prize slots instead of the
usual three. A careful solo entrant can run the full search space. Domain
reasoning is worth more than compute here, which is unusual and favours anyone
willing to read the oncology literature.

The hard part, stated plainly: **this competition is substantially a lottery.**
Half the score depends on 346 patients from a population you cannot validate
against, measured with a metric that swings ±0.04 on samples this size. The
private board is 65% of ~920 patients, about 373 registry and 225 trial. Even a
genuinely best-in-field model has maybe a coin-flip chance of landing top-7.
Anyone promising you a reliable path to the money is selling something.

That changes what "winning" should mean. I would set the objective as: build a
defensible, well-reasoned solution, publish the reasoning, and treat prize money
as a tail outcome. The transferable value — a clean survival-modelling pipeline,
a registry-to-trial shift framework, a public notebook with your name on it — is
nearly certain. The $5,000 is not.

If you want to maximise the tail anyway, the leverage is not in the registry
half. Everyone is grinding that, CV is available, and it is converging. The
leverage is in the trial half, where nobody can validate, everyone is copying
one public recipe, and a +0.04 trial C swing was already demonstrated by a
single model swap.

## 9. Where I think the edge is

Ranked by expected value per hour, not by how interesting they are.

1. **Treat the trial half as its own problem.** Fit separately, rank within
   study. Reason about it from COMPLEEMENT-1's protocol rather than from
   registry CV, because registry CV demonstrably points the wrong way here.
   Build features that mean the same thing under both recording regimes.
2. **Use the test features you are given.** Labels are hidden; `test.csv` and
   `test/*.csv` are not. At rerun you can compare the trial cohort's feature
   distributions against the registry's and reweight, align, or gate features
   accordingly, entirely inside the notebook, no labels needed.
3. **Mine prior therapy properly.** It is the only group that helps under every
   stress test, and the public work has barely scratched it. Treatment-free
   interval, lines of prior therapy, best response to the last line,
   progression-induced versus other discontinuation, de novo stage IV versus
   relapse, time from initial diagnosis. All of this is established prognostic
   oncology, and the masked encodings preserve consistent semantics across
   train and test.
4. **Match the loss to the metric.** Harrell's C is a pairwise rank statistic
   under censoring. Cox partial likelihood is the natural fit; pairwise ranking
   losses over permissible pairs are the direct fit. The CIBMTR 2025 winners
   factorised the problem — one event classifier, one time-to-event regressor,
   combined into a single ranking — and that generalises here.
5. **Spend your variance budget on evaluation, not models.** Repeated CV across
   many seeds, paired fold differences rather than mean comparisons, bootstrap
   intervals. The published work shows paired differences are the only way to
   see a 0.01 effect on 1,146 patients.
6. **Pick the two final submissions as a hedge**, not as "best and
   second-best". One disciplined, stress-tested model and one wider model that
   does well on the public trial half. They fail in different ways.

## 10. Practical constraints

- Notebook submissions only. `submission.csv`, two columns, `USUBJID` and
  `prediction`, finite numerics, one row per test patient.
- CPU or GPU ≤ 9 hours, internet disabled. Public external data and pretrained
  models allowed.
- 3 submissions per day, 2 final submissions, teams up to 5.
- Entry and team-merger deadline 11 Mar 2027; final submission 18 Mar 2027.
  Accept the rules before 11 Mar or you cannot compete.
- Prize winners must hand over code, a reproducible write-up, and a
  non-exclusive licence to Novartis. Government officials may enter but cannot
  be paid; healthcare professionals need a compliance review first.
- Competition data is competition-use-only and must not be redistributed.

## 11. Open questions the host has not answered

Worth watching, because the answers change the modelling:

- Is progression assessed the same way (RECIST) in both studies? If not, the two
  halves are different targets and the trial/registry gap has a trivial
  explanation.
- Does `PROGRESS = 1` include death without documented progression?
- Were trial assessments on a fixed protocol schedule? (Near-certain yes, but
  confirmation would justify schedule-derived features for that half only.)

The host has confirmed one thing already: information that looks absent —
tumour markers, labs, first response assessment — is partly present under masked
column names. Public probing of the masked blocks has so far found almost
nothing except a weak early-relapse flag from the diagnosis-timing U-shape
(+0.003 C). That is either a dead end or an under-explored one.
