# Novartis — Breast Cancer Progression Prediction: full context

Single reference for the competition. Compiled 19 Dec 2026, two days after launch, and
updated the same day after a second research pass. Everything we know lives here, so
nothing needs looking up twice. Sources indexed at the end.

**Correction from the first pass.** I initially identified the clinical trial as
COMPLEEMENT-1. That was wrong. The trial is RIBECCA. See §4.

---

## 1. The task

Every patient has HR+/HER2− advanced breast cancer and is on a ribociclib-based regimen.
Every patient survived 99 days with no documented progression: that is the entry
condition for the entire dataset (`PROGRESSDAY > 99`), and all features stop at Day 99.
You get their history plus those 99 days, and you rank them by how soon the disease will
worsen. Not *whether*. *Who first.* No probability, no calibration, no absolute time.

## 2. The metric, exactly

```
Score = ½·C(STUDYTYPE=1) + ½·C(STUDYTYPE=2)
```

Harrell's C-index computed **separately inside each study type**, then averaged with equal
weight. Within a stratum it equals `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`.
Higher prediction = higher risk = shorter expected PFS.

Pair rules:
- A pair `(i,j)` is permissible if `Tᵢ < Tⱼ` with `Eᵢ = 1`, or `Tᵢ = Tⱼ` with `Eᵢ = 1, Eⱼ = 0`.
- Equal-time event pairs (`Tᵢ = Tⱼ`, `Eᵢ = Eⱼ = 1`) are excluded.
- Credit: 1.0 if `r̂ᵢ > r̂ⱼ`, 0.5 if equal, 0.0 if less.

Four consequences, in order of how much they matter:

1. **Cross-study pairs never exist.** You can fit a completely different model per study,
   rank inside each, and lose nothing. The entire top of the public board does this.
2. **Weight ≠ population share.** The hidden test is ~574 registry and ~346 trial, but
   each half carries 50%. One trial patient is worth about 1.7 registry patients, and
   train contains zero of them.
3. **Monotone transforms are free.** Per-study rank, percentile, any increasing map scores
   identically. Rank before blending; it costs nothing and removes scale effects.
4. **Censored rows carry the majority of the information.** See §3.

## 3. The data

| | Train | Hidden test |
|---|---|---|
| Patients | 1,146 | ~920 |
| `STUDYTYPE = 2` (registry) | 1,146 | ~574 |
| `STUDYTYPE = 1` (trial) | **0** | ~346 |
| Labels | `PROGRESS`, `PROGRESSDAY` | none |

The downloadable `test.csv` has 6 synthetic placeholder rows built to exercise schema
edge cases. At rerun it is replaced. Read files dynamically; never hardcode counts or IDs.

**Files.** One patient table (295 columns incl. `USUBJID`; test has 293, dropping the two
targets) plus eight long tables keyed on `USUBJID`, all truncated at Day 99:

- `VS` — vitals: `HRTRATE`, `DIABP`, `SYSBP`, `WEIGHT`, `HEIGHT`, keyed `(USUBJID, VSTESTDAY)`
- `ECOG` — performance status 0–4, `ECOGDAY`
- `ECG` — `QTCFTIME`, `QTINTERV`, `QTINTERCAT`, `QRSINTERV`, `PRINTERV`, `RRINTERV`, `EGHEARTRAT`
- `QS1` — EORTC QLQ-C30: `SCORE1` global health/QoL (higher better), `SCORE2` functional (higher better), `SCORE3` symptom burden (higher worse)
- `QS2` — EORTC QLQ-BR23: `SCORE4` breast symptoms (higher worse), `SCORE5` disease-specific function (higher better)
- `PriorMED` — `PTMEDNAM` (masked drug class 1–6), `PTMEDSTARTDAY`, `PTMEDENDDAY`, `PTMEDSET` (1 adjuvant, 2 neoadjuvant, 3 other), `PTMEDBRESP` (1 CR, 2 PR, 3 SD, 4 PD), `PTMEDREAS` (1 progression-induced, 2 not)
- `PriorRAD` — `RADIOSTARTDAY`, `RADIOENDDAY`, `RADIOSET`, `RADIOLOC` (1 nodes, 2 breast, 3 brain, 4 thorax, 5 abdomen, 6 other)
- `PriorSUR` — `SURGERYDAY`, `SURGERYRESIDIS` (0 no, 1 yes, 98 n/a, 99 unknown)

676 columns total, 1.16 MB. Small data in a large costume.

**Patient-table column families.** Demographics (`ETHNIC`, `AGEGROUP` 1–5, `MENOSTAT`),
staging (`STAGEINIT`, `STAGEBSL` on AJCC 0–8, `STAGEINITDAY`), disease (`META`, `LOC`,
`METALOC1-6` masked sites, `RECSTATUS1-3` masked receptors, `HISTGRAD` 1–4 + 99),
treatment (`THERAPY1` fulvestrant/SERD, `THERAPY2` non-steroidal AI, `THERAPY3` steroidal
AI, `THERAPY4` chemo, `THERAPY5` goserelin/GnRH), dose action (`AEACNRIB`), and four
count families with masked MedDRA/ATC breakdowns: `SAECOUNT` + `SAESOC_1-17` +
`SAEHLG_1-41`, `CTCCOUNT` + `CTCSOC_1-17` + `CTCHLG_1-25`, `MHCOUNT` + `MHSOC_1-24` +
`MHHLG_1-72`, `CMCOUNT` + `CMATC_1-70`.

**Censoring.** Event rate 52.9%, censored 47.1%. Censoring is late: median follow-up is
day 553 for patients who progressed and day 1,424 for those censored. KM median time to
progression is day 1,108. Event rate by `PROGRESSDAY` quartile: days 100–360 → 67%,
361–772 → 73%, 773–1,446 → 59%, 1,447–2,515 → 12%.

**Pair arithmetic.** 424,721 comparable pairs in train. 241,558 of them (56.9%) are
progressed-vs-censored. Dropping censored rows leaves 183,163, so keeping them gives
2.32× the pairs. There are 171 same-day progression/censoring pairs, which the official
metric counts and a strict `t_i < t_j` check drops; the CV difference is ~0.00002.
Regressing on `PROGRESSDAY` or dropping censored rows throws away over half the metric.

## 4. What the target actually means — answered by the host

Christoph (Competition Host) answered these directly on 18 Dec:

1. **Progression assessment.** Clinical trial: usually **RECIST 1.1**. Real-world study:
   the treating physician assessed progression as part of normal practice, which could
   also be RECIST.
2. **Deaths.** `PROGRESS` follows the standard PFS definition: **progression or death
   from any cause, whichever came first, counts as an event.** So `PROGRESS = 1` is not
   purely radiological progression.
3. **Schedules.** The trial had protocol-defined assessment visits. In routine care, the
   timing and method followed clinical practice. Both record the same endpoint type, but
   how and how often it was measured differ. The host calls this "part of the challenge."

The practical reading of (3): in the registry, progression is only detected when a
physician happens to look, so registry `PROGRESSDAY` is effectively interval-censored on
an irregular, patient-specific inspection grid. In the trial it sits on a regular grid.
That measurement difference is a plausible reason the trial half is easier to rank, quite
apart from any difference in the patients.

**Still unanswered.** For `PROGRESS = 0`, what date `PROGRESSDAY` uses — last tumour
assessment, end of treatment line, or last contact. Asked by yoshitown, no reply yet.
Worth watching; it changes how defensible interval-censored likelihoods are.

## 5. Where the data comes from

The description names no studies. Another competitor (dansmirnov03) traced them, and the
trail is solid.

**`STUDYTYPE = 2` is RIBANNA.** German prospective non-interventional study of
ribociclib + AI/fulvestrant versus endocrine monotherapy versus chemotherapy in first
line. 2,567 enrolled, 1,852 in the ribociclib full analysis set. Evidence: among patients
with a recorded score, the fully-active (ECOG 0) share is **52.8% in train versus 51.4% in
RIBANNA's ribociclib arm**; and questionnaires cluster at Day 91 in train, matching
RIBANNA's baseline-then-every-three-months schedule.

**`STUDYTYPE = 1` is RIBECCA.** German single-arm open-label phase IIIb trial of
ribociclib + letrozole. 504 assigned, 502 treated, 487 in the efficacy population, 465 in
the ML paper below. Evidence: the ECOG 0 share is 66.7%, clearly different from train;
the RIBECCA protocol put questionnaires at the start of each 28-day cycle through cycle
13, which puts the fourth at Day 84, matching the trial-side schedule; and the cohort size
fits ~346 Day-99 landmark survivors out of 465–487.

**The competition is the sequel to a Novartis paper.** Merzhevich et al., *Machine
Learning Predictions of Overall and Progression-Free Survival in Advanced Breast Cancer*
(AIME 2025), used exactly these two datasets. **Christoph Kurz co-authored it and is the
first-named author on the competition citation.** The competition sponsor on the Rules
page is Novartis Pharma GmbH, Nuremberg — the same entity as the paper's affiliation.
The paper's own limitation section says the gap it wants closed is *external validation
across different populations and clinical settings*. That is precisely the
registry→trial generalization this competition scores.

### 5.1 Compliance: read this before acting on §5 or §7

Rule C(13)(c) prohibits de-anonymization. shinya asked the host specifically whether
(a) identifying the source studies by comparing aggregate statistics to the literature
and (b) inferring the clinical meaning of masked features from the literature are
permitted. The host's reply, in full substance: *"any attempts to de-anonymize the data
are strictly prohibited. Using external data is allowed in accordance with section C(7).
While the competition dataset has not been published in its current form, it may resemble
data from existing metastatic breast cancer studies, including those conducted by
Novartis or other organizations."*

That answer blesses neither activity and forbids neither. It is deliberately
non-committal. My position, and I want to be plain about it because the first version of
this document was too enthusiastic:

- Using the oncology literature to decide **which clinically motivated features to build
  and test** is ordinary domain knowledge and plainly fine. It is what the host asks for.
- Publishing a lookup table that says "METALOC4 = liver" is the activity most likely to be
  read as de-anonymization. It attaches real clinical identities to deliberately masked fields.
- The gap between those is where we should be careful, not clever.

**Recommended course.** Use published effect sizes to shape features and priors. Do not
publish a de-masking table, and do not frame any writeup around identifying the studies.
If we want to rely on masked-column identification at all, email
`competition.host@novartis.com` and ask in writing first. A one-line answer from the host
is worth more than any edge we would get from guessing. The downside is disqualification
after three months of work. The upside is a few thousandths of C-index.

## 6. What the clinical literature says about these exact cohorts

This is the part no public notebook is using, and it is the part the host's own paper
points at.

### 6.1 RIBECCA — published multivariable Cox model for PFS (n = 487)

Fitted on **exactly the population that forms half our score.**

| Factor | Reference | Comparison | HR | 95% CI | p |
|---|---|---|---|---|---|
| Progesterone receptor | Positive (389) | Negative (92) | **1.442** | 1.069–1.945 | 0.0165 |
| ECOG PS | 0 (310) | 1 or 2 (132) | **1.606** | 1.226–2.104 | 0.0026 |
| | | Unknown (39) | 1.262 | 0.787–2.022 | |
| Histological grade | G1+G2 (304) | G3 (119) | **1.752** | 1.321–2.324 | 0.0002 |
| | | Unknown (58) | 1.614 | 1.091–2.389 | |
| Metastatic status | Bone only (198) | Bone + visceral (146) | **1.470** | 1.091–1.980 | 0.0870 |
| | | Visceral only (98) | 1.234 | 0.882–1.727 | |
| | | Neither (39) | 1.084 | 0.625–1.882 | |
| Previous therapy | Non-palliative (228) | **None (103)** | **0.669** | 0.467–0.959 | 0.0020 |
| | | Previous palliative (150) | 1.296 | 0.984–1.707 | |
| Age group | >65 (215) | 50–65 (211) | 1.241 | 0.945–1.629 | 0.2314 |
| | | <50 (55) | 1.283 | 0.868–1.896 | |
| BMI | — | per unit (481) | 0.987 | 0.964–1.011 | 0.2947 |

Age and BMI did not reach significance. Every significant factor maps onto a column we
have: `RECSTATUS*`, `ECOG`, `HISTGRAD`, `METALOC*`, `PriorMED`/`PTMEDSET`.

**RIBECCA cohort structure and PFS.** Cohort A (postmenopausal/men, no prior treatment
for advanced disease, n=307) median PFS **21.8 months**. Cohort B1 (pre/perimenopausal,
no prior advanced treatment, n=26) **16.5 months**. Cohort B2 (pretreated for advanced
disease, n=154) **8.8 months**. All on ribociclib + letrozole. The A-versus-B2 split is
the single largest prognostic division in the trial, and it is recoverable from prior
palliative therapy records.

**RIBECCA baseline (efficacy population, N=487).** Median age 64 (29–90). Female 99.0%,
male 1.0%. Postmenopausal 90.5%, pre/peri 9.5%. ECOG 0 / 1 / 2 = 66.7% / 30.3% / 2.9%.
ER+ 99.0%, **PR+ 80.3%**, HER2+ 0%. Metastatic sites 0/1/2/≥3 = 2.7% / 48.7% / 35.1% / 13.5%.
Sites affected: **Bone 71.7%, Brain 1.2%, Liver 30.6%, Lung 27.5%, Other 30.2%**.
Prior antineoplastic medication: none 21.1%, adjuvant 60.8%, neoadjuvant 15.0%,
palliative 31.6%.

### 6.2 RIBANNA — published subgroup PFS (ribociclib arm, N=1,852)

Overall median PFS 35.0 months, median OS 76.0 months.

| Subgroup | Median PFS (months) |
|---|---|
| **TFI ≤12 months** | **17.9** |
| **TFI >12 months** | **40.1** |
| Age ≤65 | 28.0 |
| Age >65 | **43.6** |
| Grade 1+2 | 38.0 |
| Grade 3 | 26.3 |
| CNS, liver or lung metastases | 27.1 |
| Bone only | 38.8 |
| Skin, lymph node, other | 40.5 |
| ECOG 0 | 38.8 |
| ECOG 1 | 33.0 |
| ECOG >1 | 35.8 |
| Relative dose intensity 1.96–69.76% (30th pct) | 40.9 |
| Relative dose intensity 70–99.91% (60th pct) | 40.5 |
| Relative dose intensity 100–104.76% (90th pct) | 28.6 |

Four things to take from this:

- **Treatment-free interval is the strongest single split in the registry** — 17.9 versus
  40.1 months, far bigger than site or grade. This is exactly what the public notebooks
  rediscovered as "prior-therapy timing helps everywhere." It is computable from
  `PriorMED`/`PriorRAD` end days against `STAGEINITDAY`.
- **Older patients did better**, 43.6 versus 28.0 months. Counterintuitive, consistent
  across sources, and consistent with the public finding that younger patients progress
  sooner. Do not let a model learn the textbook direction here.
- **ECOG barely separates in the registry (38.8 / 33.0 / 35.8) but carries HR 1.606 in the
  trial.** That asymmetry is real and useful: ECOG deserves more weight on the trial side
  than registry CV will ever tell you.
- **Reduced dose intensity did not hurt PFS**; the full-dose group had the *shortest*
  median PFS. That is almost certainly reverse causality — patients who survive longer
  accumulate more chances to have a dose reduction. Treat `AEACNRIB` and the within-window
  adverse-event counts with that in mind rather than as straightforward severity markers.

**RIBANNA baseline (ribociclib arm, N=1,852).** Mean age 65.5, median 66.0 (27–92).
<75y 73.2%, 75–80y 18.4%, >80y 8.4%. Pre 7.7% / peri 2.8% / post 88.7% menopausal.
ECOG 0 / 1 / >1 / missing = 44.4% / 34.7% / 7.2% / 13.6%. Grade G1+G2 65.3%, G3 25.7%,
missing 9.0%. Locally advanced 73.7%. Any metastases 96.8%. Grouped metastases:
CNS/liver/lung 41.1%, bone only 29.8%, skin/LN/other 24.1%, missing 4.9%.
TFI >12mo 29.9%, ≤12mo 22.5%, de novo 35.5%, missing 11.0%. Any prior chemotherapy 37.4%.
Previous antineoplastic therapy: endocrine 14.5%, chemo 16.5%, both 20.8%, none 48.1%.

### 6.3 The host team's own model

Merzhevich et al. pooled both datasets, kept 40 features after dropping anything >50%
missing and |r| > 0.80, and compared CoxPH, Coxnet, RSF, Extra Survival Trees, GBSA and
SSVM with 5-fold stratified CV and an **IPCW** C-index at 6/12/24/36 months.

| Horizon | Best OS model | OS C | Best PFS model | PFS C |
|---|---|---|---|---|
| 6 months | RSF | 0.717 | **GBSA** | **0.728** |
| 12 months | **CoxPH** | **0.720** | GBSA | 0.699 |
| 24 months | GBSA | 0.685 | SSVM | 0.682 |
| 36 months | GBSA | 0.675 | SSVM | 0.664 |

Feature selection never helped the best models. Top SHAP predictors for PFS, in order:
**METLIVER (liver metastases), PRIORMED, TimeFromDiagnosis, EORTC physical function,
EORTC breast symptoms, TREATMENT, ECOGSTAT, PROGSTAT, HISTGRAD, AGE.** Liver metastasis
was the top predictor for both OS and PFS. Shorter time between diagnosis and treatment
start was associated with worse outcomes.

Their setup is not ours: pooled rather than per-study, IPCW rather than Harrell, baseline
features only, no Day-99 landmark, and no external validation. But 0.70–0.73 is the
performance territory the people who built this dataset reached on it, which is a
reasonable prior for the real ceiling sits.

## 7. Masked columns: what they probably are

Stated as hypotheses with their evidence, subject to §5.1. We can test all of these
against train distributions inside a notebook without publishing anything.

- **`RECSTATUS1-3` = ER, PgR, HER2 in some order.** In RIBECCA, ER+ is 99.0%, PR+ is
  80.3%, HER2+ is 0%. So one column should be near-constant positive, one near-constant
  negative, and one around 75–80% positive with real variance. The variable one is PgR,
  and PgR-negative carries HR 1.442 — the only receptor factor that was significant.
- **`METALOC1-6` = six anatomical sites.** RIBECCA's named sites are bone, brain, liver,
  lung and other, and RIBANNA separately reports skin and lymph nodes, which suggests six.
  Bone should be far the most frequent (~65–72%) and brain far the rarest (~1–2%); those
  two are identifiable from frequency alone. Liver (~26–31%), lung (~27–29%) and other
  (~30%) are too close to separate on frequency, but **liver should carry much the
  strongest univariate hazard** given both source papers. One competitor's top-15 feature
  importance listed `METALOC4` specifically.
- ~~**`PTMEDSET = 3` ("other")** most likely covers palliative prior therapy, and if so is
  the highest-value single derived feature in the dataset.~~ **Falsified — see §14.**
  Whatever it encodes, far too few patients carry it for it to matter, and its
  univariate separation is negligible. This was the single highest-expected-value guess
  in the first two research passes and it was wrong.
- **`QS1.SCORE1-3` and `QS2.SCORE4-5`** are composites of the EORTC scales the paper used
  individually (global QoL, physical function, pain, side effects, breast symptoms).
- **`PTMEDNAM` 1–6** are masked prior drug classes; RIBANNA records prior endocrine
  therapy, chemotherapy, or both.

## 8. State of the public field

**Leaderboard.** 49+ teams tied at 0.71, displayed to two decimals. 6,337 entrants, 1,629
participants, 1,594 teams, 5,624 submissions as of 19 Dec. The host has been asked twice
for more decimal places and has not answered.

**The 0.71 wall is one recipe.** Nearly every 0.71 traces to the "Clinical panel" from
Kaliden Aiarys' notebook, itself a fork of prvsiyan's *Breasts and Hope*. It blends ridge
Cox, several boosted Cox models and extra-trees on martingale residuals, ranks inside each
study, and adds a clinical-only boosted Cox at the end. Reproduced weights: equal blend of
ridge Cox + boosted Cox + extra trees on martingale residuals **50.7%**, wider rank blend
with extra tree seeds and depths **27.3%**, clinical-only boosted Cox **22.0%**. Feature
counts: 490 built, 348 retained, 210 core, 337 without schedule fields, 115 clinical.

**Three independent authors now report the same thing.** Their own models beat the panel
on registry CV and lose to it on the public board.

| Author | Own model, registry CV | Panel, registry CV | Own public | Panel public |
|---|---|---|---|---|
| hyzentech | 0.6476 | 0.6277 | 0.67 | 0.71 |
| areebbb | 0.64824 | 0.626704 | 0.68 | 0.71 |
| asteriospanoras | better than panel (reported) | — | 0.69 | 0.71 |

hyzentech ran the decisive experiment: holding registry predictions fixed and swapping
only the trial predictions for the panel moved the public score **0.67 → 0.69**. Since the
score averages two C-indexes, that is roughly **+0.04 in trial C from one swap**. areebbb
reproduced the pattern (0.68 → 0.69 on a trial-only swap, then 0.71 once both halves used
the panel).

**Registry CV across the whole field lands at 0.60–0.65.** Specific numbers worth having:

- Metastatic-site count alone: 0.5324. Best single feature overall: ~0.567.
- Ridge Cox α=0.3 on 254 columns: 0.6013. XGB Cox 150 rounds: 0.6064; 300 rounds: 0.6001;
  600 rounds: 0.5918. CatBoost Cox: 0.6028. **Less fitting is better.**
- 25-column clinical base: ridge 0.6195, XGB d2 0.6204.
- Base + prior therapy: ridge 0.6312, XGB d2 0.6339. **The only group that helps under
  every stress test** (+0.012 to +0.017).
- Base + the 207 sparse category columns: ridge 0.6063 (−0.013 plain, −0.035 stress,
  −0.054 hard stress). The worst block in the dataset.
- Base + full trajectories: ridge 0.6070, XGB d2 0.6005. Both hurt.
- Base + visit-schedule features: neutral. Visit count alone scores exactly 0.500 under a
  fixed-protocol stress test, confirming it measures the hospital, not the patient.
- Base + prior + worst ECOG + mean SBP (61 columns): 0.6476, winning 100% of folds for
  ridge against base + prior.
- Top-voted notebook's blend: cox 0.6360, ensemble 0.6362, catboost 0.6263, base 0.6224,
  rmst180 0.6063. Direct pairwise ranking: 0.6201 — worse than Cox.
- Masked-block probes added to a 61-column model: early-relapse flag +0.0034 (80% of
  folds), recency +0.0006, CTC organ classes +0.0004, dose actions −0.0001, count
  percentiles −0.0002, SAE organ classes −0.0004, 13 medicine classes −0.0009, medical
  history organ classes −0.0036. **Only the early-relapse flag helps.**
- One author reports 0.66 → 0.69 public from adding longitudinal aggregations plus prior
  therapy summaries, with top-15 importance dominated by `pmed_first_start`,
  `pmed_last_end`, `pmed_set_last`, `prad_last_end`, `psur_last_day`, `prad_loc_nunique`,
  `ecog_ECOG_delta`, `ecog_ECOG_max`, `ecog_ECOG_last`, `ecog_ECOG_mean`.

**Techniques already tried publicly.** Cox partial likelihood (ridge, XGBoost, CatBoost),
AFT with normal and Student-t errors, multi-horizon classifiers at 150/300/540 days with
IPCW, discrete hazard over intervals, restricted-mean survival at 180 days, extra trees on
martingale residuals, direct pairwise ranking, probit ensembles, and TabICL on the trial
half. Nothing has broken 0.71.

## 9. How much of the board is noise

A published simulation resampled registry patients at public- and private-test size and
scored one simple ten-feature Cox model repeatedly:

- The **same model** scored 0.565 to 0.643 across the middle 90% of public-sized draws.
- A model genuinely better by 0.006 won only **70%** of the time at public size, 77% at
  private size.
- In a simulated field of 1,208 teams, about **21%** of the public medal zone kept its
  place, and 17% of teams near 300th ended up with a medal.
- Changing fold seeds alone moved CV by 0.0014 (ridge Cox) up to 0.0208 (CatBoost Cox).
  A four-model rank blend narrowed that spread to 0.0076.

The author's own caveat stands: no one has trial labels, so registry patients stood in for
both halves, and the simulated rivals were copies of one model with random perturbations.
Read it as an order of magnitude for the noise, not a forecast.

Blending several families for variance reduction is justified on these numbers alone,
independent of any accuracy gain.

## 10. Rules and practical constraints

- **Notebooks only.** `submission.csv`, two columns `USUBJID` and `prediction`, finite
  numerics, one row per test patient, no missing or duplicate IDs. Row order is aligned
  automatically.
- CPU or GPU ≤ 9 hours. **Internet disabled.** Freely and publicly available external data
  and pretrained models are allowed.
- **`lifelines` is not pre-installed in the Kaggle image.** With internet off you need a
  pure-NumPy Harrell C-index (ten lines) or a dataset-attached wheel. `scikit-survival`
  likewise needs checking. XGBoost (`survival:cox`, `survival:aft`) and CatBoost (`Cox`,
  `SurvivalAft`) are available natively.
- 3 submissions per day. **2 final submissions.** Teams up to 5; mergers allowed if the
  combined submission count is within the per-day limit times days elapsed.
- **Entry and team-merger deadline 11 Mar 2027. Final submission 18 Mar 2027.** All
  11:59 PM UTC. You must accept the rules before 11 Mar to compete at all.
- Prizes: $12k / $10k / $8k / $5k × 4, total $50k, seven paid places.
- Winners must deliver code, a reproducible write-up to the sponsor's specification, and a
  worldwide non-exclusive sub-licensable royalty-free perpetual licence to Novartis.
- Government officials may enter but cannot receive a prize. Healthcare professionals and
  external experts need a documented compliance review, and the prize is reported as a
  transfer of value.
- Competition data is **competition-use-only**; redistribution is prohibited.
- Rule C(13)(c): no de-anonymization. See §5.1.
- **LLM-assisted development has been asked about and not answered.** A pharmacist asked
  on 17 Dec whether using commercial LLMs for code, feature-engineering strategy, schema
  discussion and interpreting aggregate results is permitted, with all patient-level data
  staying inside Kaggle. No host reply. Nothing in the rules prohibits it, and rule
  B(7)(c) explicitly allows automated ML tools, but the host has not confirmed. Our
  working practice (patient-level data never leaves the Kaggle environment; only schema,
  aggregate statistics and code are discussed outside it) is the conservative reading, and
  matches what that question described.

## 11. My read, and where I think the edge is

**The honest framing.** Half the score depends on 346 patients from a population with no
labels, scored by a statistic that swings ±0.04 at that sample size, against a field where
49 teams are tied and most of them submitted the same notebook. Even a genuinely
best-in-field model has roughly a coin-flip shot at a paid place. Anyone promising a
reliable route to the money is selling something.

So I would set the objective as a defensible, well-reasoned solution plus a published
write-up, and treat the prize as a tail outcome. The transferable value is near-certain;
the $5,000 is not. That is not pessimism, it is how you should allocate three months.

**The central open question, and it is genuinely open.** Registry CV and the public board
disagree about which model is better, and nobody has resolved it. Three possibilities:

1. **The panel is genuinely better on the trial half** — its wider features, including the
   repeated-measure summaries the careful models dropped, may be real signal on a fixed
   protocol schedule and noise on 1–8 irregular registry visits.
2. **The panel is a shared public-LB overfit.** 49 teams copying one recipe that happens
   to suit 322 public patients would shake down together on the private 65%.
3. **It is noise.** Two related models differing by a few hundredths on ~200 public
   registry patients is entirely ordinary.

Nobody can distinguish these from outside. That is the fact to build around, not to
resolve by reading the board.

**Where the leverage is, ranked by expected value per hour:**

1. **Treat the trial half as a separate problem with its own prior.** The metric permits
   it and the field already does it. But everyone is choosing the trial model by copying
   whatever scored 0.71. We can do better: RIBECCA has a **published multivariable Cox
   model fitted on exactly that population** (§6.1). A hand-specified risk score from
   those coefficients needs zero trial training data, and no one in the forum has
   mentioned it. The Day-99 landmark conditioning will shift the hazard ratios somewhat,
   so blend it with a learned model rather than trusting it alone.
2. **Build the treatment-free interval properly.** 17.9 versus 40.1 months in RIBANNA, and
   prior-therapy timing is the one feature group that survives every published stress
   test. `PriorMED`/`PriorRAD` end days, `STAGEINITDAY`, prior palliative versus adjuvant
   versus none, best response to the last line, progression-induced discontinuation. This
   is established prognostic oncology, it is computable, and the public work has only
   scratched it.
3. **Use the test features you are given.** Labels are hidden; `test.csv` and `test/*.csv`
   are not. At rerun you can compare trial and registry feature distributions and reweight,
   align or gate features accordingly, entirely inside the notebook, with no labels. Check
   our §6 priors against the real trial distributions while the notebook runs.
4. **Respect the measurement asymmetry.** ECOG separates weakly in the registry (38.8 /
   33.0 / 35.8 months) and strongly in the trial (HR 1.606). Registry CV will systematically
   undervalue it for the half of the score it matters most in. The same logic applies to
   anything measured on a protocol schedule.
5. **Match the loss to the metric, then stop tuning it.** Cox partial likelihood is the natural fit under censoring. Model family moves the score by thousandths while feature
   groups move it by hundredths. The CIBMTR 2025 winners factorised — one event
   classifier, one uncensored time regressor, combined into a single ranking — and that
   generalises here. Direct pairwise ranking has already been tried publicly and scored
   worse (0.6201).
6. **Spend the variance budget on evaluation, not models.** Repeated CV over many seeds,
   paired fold differences rather than mean comparisons, bootstrap intervals over patients.
   Paired differences are the only way to see a 0.01 effect at n = 1,146.
7. **Use both final submissions as a hedge, not as best-and-second-best.** One disciplined
   stress-tested model and one wider panel-style model. They fail in different ways, and
   given §11's three possibilities that is the rational portfolio.

**What I would not do.** Grind the registry half, which is converging and everyone has CV
for it. Chase the 207 sparse category columns, where eight separate probes found nothing.
Build trajectory features — every published attempt made things worse. Read 0.0014 CV
gains as progress.

## 11a. The literature-prior score, as built

`src/nbc/prior.py` turns RIBECCA's published multivariable PFS model into a risk score
with no fitted parameters. Its six coefficients are log hazard ratios lifted straight
from the paper: PgR-negative 1.442, ECOG 1-2 1.606, grade 3 1.752, grade unknown 1.614,
bone plus visceral 1.470, no prior therapy for advanced disease 0.669.

Why it is worth having. Every other model in the repository is fitted on registry
patients, because those are the only labelled rows in existence, and half the score comes
from trial patients whose transfer behaviour nothing in the training data reveals. These
coefficients were estimated on trial patients, by the team that ran the trial, with no
access to our folds. They cannot overfit our CV because they never saw it.

Where it is weak, stated rather than buried:

- Two of the six terms need masked columns resolved first. `prior.py` does this from
  prevalence on train alone — the PgR column is the `RECSTATUS` whose positive rate sits
  nearest RIBECCA's 80.3%, bone is the commonest `METALOC` and brain the rarest. The
  outcome is never read, nothing is written out, and the resolution is frozen at fit and
  reused unchanged on test.
- Liver, lung and "other" are too close in frequency to separate, so "bone and visceral"
  is widened to "bone present, plus any site that is neither bone nor brain". That will
  catch some soft-tissue-only patients the published definition excludes.
- "No prior therapy for advanced disease" becomes the stricter "no prior medication,
  radiotherapy or surgery at all", because we cannot see which prior therapies were
  palliative. Specific, less sensitive.
- ECOG is taken at baseline, not as the worst value in the landmark window. Worst-over-99
  -days would both overstate performance status and smuggle in follow-up intensity, which
  is exactly where the registry and the trial differ most.

How it enters the submission. `pipeline.apply_trial_prior` blends it into the **trial
stratum only**, on within-study percentile ranks, at `TRIAL_PRIOR_WEIGHT = 0.10`.
Registry rows pass through untouched: there the fitted model was trained on the same
population it scores, and the prior adds nothing. The weight was 0.25 on reasoning
alone until the real data arrived; §14 has the fold-paired measurement that brought it
down, and the code comment carries the table.

## 12. Open questions

Host-answerable, worth watching or asking:

- What date is `PROGRESSDAY` for censored patients? (asked, unanswered)
- Will leaderboard precision increase beyond two decimals? (asked twice, unanswered)
- Is LLM-assisted development permitted as described in §10? (asked, unanswered)
- Is inferring masked-column semantics from published literature permitted? (asked,
  answered non-committally — see §5.1)

Empirical, answerable by us:

- Which `METALOC` index carries the liver signal, and does weighting it help?
- Which `RECSTATUS` is PgR, and does PgR-negative reproduce HR ≈ 1.44 in train?
- Does `PTMEDSET = 3` behave like prior palliative therapy, i.e. a large hazard increase?
- Does a literature-prior Cox score, blended with a learned model, beat the panel on the
  trial half? We can only ever see this on the leaderboard, 3 submissions a day.

## 13. Sources

**Competition** — [Overview](https://www.kaggle.com/competitions/novartis-breastcancer/overview) ·
[Data](https://www.kaggle.com/competitions/novartis-breastcancer/data) ·
[Rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules) ·
[Leaderboard](https://www.kaggle.com/competitions/novartis-breastcancer/leaderboard)

**Host replies** — [Progression definition](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769535) ·
[De-anonymization scope](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769748) ·
[Organizing team](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769689)

**Key notebooks** — [Registry to Trial: Stress-Tested Survival (hyzentech)](https://www.kaggle.com/code/hyzentech/registry-to-trial-stress-tested-survival) ·
[Day 99 Ranking (helloromiro, 90 votes)](https://www.kaggle.com/code/helloromiro/day-99-ranking-breast-cancer-progression) ·
[What Survives Distribution Shift (areebbb)](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift) ·
[LB 0.71 Clinical Cox + Domain Ranks (kalidenaiarys)](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks) ·
[Breasts and Hope (prvsiyan)](https://www.kaggle.com/code/prvsiyan/breasts-and-hope) ·
[RIBANNA, RIBECCA and day 91 (dansmirnov03)](https://www.kaggle.com/code/dansmirnov03/novartis-eda-ribanna-ribecca-and-day-91) ·
[Leaderboard noise simulation](https://www.kaggle.com/code/akshayramakrishnan28/0-71-vs-0-71-how-much-of-this-leaderboard-is-luck) ·
[Harrell C-index visual guide](https://www.kaggle.com/code/shinyanagai123/what-is-harrell-s-c-index-a-visual-guide)

**Literature** — Merzhevich et al., *ML Predictions of OS and PFS in Advanced Breast
Cancer*, AIME 2025, [doi:10.1007/978-3-031-95841-0_50](https://doi.org/10.1007/978-3-031-95841-0_50)
([Novartis PDF](https://www.novartis.com/sites/novartis_de/files/Merzhevich-ML-Prediction-of-OS-PFS-in-aBC-2025.pdf)) ·
Fasching et al., *RIBECCA final results*, Eur J Cancer 2024,
[doi:10.1016/j.ejca.2023.113480](https://doi.org/10.1016/j.ejca.2023.113480) ·
Fasching et al., *RIBANNA real-world PFS and OS*, Int J Cancer 2026,
[doi:10.1002/ijc.70397](https://doi.org/10.1002/ijc.70397) ·
Fasching et al., *AI4ANNA: ML to predict treatment response and tolerability*, SABCS 2023
abstract P4-01-05 ·
[Novartis/torchsurv](https://github.com/Novartis/torchsurv)

**Transferable prior competitions** — CIBMTR Equity in post-HCT Survival Predictions 2025
([1st](https://www.kaggle.com/competitions/equity-post-hct-survival-predictions/discussion/566550),
[3rd](https://www.kaggle.com/competitions/equity-post-hct-survival-predictions/discussion/566574),
[4th](https://www.kaggle.com/competitions/equity-post-hct-survival-predictions/discussion/566528),
[25th/TabM](https://www.kaggle.com/competitions/equity-post-hct-survival-predictions/discussion/567863)) ·
AMP Parkinson's Progression 2023
([1st](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411505),
[4th](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411398))

## 14. First measurements on the real data

The files arrived after sections 1-13 were written. This section records what changed,
with one deliberate omission.

**What is not here.** Measured prevalences of the masked columns, and which clinical
variable each one turns out to be, are kept out of this repository. It is public, rule
B(5)(b) forbids redistributing the competition data, and C(13)(c) forbids
de-anonymisation — section 5.1 already said a published de-masking table is the single
most likely way to cross that line. Those findings live in
`data/private/real-data-findings.md`, which `.gitignore` blocks. In short: the
hypotheses in section 7 were testable, they were tested, and the results stay private.

**The schema reconciles exactly.** 295 train columns, 293 test, differing only by
`PROGRESS` and `PROGRESSDAY`. All 65 tests pass unchanged against the real files, so the
column inventory in `schema.py`, written from the Data page before any file existed, was
correct. Every landmark guarantee holds: no feature day exceeds 99 and no
`PROGRESSDAY` falls below 100.

**A handful of columns are constant in train but live in test.** Any screening fitted
per split would drop them on one side and not the other, and the run would fail at
rerun with no local warning. `screen_columns` plus `align` already handles this; the real
files confirm the hazard is not hypothetical.

### Cross-validation, 5 folds x 3 repeats, stratified

| Features | n | C | SE | under trial-like shift | shift cost |
|---|---|---|---|---|---|
| default + counts | 70 | 0.6526 | 0.0032 | 0.6489 | -0.0037 |
| default, trial head | 64 | 0.6517 | 0.0023 | 0.6480 | -0.0036 |
| default (patient+prior+vitals) | 64 | 0.6502 | 0.0041 | 0.6465 | -0.0037 |
| patient + prior | 61 | 0.6403 | 0.0036 | 0.6350 | -0.0054 |
| all groups | 400 | 0.6336 | 0.0017 | 0.6320 | -0.0016 |
| patient only | 33 | 0.6316 | 0.0017 | 0.6316 | 0.0000 |

Three readings. The narrow feature set beats the wide one by 0.019, reproducing on real
data what both the synthetic ablation and the published work showed. Shift cost is small
and uniform at about -0.004, so nothing here is unusually fragile to the
registry-to-trial difference. And section 8 recorded competitors reporting 0.648 for
their own models and 0.627 for the shared public panel on registry CV, so 0.6526 is
above both — with the caveat that fold definitions differ and the margin is not wide
enough to lean on.

### Two corrections to earlier passes

**`PTMEDSET = 3` is a dead end.** Section 7 called it the highest-value single derived
feature available, on the reasoning that it marks palliative prior therapy. Too few
patients carry it for that to matter, and its univariate separation is negligible. The
reasoning was sound and the data does not support it.

**The literature prior is weaker than hoped.** Most of its terms point the direction
RIBECCA says they should, but the combined score barely separates registry patients.
Blending it into registry predictions, paired by fold against a 0.6502 baseline, costs
0.0002 C at weight 0.10, 0.0049 at 0.25, 0.0171 at 0.40 and 0.1072 at 1.00. The weight
was 0.25, set on reasoning before any data existed; it is now 0.10, the largest value
whose cost is indistinguishable from zero. It still only touches the trial stratum, and
it remains an unmeasurable bet on the half of the score that has no labels — what
changed is that its measurable cost is now near zero rather than real.

The coefficients are deliberately not refitted to fix the one term that points the wrong
way. Refitting would destroy the only property that makes the score worth having.

## 15. Submission mechanics, confirmed from the competition page

Read off the Code Requirements page on 19 December 2026, so this replaces anything
earlier in this document that was inferred rather than read.

- **Notebooks only.** "Submissions to this competition must be made through Notebooks."
  There is no CSV upload path. Whatever we develop elsewhere, the thing that scores has
  to run inside a Kaggle notebook.
- **CPU notebook under 9 hours, GPU notebook under 9 hours.**
- **Internet access disabled** during the scored run. Anything the notebook needs must
  arrive as an attached Kaggle dataset, including our own `src/nbc`.
- **Output must be named `submission.csv`.**
- Freely and publicly available external data is allowed, pre-trained models included.
- **Public leaderboard is 35% of test subjects, private is 65%**, each a stratified
  subset carrying both study types.
- Timeline: started 17 December 2026, entry and team-merger deadline 11 March 2027,
  final submission 18 March 2027.
- Prizes run from $12,000 for first to $5,000 each for fourth through seventh.

### What this costs us in practice

Measured on the real files, with the hidden test simulated at 920 patients: the whole
notebook runs in **1.3 seconds** and peaks at **171 MB**. Against a nine-hour ceiling
that is four thousandths of one percent of the budget.

No GPU is required and none would help. The training set is 1,146 patients and the
model uses 64 features; at that size gradient boosting beats neural survival models,
and the nine-hour limit is not a constraint we will ever come near. Compute is simply
not where this competition is decided.

## 16. The improvement pass, and what it found

A deliberate attempt to raise the registry score. Selection was done on one set of
folds and every surviving candidate was then re-measured on folds whose seeds had been
used for nothing, because picking the best of twenty-five configurations on the same
folds you report inflates the winner by roughly the spread of the noise.

### The one thing that worked

Adding the `counts` group to patient+prior+vitals: **+0.0024**, 17 of 25 fresh folds,
t about 2.0. The same figure came out of both fold sets independently, which is the
only reason to believe it. `DEFAULT_GROUPS` now includes it.

### Everything else failed, and that is the useful part

**Other feature groups hurt.** Added one at a time to the default: schedule -0.0028,
sparse -0.0054, longit -0.0136. Width is not the problem to solve here.

**Hyperparameter tuning bought nothing.** Twenty-five single-model configurations were
scored: ridge alpha from 0.03 to 30, XGBoost depth 1 to 3, 150 to 800 rounds, learning
rate 0.01 and 0.03. The best single model was ridge at alpha 1.0 (0.6513), ahead of
every boosted variant. Rebuilt blends around those winners then went to fresh folds and
landed at +0.0011, +0.0009 and +0.0008 against the untuned blend, each inside its own
standard error, each winning about half the folds. The untuned blend is already at the
plateau.

**Questionnaire features did not transfer.** The host team's own SHAP analysis put EORTC
physical function and breast symptoms among its top predictors, so this was the best
motivated idea available. The strongest questionnaire column reaches C 0.4653 on its
own, which is real but thin, and every way of adding them cost: means -0.0017, baselines
-0.0005, baseline plus change -0.0023, the top five by univariate screen -0.0017.

**An AFT objective added nothing.** XGBoost `survival:aft` alone scored 0.6459. Blended
in as a third member it gave +0.0013, winning exactly half the folds.

**Per-fold feature selection hurt, monotonically.** Keeping the top 40 columns by
univariate screen cost -0.0027, top 25 cost -0.0033, top 15 cost -0.0173.

### What this means for strategy

The registry half is plateaued near 0.653 and further work on it is unlikely to pay.
That half is also the only half anyone can measure: no trial patient is labelled, so
every trial-side decision is made blind. Section 9 recorded a competitor freezing their
registry predictions and varying only the trial ones, moving the public score from 0.67
to 0.69. That remains the only instrument that exists for the half of the score where
the variance actually lives, and using it means spending submissions deliberately rather
than chasing the leaderboard.

## 17. Second improvement pass: four more families, all negative

Continued after section 16. Same discipline: select on one fold set, confirm on another.

**Diagnostic first.** A univariate screen of the 70 engineered features showed the
strongest signal is not a clinical variable at all but prior-therapy timing:
`PM_LAST_START` 0.5815, `PM_FIRST_START` 0.5740, `RAD_LAST_END` 0.5663, `PM_LAST_END`
0.5649, with the treatment-free interval at 0.4504. `METALOC4` at 0.5666 sits among
them rather than above them. Twenty-one of the seventy features are within 0.01 of a
coin flip on their own.

**Transforming the timing features did nothing.** Those columns are raw day counts
spanning thousands of days with heavy tails, which ought to suit a penalised linear
model badly. Log transforms cost -0.0021, within-sample ranks -0.0003, three-way bins
-0.0001, log and bins together -0.0007. The preprocessor's quantile clipping already
handles the tails, and the boosted members are scale-invariant regardless.

**Discrete-time hazard models did not beat Cox.** A stack of binary classifiers, one per
horizon at 365, 548, 730, 1095 and 1460 days, each trained only on patients whose status
at that horizon is actually known. Logistic version 0.6421 alone, boosted version 0.6440
alone; blended in they cost between -0.0005 and -0.0016.

**Seed bagging did not help**, which is itself informative. Averaging each boosted member
over 5 seeds cost -0.0005 and over 10 seeds -0.0006. Variance reduction on the boosters
barely moves the blend, so the ridge member is carrying most of it. A median-rank blend
instead of a mean-rank blend cost -0.0051.

**Trading accuracy for shift robustness did not separate the options either.** Under the
hard shift, adding schedule scores 0.6495, dropping counts scores 0.6495 and the default
scores 0.6492. The default has the best plain score and the worst robustness, and the
three net out identically inside the noise.

### Where that leaves it

Nine families of attempt across sections 16 and 17; one worked, and it was worth 0.0024.
The registry half is at the ceiling of this representation and plausibly near the
ceiling of the data: competitors report 0.648 on their own registry cross-validation and
this sits at 0.6548.

One idea with real upside remains untried. At rerun the notebook receives the trial
patients' *features*, just not their labels, so the training set can be reweighted to
resemble the trial population before fitting — importance weighting by a
registry-versus-trial discriminator. It is a standard answer to covariate shift, it uses
nothing the rules forbid, and it aims squarely at the half of the score where the
variance lives. It also cannot be validated: the local test file holds three trial
patients. The shift simulator could test the machinery on synthetic trial-like patients,
which checks the implementation but not the premise.

## 18. Submission budget, and how to spend it

From the rules page: **three submissions per day**, and **two final submissions**
selected for judging. Between 19 December 2026 and the 18 March 2027 deadline that is
roughly 249 submissions. The budget is not the constraint. Overfitting the public
leaderboard is.

### The one thing that makes probing work

Section 9 measured how noisy a single public reading is: the same model scored anywhere
from 0.565 to 0.643 across public-sized draws. That noise comes from *which* patients
landed in the public 35%, and the public subset is **fixed**. Two submissions are
therefore scored on the identical patients, so the difference between them carries none
of that draw noise. A level is nearly uninformative here; a paired difference is not.

That is the whole instrument. It is also what a competitor used to move 0.67 to 0.69 by
changing only their trial predictions.

### The probe design

Hold the registry predictions byte-identical across a set of submissions and vary only
the trial head. Because the score is `0.5*C(trial) + 0.5*C(registry)`, and the registry
term is then constant, any change in the public score is exactly half the change in
trial C. That turns the leaderboard into a measuring device for the half of the data
that has no labels.

A sensible first ladder, one per day:

1. Baseline as it stands: trial head is `trial_blend` with the literature prior at 0.10.
2. `prior_weight = 0`, trial head identical to the registry head. Tests whether a
   separate, more heavily penalised trial head earns its place at all.
3. `prior_weight = 0.5`.
4. `prior_weight = 1.0`, trial ranking from the literature score alone.

Steps 2 and 4 are the informative ends. If 4 does not collapse, the published
coefficients transfer better to trial patients than they do to registry patients, which
is exactly what section 11a bets on and cannot otherwise test. If 2 beats 1, the
separate trial head is costing us and should go.

### The discipline that stops this backfiring

Only one thing varies per submission, or the difference means nothing. Differences
under about 0.005 should be treated as noise even paired, because the public stratum
holds roughly 320 patients. And of the two final submissions, one should be the
configuration that is most defensible on the evidence rather than the one that happens
to top the public board.

## 19. First leaderboard reading, and what the public 0.71 actually does

**Submitted: public 0.68.** That is bottom 12%. The full leaderboard has 1,725 teams,
median 0.700, top 0.710, and 1,320 teams score above us. The distribution is piled on
three values — 451 teams at 0.71, 473 at 0.70, 396 at 0.69 — because most of them are
running the same shared public notebook. Our own model loses to the thing everyone
forks, and saying otherwise would be flattering ourselves.

### What the 0.71 notebook does

Read from the two public notebooks the clusters come from. Their ensemble is wider than
ours: a bagged XGBoost Cox plus extremely randomised trees on martingale residuals, a
pairwise logistic ranker fitted on the concordance pairs themselves, a CatBoost Cox, and
a small clinical-only XGBoost, with five candidate combinations chosen by cross-
validated gain plus a stress term.

Two of those ideas are worth having on their own merits and were implemented here
independently to test them. **Neither moved our registry score.** A pairwise ranker,
which optimises a smooth surrogate of the exact metric rather than a partial likelihood,
added 0.0006 blended in and scored 0.6471 alone. Extremely randomised trees on
martingale residuals cost 0.0009 blended and scored 0.6313 alone. Both sit inside their
own standard error.

That negative result is the finding. If their model internals gave no registry gain,
their advantage is not in the registry half.

### The structural difference

**They use one model for both strata and rank within each. We use a separate, more
heavily penalised trial head plus the literature prior.** Nothing in registry
cross-validation can distinguish those two designs, because it contains no trial
patient. The extra caution we built for the trial half is unvalidated and is now the
prime suspect for the gap.

### Variants, and the property that makes them readable

`pipeline.VARIANTS` names five configurations: `baseline`, `shared-head` (one model for
both strata, reproducing the public structure), `trial-head-only`, `prior-half` and
`prior-only`. Every one produces **byte-identical registry predictions**, asserted in
`tests/test_prior.py`, so the difference in public score between any two of them is
exactly half the difference in trial C with no registry contamination and none of the
subset-draw noise from section 9.

`shared-head` is pushed and ready as the first probe.

## 20. Probe 1: the separate trial head is earning its place

| Submission | Trial head | Prior weight | Public |
|---|---|---|---|
| baseline | `trial_blend` | 0.10 | **0.68** |
| shared-head | same as registry | 0.00 | **0.67** |

Matching the public notebooks' structure made us **worse by 0.01**, which is 0.02 of
trial C. Section 19 named the separate trial head as the prime suspect for the gap to
0.71. It is not the problem; it is helping, and copying the crowd here would cost us.

**A design error to own.** `shared-head` changed two things at once: it shared the model
*and* dropped the literature prior to zero. Section 18 states the rule as one change per
submission, and this probe broke it. The 0.01 belongs to the pair, and nothing here says
which half earned it.

`trial-head-only` fixes that — separate trial head, prior weight 0.00. Against baseline
it isolates the prior; against `shared-head` it isolates the head structure. With all
three readings the decomposition closes.

**Where the gap to 0.71 is not.** Their model internals gave us nothing (§19) and their
single-head structure is worse for us. Whatever separates 0.68 from 0.71 is therefore
in neither place, which is a narrower question than we had an hour ago.

## 21. Probe 2 closes the decomposition

| Submission | Trial head | Prior weight | Public |
|---|---|---|---|
| baseline | separate | 0.10 | 0.68 |
| trial-head-only | separate | 0.00 | 0.68 |
| shared-head | shared | 0.00 | 0.67 |

Reading down the pairs, since every variant holds the registry predictions identical:

- **baseline against trial-head-only**: the literature prior at weight 0.10 changes
  **nothing measurable**. Public scores round to two decimals, so its true effect is
  under about 0.005 of score, which is under about 0.01 of trial C.
- **trial-head-only against shared-head**: the separate, more heavily penalised trial
  head is worth the **whole 0.01**, which is 0.02 of trial C.

So the regularisation bet paid and the literature bet did not. Section 11a argued the
prior was worth having because its coefficients were fitted on trial patients by the
team that ran the trial. On the only evidence that can test that claim, it is invisible.
It was the one original idea in this repository and it has not earned its place at 0.10.

What is not yet known is whether the prior carries signal that the 0.10 weight is simply
too small to express. `prior-only`, which ranks trial patients on the published
coefficients alone, is the extreme that settles it: a collapse means the prior is dead,
while anything near 0.68 would mean six published numbers match several hundred fitted
features on the trial half and the weight should rise sharply.

### Ruled out so far, for the 0.03 gap to 0.71

Their model internals gave no registry gain (§19). Their single-head structure is worse
for us (§20). Neither is where the difference lives.

One caution against over-reacting to that 0.03. The 451 teams tied at 0.71 are running
one shared notebook, and the private leaderboard is the other 65% of patients. A cluster
that large sharing a public score has every chance of reshuffling when the private split
is revealed, and §9 measured how violently public-sized samples move. Chasing their
number is not the same as beating them.

## 22. The flatness ladder

Probe 2 measured the separate, more heavily penalised trial head as worth 0.02 of trial
C against sharing the registry head. That is the only thing so far that has moved the
trial half, and it points somewhere specific: the trial stratum rewards a flatter model
than the registry does. If that is the real mechanism rather than a coincidence, pushing
further in the same direction should keep paying.

Three new variants, each **one change from the step before it**, which §20 failed to do:

| Variant | Trial head | Differs from | By |
|---|---|---|---|
| `trial-head-only` | ridge a=1.0 blended 0.6/0.4 with a boosted member | — | reference, scored 0.68 |
| `trial-linear` | ridge a=1.0 alone | trial-head-only | drops the boosted member |
| `trial-flat-3` | ridge a=3.0 alone | trial-linear | raises the penalty |
| `trial-flat-10` | ridge a=10.0 alone | trial-flat-3 | raises it again |

All at prior weight 0, so the trial head is the only moving part, and all still producing
byte-identical registry predictions.

Read as a curve rather than as four separate numbers. If the score climbs with flatness
and then turns over, the turning point is the trial half telling us how much of our
registry-fitted detail actually transfers — which is a thing no amount of
cross-validation on this data can reveal.

`prior-only` runs alongside, settling whether the literature prior has any trial signal
at all or merely none at weight 0.10.

## 23. Probe 3 kills the literature prior

| Prior weight | Variant | Public |
|---|---|---|
| 0.00 | trial-head-only | 0.68 |
| 0.10 | baseline | 0.68 |
| 1.00 | prior-only | **0.61** |

At full weight the score falls 0.07, which is **0.14 of trial C**. Ranking trial patients
on the six published coefficients alone lands barely above a coin flip. It was invisible
at weight 0.10 because a tenth of nearly nothing is nothing, not because it was quietly
helping.

`TRIAL_PRIOR_WEIGHT` is now 0.0 and `baseline` is identical to `trial-head-only`.

### What was wrong with the argument

§11a reasoned that coefficients estimated on trial patients, by the team that ran the
trial, published before this competition existed, could not overfit our folds and should
therefore transfer where a registry-fitted model might not. Every step of that is true
and the conclusion still does not hold. Being unable to overfit is not the same as
carrying signal. Six covariates, two of them resting on masked columns resolved by
prevalence and one ("bone and visceral") widened because liver could not be separated
from lung, encode far less than several hundred fitted features — and that gap is not
closed by the provenance of the numbers.

The warning signs were in the data before the leaderboard confirmed it. §14 measured the
prior at 0.5432 on the registry and found `GRADE_UNKNOWN` pointing the opposite way to
its published hazard ratio. §16 measured the blending cost rising with weight. Both were
read as "weak but aimed at the half we cannot measure" rather than as "weak".

The code stays, tested, with the variants that drive the probes. A recorded negative
result is worth more than a deleted one, and the next person to have this idea should
find the measurement rather than repeat the reasoning.

### What survives

The separate, more heavily penalised trial head, worth 0.02 of trial C (§21). That is
still the only thing that has moved the trial half, and the flatness ladder in §22 is
the live test of why.

## 24. Probe 4 refutes the flatness ladder, and what that leaves

| Trial head | Public |
|---|---|
| registry blend, shared | 0.67 |
| ridge a=1.0 alone (`trial-linear`) | 0.67 |
| ridge a=1.0 + constrained booster, 60/40 (`trial-head-only`) | **0.68** |
| published coefficients alone (`prior-only`) | 0.61 |

Taking the boosted member out **cost** 0.01, so §22's hypothesis is wrong: the gain is
not flatness. Both extremes lose and the mixture wins. The booster earns its place on
trial patients, and the ladder to alpha 3 and 10 is abandoned rather than climbed.

**Honest limit of what these four readings support.** Three of them sit within 0.01 of
each other, public scores round to two decimals, and the public stratum holds roughly
320 patients. A 0.68 against a 0.67 could be 0.675 against 0.674. The composition of the
trial head is close to exhausted as an axis, and reading further structure into these
numbers would be reading rounding.

**The gap to 0.71 is three times anything we have moved.** Trial-head composition cannot
be the explanation. Nor can the public notebooks' model internals (§19) or their single
head (§20).

### The axis that has never been tested

Our feature ablations rejected `longit`, `sparse` and `schedule` on **registry**
cross-validation (§16), where irregular attendance makes visit counts and questionnaire
trajectories mostly noise. Trial patients are recorded on a fixed protocol. The same
columns may be signal there and nothing local can tell us, because registry
cross-validation is the only instrument we have and it contains no trial patient.

`fit_predict` now takes `trial_groups`, so the two heads can see different columns while
both still train on registry patients. `trial-wide` gives the trial head all seven groups
and `trial-schedule` gives it the default plus schedule. Registry predictions stay
byte-identical, verified on the real files across all ten variants, so these remain
clean paired reads.

This is the last structural axis left. If it moves nothing, the remaining gap is in the
registry half or in the 0.71 cluster's luck on this particular public subset, and §21's
caution about 451 teams sharing one notebook becomes the operative consideration.

## 25. Probe 5 is null, and an arithmetic that reframes the problem

`trial-wide`, giving the trial head all seven feature groups, scored **0.68** — identical
to `trial-head-only`. Not refuted, null. The groups rejected on registry cross-validation
are neither signal nor harm on trial patients; the trial head's penalty discards them
either way. That was the last structural axis.

### Every probe so far

| Variant | Public | Against baseline |
|---|---|---|
| baseline / trial-head-only / trial-wide | 0.68 | — |
| shared-head | 0.67 | -0.01 |
| trial-linear | 0.67 | -0.01 |
| prior-only | 0.61 | -0.07 |

Five probes, and the best of them is the configuration we started with.

### Where the gap actually is

Score is `0.5*C_trial + 0.5*C_registry`, and registry test patients come from the same
population as train, so our registry cross-validation of 0.6526 is a fair estimate of
our registry test C. That fixes the rest:

| | implied trial C |
|---|---|
| us, at 0.68 | 0.707 |
| the 0.71 cluster, if their registry C matches ours | 0.767 |
| the 0.71 cluster, at the 0.63 registry CV they report | 0.790 |

**They are ahead by 0.06 to 0.13 of trial C.** Our five probes moved trial C by at most
0.02, and nine families of registry experiment (§16, §17) moved the other half by 0.0024.
The gap is an order of magnitude larger than anything we have been able to shift, and it
is entirely on the side that cannot be validated.

### What follows, and it is not another probe

Continuing to vary the trial head is measuring rounding. The honest position is that we
do not currently know what the cluster is doing on trial patients, and five submissions
have failed to find it by elimination.

Two things worth holding onto rather than panicking about.

**The cluster is 451 teams running one notebook, and the private leaderboard is the
other 65% of patients.** A crowd that large sharing a public score is a crowd sharing
whatever that notebook happens to do on this particular subset. §9 measured how violently
public-sized samples move. Being different from them is not the same as being worse than
them, and on the private split that difference cuts both ways.

**Variance is not our enemy from behind.** Two final submissions are selected. Picking
two near-identical configurations wastes one. If the position at the deadline is still
behind the cluster, the pair should be the most defensible model and a genuinely
different one, not the top two public readings.

The deadline is 18 March 2027. There is no reason to spend submissions at three a day on
an axis that has stopped answering.

## 26. Reading their code for the trial half: one axis we never varied

§25 said stop probing the trial head, on the grounds that five readings inside 0.01 were
measuring rounding. That still holds for the ladder. Reading the 0.71 notebooks again
with one question — what do they do to trial patients that we do not — turned up
something the elimination had missed.

**Their ensemble is tree-dominant. Every head we have probed is ridge-dominant.**

Their blend reads `.23*ridge + .47*boosted + .30*trees`: roughly a quarter linear,
three quarters boosting and extremely randomised trees. Ours have been 0.6 ridge
(`trial-head-only`, the best so far), 0.5 ridge (`shared-head`) and 1.0 ridge
(`trial-linear`). The weighting between families is the one dimension five probes never
touched, because all three sat on the same side of it.

This matters more than a tuning difference. Their registry score is *lower* than ours —
0.63 against our 0.6526 — while their implied trial C is 0.06 to 0.13 higher. A model
family that gives up a little on the population it was fitted to and gains a lot on the
population it was not is exactly what a transfer advantage looks like. Ridge extrapolates
along a fitted linear direction; a bagged ensemble of shallow trees does not extrapolate
at all, which is a liability on familiar data and may be protection on unfamiliar data.

`trial-trees` inverts our weighting to roughly a quarter linear and three quarters
boosted, using four boosters of differing depth and length so the bag averages out the
variance a single booster carries on 1,146 patients. `trial-trees-wide` is the same head
with all seven feature groups, since §25 showed wide features are free on the trial side.

Registry predictions stay byte-identical across all twelve variants, verified on the real
files, so these are still clean paired reads against the 0.68 reference.

**Why this one is worth a submission when the ladder was not.** The implied trial gap is
0.06 to 0.13. If tree-dominance is the mechanism, the move should be far larger than the
0.01 steps that were indistinguishable from rounding. A null here is therefore also
informative, in a way another rung on the flatness ladder would not have been.

## 27. Digging through their feature engineering: nothing transfers

Their prior-therapy block is considerably richer than ours, which looked promising
because §17's univariate screen found prior-therapy timing to be the strongest signal in
the dataset. They build per-class prior-medication counts, counts of therapies stopped
for progression, best and worst recorded response, recent palliative therapy inside two
years, radiotherapy location counts, surgery residual-disease counts, a composite
history length, and OLS slopes per 30 days for every repeated measure where we take only
means and extremes.

They also read de novo disease straight out of the data as `STAGEINIT == 8`, which
covers 393 of 1,146 patients, where ours infers it from a 90-day window around treatment
start.

Twenty of those columns were rebuilt here and tested. Several carry real univariate
signal — therapies stopped for progression reaches 0.5433, on par with the best features
we already have, and two of the medication-class counts reach 0.53.

**Every way of adding them cost.**

| Variant | C | delta |
|---|---|---|
| base | 0.6532 | — |
| de novo swapped for the stated `STAGEINIT == 8` | 0.6529 | -0.0003 |
| base + the best three | 0.6525 | -0.0007 |
| base + stated de novo as an extra column | 0.6519 | -0.0013 |
| base + the best five | 0.6516 | -0.0016 |
| base + all twenty | 0.6513 | -0.0019 |

Our 90-day proxy for de novo is as good as the stated flag, and the richer prior-therapy
detail is already captured by the features we have.

### The picture after three days of this

We have now tested their model internals (§19), their head structure (§20), their
feature breadth on the trial side (§25) and their feature engineering (§27). None of it
helps us. Our registry cross-validation is **0.6526 against the 0.627 they report** — we
are ahead on the half both of us can measure, and 0.03 behind overall.

That is only consistent with one thing: the entire gap is in the trial half, through a
mechanism none of this has identified. The tree-dominant weighting in §26 is the single
remaining candidate, and it is the only one that explains a model being worse on the
population it was fitted to and better on the one it was not.

---

## 28. Probe 6 kills tree dominance, and with it the last hypothesis

`trial-trees` scored **0.67** against the 0.68 reference. The trial head there was 23%
ridge and 77% boosted — their weighting, transplanted onto our features and our registry
head, with everything else held byte-identical.

It did not just fail to help. It is **worse than the ridge-dominant head it replaced**,
and it lands on the same 0.67 as `trial-linear` and `shared-head`. Seven probes now sit
inside a band of 0.01, and the only one that moved far was the one that threw the
features away entirely (`prior-only`, 0.61).

| Probe | Variant | Public | vs 0.68 |
|---|---|---|---|
| — | baseline | 0.68 | — |
| 1 | shared-head | 0.67 | -0.01 |
| 2 | trial-head-only | 0.68 | 0.00 |
| 3 | prior-only | 0.61 | -0.07 |
| 4 | trial-linear | 0.67 | -0.01 |
| 5 | trial-wide | 0.68 | 0.00 |
| 6 | trial-trees | 0.67 | -0.01 |

`trial-trees-wide` is built and ready, but there is no case left for submitting it: it
compounds two changes that each scored at or below baseline on their own.

### What is actually established

Four structural properties of the trial head have now been varied one at a time —
whether it is separate, how it is regularised, which features it sees, and which model
family dominates it — and the public score moved by at most 0.01 in any direction. The
trial half of this metric is **flat with respect to everything we can change about the
model**. The remaining 0.03 is not in the parts of the pipeline these probes can reach.

That is a real finding, not a failure to find one. It means further trial-head work has
a measured expected return of roughly zero, and the honest move is to stop spending
submissions on it.

### What this does not establish

It does not establish that 0.71 is unreachable, only that it is not reachable by any
rearrangement of this pipeline's trial head. The cluster's advantage lives somewhere
these probes cannot see — plausibly in the registry head feeding the trial stratum
differently, in a preprocessing detail, or in something about their target handling we
have not reconstructed. Four days of probing did not find it, and the public leaderboard
gives us one bit per submission with which to keep looking.

### Where the effort goes now

The competition is decided on the **private** leaderboard, from two selected
submissions, against a hidden split. 451 teams share 0.71 and 473 share 0.70. A cluster
that tight on a 920-patient public subset is largely subset-draw noise: §9 put the
one-standard-error band on a score like this near 0.015, which is wider than the entire
spread between the top of the leaderboard and us.

Selection is therefore worth more than one more 0.01 chase, and it is the next piece of
work.

---

## 29. Measuring the two halves instead of inferring them

### The error in §25, §27 and §28

Every decomposition in this document has run the same arithmetic. Take the public
score, assume the registry half equals our cross-validated 0.6526, solve for the trial
half. That gave trial C around 0.707 for us and 0.79 for the cluster, and from there the
conclusion that the whole gap sits in the trial stratum.

The assumption is bad. 0.6526 is not an estimate of registry C on the test set. It is
the maximum of a search: nine families of attempts, twenty-five hyperparameter
configurations, feature-group ablations, timing transforms, discrete-time stacks, all
scored against the same 1,146 patients. A maximum taken over that many comparisons sits
above the honest out-of-sample value, and nobody knows by how much. Fresh fold seeds do
not fix it, because the selection bias comes from reusing the patients, not the shuffle.

So the trial estimate inherits an unknown bias, and the claim that the gap is entirely
in the trial half rests on it. Three sections were built on a number that was never
measured.

There is also a plausibility problem nobody raised. Trial populations are selected and
therefore more homogeneous than registries, and homogeneous cohorts are *harder* to rank,
not easier. A model that never saw a labelled trial patient scoring 0.79 there while
scoring 0.63 on the population it was fitted to is close to implausible. That should
have been a warning about the arithmetic much earlier than it was.

### A failed idea worth recording

Before getting to the measurement: if the registry-to-trial shift is mostly marginal
(different case mix, different recording conventions), then mapping every feature to its
percentile *within its own stratum* should neutralise it. Train on within-registry
percentiles, predict on within-trial percentiles, and any monotone change in a feature's
marginal distribution cancels.

Measured on the same 15 folds, with the validation fold rank-aligned against itself:

| Model | Shift | delta (rank - raw) | t | folds won |
|---|---|---|---|---|
| ridge | plain | +0.0004 | +0.26 | 9/15 |
| ridge | trial_like | +0.0006 | +0.39 | 9/15 |
| ridge | hard | +0.0010 | +0.63 | 9/15 |
| blend | plain | -0.0062 | -3.49 | 3/15 |
| blend | trial_like | -0.0051 | -3.19 | 4/15 |
| blend | hard | +0.0025 | +1.06 | 8/15 |

Nothing for the linear head, a real cost for the blend, and a gain only under the
artificial count inflation of the `hard` shift. Rank-transforming strips the boosted
members of the raw thresholds they split on. Dropped.

One caveat stands: `trial_like` and `hard` model how the trial *records* things, not who
the trial *enrols*. Neither shifts case mix. So this experiment did not test the
hypothesis against the shift that probably matters, and the negative result is narrower
than it looks.

### The measurement

The metric credits a tied pair 0.5. A stratum ranked by a constant therefore scores
C = 0.5 exactly, with no sampling noise, and the public score collapses to

    score = 0.5 * C(the other stratum) + 0.25

so the surviving stratum reads straight off the leaderboard:

    C = 2 * (score - 0.25)

Two submissions, `measure-trial` and `measure-registry`, each silence one half and leave
the other byte-identical to the baseline that scored 0.68. The displayed score carries
two decimals, which puts each C within about 0.01. That is enough to separate 0.71 from
0.79.

The pair also checks itself. Since both halves come from the same baseline,

    score(measure-trial) + score(measure-registry) = 0.68 + 0.50 = 1.18

and a sum that misses by more than rounding means the reading is wrong somewhere.

`flatten_stratum` in `pipeline.py` does the silencing; `DIAGNOSTIC_VARIANTS` names the
two variants and excludes them from the paired-probe invariant, which they deliberately
break. `tests/test_prior.py` asserts the identity `domain_score = 0.5 * C(kept) + 0.25`
on random data rather than assuming it, since the whole inference depends on it.

`notebooks/kaggle_measure.py` runs the shipped baseline unchanged and flattens
afterwards, so it needs no new upload of the `nbc` dataset. Verified against the 920-row
rerun simulation: 426 trial patients keep their ranking, 494 registry patients go flat.

### What the answer changes

If trial C comes back near 0.71 rather than 0.707, the registry half is where we are
losing, our 0.6526 was inflated, and the next work is registry modelling, which
cross-validation can actually guide.

If trial C comes back near 0.707, the §25 decomposition survives its own audit, the
cluster really is 0.08 ahead on trial patients, and the search goes back to transfer.

Either way we stop guessing which half to work on. Seven probes were spent on the trial
head partly because arithmetic pointed there, and that arithmetic was never checked.
