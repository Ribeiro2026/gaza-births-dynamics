# Scientific and reproducibility audit

Scope: repository snapshot on 16 December 2026; source files and committed CSVs inspected. This is not a verification of external agency releases or an independent peer review.

## Findings and actions

| Priority | Finding | Action |
| --- | --- | --- |
| Critical | All six original scripts used a machine-specific absolute path. Three upstream ACLED/HDX files and the web application source were not committed. | Portable paths, explicit snapshot replication, upstream-file error, isolated build outputs and CI. Raw-to-aggregate reproduction remains unavailable. |
| High | The source table contains 21 reported months and one approximate month (September 2026 = 6,400); August = 6,177. 2025 source rows sum to 50,224, not the separately circulated 50,227 figure. | Preserve source rows and status, keep MoI registrations separate, compare reported-only and all supplied samples. Do not silently substitute totals. |
| High | The published lag-9 prewhitened p-value is 0.0229927, the smallest among 19 lags. Holm adjustment gives 0.436862: none of the scanned prewhitened lags survives the 5% family-wise threshold. | Qualify nominal inference; add equal-support lag scan, Holm adjustment and leave-one-month-out influence. Holm does not correct time-series dependence. |
| High | 2024 is called blind despite model development explicitly motivated by the already-known annual benchmark. The benchmark was excluded from Stage A fitting, not necessarily model selection. | Call it unconstrained retrospective backcasting; treat aggregate agreement as an external consistency check, not independent validation. |
| High | Stage B imposes the approximately 38,000 annual benchmark. Its monthly allocations are model-conditioned estimates, not monthly observations or independently validated counts. | Preserve legacy calculations but label separately; add three new benchmark-free sensitivity models. |
| High | LOOCV can overstate predictive performance with 22 serially related observations. The best individual specification's LOOCV R² does not establish the ensemble's out-of-sample skill. | Add forward and reverse year holdouts, rolling-origin evaluation, and simple mean baseline; keep model selection separate from evaluation. |
| Medium | December 2026 conflict exposure may be partial; lag scans with leads have unequal coverage. | Exclude terminal exposure from new diagnostics and compare lags on a common sample. |
| Medium | WRA is reconstructed using assumed migration, age structure and shares of fatalities; the counterfactual assumes a 2.15% annual GFR decline, not a directly measured Gaza-specific monthly trend. | Describe as assumptions; do not interpret no-war deficits as identified causal effects. Test alternative demographic assumptions before publication. |
| Medium | Website is a compiled, embedded bundle; its assets and downloadable ZIP cannot be reliably regenerated without missing frontend source. | Add a visible interpretation notice and research notes; leave compiled figures, embedded results and legacy ZIP intact. Rebuilt assets are staged separately. |

## Interpretation rules

Health reports and civil registrations may measure different populations and dates. Registration delay, displacement, births abroad, changing facility access, reporting coverage, fertility intentions and other time-varying conditions may jointly affect the observed counts and the conflict proxy. ACLED political-violence fatalities are not all-cause mortality. Association and temporal alignment are not causal identification. The 8–10 month weights are modeling choices; standard clinical gestational age is measured from the last menstrual period, not conception.

Stage A maximum-likelihood point estimate (37,419 in the existing website metadata) and Monte Carlo mean (38,065 in the committed annual table) are different statistics, not interchangeable. The benchmark is approximate; the calibrated total is imposed, not a successful independent prediction. The published 2024 monthly trajectory and prediction intervals are conditional on modeling assumptions and do not capture all data-quality or structural uncertainty.

## Remaining research tasks

1. Retrieve versioned original agency releases and upstream extracts; document observation period, publication date, credited agency, definition, reporting coverage, precision and direct URL.
2. Add verified pre-war monthly births and estimate seasonality from those observations rather than the wartime fit alone.
3. Pre-register lag hypotheses, compare with placebo leads and alternate conflict measures, and use dependence-aware uncertainty appropriate for a short time series.
4. Evaluate population denominators, reporting completeness and displacement scenarios; check support when extrapolating to earlier conflict conditions.
5. Obtain original frontend source, add accessibility and browser tests, rebuild the embedded publication and ZIP from a versioned analysis run.
