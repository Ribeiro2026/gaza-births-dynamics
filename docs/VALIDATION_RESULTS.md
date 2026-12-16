# Executed validation: 16 December 2026

Initial audit commit: ee4e9e879ecb2ced8303671f6117fe1eae57006c.

[GitHub Actions run 49863989119](https://github.com/Ribeiro2026/gaza-births-dynamics/actions/runs/49863989119) completed successfully on Python 3.12. All four unit tests passed; the quick pipeline compiled and ran; the tracked-file integrity check passed. The downloadable snapshot-diagnostics artifact includes the generated diagnostic tables and source hashes. This run did not execute the full legacy bootstrap or a browser test.

## Replicated associations

- Raw lag-9 Pearson r = −0.8761 (22 supplied months).
- AR(1) prewhitened lag-9 r = −0.4935, nominal p = 0.02299; Holm adjusted p ≈ 0.437 across 19 lags. This adjustment does not establish independence.
- Fixed 8/9/10-month kernel, weights 0.15/0.60/0.25: r = −0.9196. The published −0.931 uses different, empirically fitted weights and is an in-sample statistic.
- 2025 source total = 50,224; August 2026 = 6,177; September 2026 = 6,400 (source precision approximate, accepted as supplied).

## Prediction errors (RMSE in monthly births)

All 22 supplied health observations, including the accepted approximate September value; scores rounded to nearest birth.

| Model | Train 2025 → test 2026 | Train 2026 → test 2025 | Rolling origin |
| --- | ---: | ---: | ---: |
| Historical mean | 1,680 | 1,034 | 1,724 |
| Fixed lag 9, ridge log model | 901 | 946 | 944 |
| Fixed weighted kernel, ridge log model | 2,221 | 1,012 | 1,811 |
| Distributed lag + seasonal ridge | 785 | 663 | 888 |

The forward test has 10 months and the reverse test has 12. Rolling origin has 10 predictions. The reported-only sensitivity (21 months total) also favored the distributed model in the two year holdouts, but the simpler lag-9 model performed slightly better on rolling origin. These are retrospective tests using a fixed conflict data snapshot, not prospective forecasts with real-time release vintages.

## Why simple 2024 backcasts failed

| Model | All supplied | Reported only |
| --- | ---: | ---: |
| Fixed lag 9 | 112,701 | 126,979 |
| Fixed weighted kernel | 112,738 | 136,270 |
| Distributed lag + seasonal ridge | 71,009 | 75,231 |

Annual sums of model outputs, rounded. None used the 38,000 annual benchmark in fitting. None is a recommended reconstruction. The log-linear response can grow unrealistically in low-exposure regions outside the training sample; other periods may also extrapolate to exceptionally high exposures. Seasonal terms are estimated from very few months. Better predictive performance on the available wartime observations is not proof of transportability to earlier conditions.

The subsequent audit changes add a per-month marginal training-range flag. The next scientific priority is independent prewar monthly data, a plausible baseline with uncertainty, and bounded models fitted without using the 2024 benchmark. The existing structural models impose such bounds but their assumptions and calibration require separate validation. A model total near the annual benchmark alone cannot validate its monthly shape.

## Unresolved limitations

Raw upstream extracts and original frontend source are absent. Source URLs were preserved but not independently verified. No changes were made to historical data or the published main branch. Full legacy replication, generated ZIP consistency and browser checks are separate gates; consult their actual Actions status before treating them as passed.
