# Conflict Fatalities, 9-Month Gestational Lag Dynamics, and Reconstructed 2024 Live Births in Gaza (2023–2026)

**Live Interactive Publication (GitHub Pages):** `https://ribeiro2026.github.io/gaza-births-dynamics/`

This repository contains the published-snapshot replication package and standalone interactive web application for our econometric and demographic study of monthly conflict fatalities and live birth counts in the Gaza Strip across 2023–2026.

## Interpretation and replication status

The following are historical results from the committed snapshot, not newly validated estimates. The analysis is observational; it does not establish causation. The 22 supplied health months comprise 21 reported values and one approximate value (September 2026 = 6,400). The 2025 source CSV sums to 50,224. Civil registrations are a separate series.

The nominal prewhitened lag-9 p-value of 0.023 becomes approximately 0.437 under Holm correction across the 19 scanned lags. No prewhitened lag remains significant at 5% under that correction. Stage A excluded the 2024 annual benchmark from parameter fitting, but model refinement was informed by its existence. Stage B is a benchmark-conditioned model allocation, not an observed monthly count. See [scientific audit](docs/SCIENTIFIC_AUDIT.md) and [public research notes](research-notes.html).

## Historical headline empirical findings

- **9–10 month lag association (2025–2026):** Standardized monthly live births ($n = 22$ observed months, Jan 2025 – Oct 2026) correlate at **$r = -0.876$ ($p = 9.3 \times 10^{-8}$)** with ACLED Gaza political-violence fatalities at lag $k = 9$ months, and at **$r = -0.931$ ($p = 3.2 \times 10^{-10}, R^2 = 86.7\%$)** with the empirically weighted 8–10 month exposure kernel (weights estimated on the same series). Under AR(1) pre-whitening, lag $k = +9$ is the single nominally significant lag (before multiple-testing correction) across $[-4, +14]$ months ($r_{\text{pw}} = -0.494, p = 0.023$), whereas delivery-month raw correlation ($k = 0$) is not statistically significant ($p = 0.303$).
- **Assumption-dependent no-war counterfactual (`< 59,000/yr`):** Applying an assumed **`-2.15%/yr`** secular General Fertility Rate decline anchored to 2022 peacetime live births (`57,442`) offsets working-age cohort growth so annual no-war counterfactual totals plateau below `59,000/yr` across the entire war horizon (`57,640` in 2023, `57,990` in 2024, `58,039` in 2025, `58,239` in 2026; **3-year cumulative 2024–2026 deficit: `-29,266` missing live births, `-16.8%`**).
- **Unconstrained retrospective 2024 backcast (Stage A):** Incorporating annual harmonic seasonality, saturating high-fatality survival floors, bounded Michaelis–Menten in-utero attrition, ACLED event-breadth controls, and day-weighted Oct/Nov 2023 truce transitions achieves 22-fold LOOCV $R^2 =$ **`0.883`** and predicts **`37,419` live births in 2024** without using the annual benchmark in parameter fitting (**`-1.53%`** error vs. the approximate `38,000` annual benchmark attributed to the Ministry of Health).
- **Benchmark-conditioned 2024 monthly estimates (Stage B):** Jointly calibrated to `38,000` (`R² = 0.921`), 2024 splits into **`24,809` births in H1 2024** (`95% PI: 23,187–26,419`, `-5.0%`) and **`13,191` births in H2 2024** (`95% PI: 11,581–14,813`, `-58.6%`), reaching a trough of **`1,484` births in September 2024** nine months after peak late-2023 fatalities.

## Executed sensitivity checks

[Initial successful GitHub Actions run](https://github.com/Ribeiro2026/gaza-births-dynamics/actions/runs/49863989119) reproduced the raw lag-9 correlation of −0.876 and prewhitened correlation of −0.494. The fixed, illustrative 0.15/0.60/0.25 kernel gave r = −0.920, rather than the in-sample empirically weighted result of −0.931.

The unconstrained simple regressions predicted implausibly high 2024 annual totals (about 71,000–113,000 for the all-supplied sample). These are **failed backcast sensitivity models**, not preferred estimates. Even good 2025–2026 validation does not establish reliable extrapolation to 2024. See [executed validation report](docs/VALIDATION_RESULTS.md) for scores, interpretation and limitations.

## Repository Contents

- `index.html` — Self-contained public interactive web application (GitHub Pages entry point; all chart SVG/PNG/CSV exports and `.zip` downloads run client-side).
- `data/` — All 9 raw, harmonized, diagnostic, and reconstructed `.csv` datasets (`2018–2026`).
- `figures/` — All 3 multi-panel publication figures in both 300-DPI `.png` and editable vector `.svg` formats.
- `src/` — Sequential Python replication scripts (`01_harmonize_panel.py` through `06_package_public_assets.py`).
- `gaza_birth_study_replication_package.zip` — Original downloadable snapshot archive.

## Local replication (published snapshot)

Requires Python 3.12 or a compatible environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_replication.py
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The quick workflow validates the input snapshot, reproduces the original lag diagnostics, and writes new common-support lag, multiple-testing, influence and temporal validation diagnostics plus three unconstrained 2024 model sensitivities into `build/outputs/`. It never rewrites the committed data, site or figures.

For legacy structural models, bootstrap reconstruction and generation of new figures and a separate ZIP/bundle, run `python run_replication.py --full`. This includes the historic benchmark-conditioned Stage B; use the unconstrained outputs if avoiding annual-total-conditioned allocations. It is computationally intensive. Generated artifacts remain under `build/`.

The published monthly panel is the starting point. Raw HDX conflict and population extracts and the original ACLED spreadsheet are not bundled, so `01_harmonize_panel.py` cannot be run from this repository alone. The original frontend source is also absent. The existing website and original downloadable ZIP are preserved as historical assets; the package builder generates a separate bundle but does not rebuild the compiled frontend. Minimum dependency versions are not an exact environment lock. CI runs quick checks; separate full-replication and browser checks are configured for pull requests and manual runs.

## Data Sources & Attribution

- **Conflict Fatalities:** Armed Conflict Location & Event Data Project (**ACLED**), `admin1 = Gaza Strip` across all 5 governorates (via ACLED Palestine / UN OCHA HDX HAPI releases).
- **Vital Statistics:** Observed 2025–2026 monthly live births and 2024 annual total (`38,000`) from the Palestinian Ministry of Health (MoH) and Ministry of Interior (MoI).
- **Demographic Baselines:** Pre-war annual births (`57,442` in 2022) and 2023 Women of Reproductive Age (`545,428`) from the Palestinian Central Bureau of Statistics (**PCBS**).
