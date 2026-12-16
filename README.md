# Conflict Fatalities, 9-Month Gestational Lag Dynamics, and Reconstructed 2024 Live Births in Gaza (2023–2026)

**Live Interactive Publication (GitHub Pages):** `https://ribeiro2026.github.io/gaza-births-dynamics/`

This repository contains the complete open-science replication package and standalone interactive web application for our econometric and demographic study of monthly conflict fatalities and live birth counts in the Gaza Strip across 2023–2026.

## Headline Empirical Findings

- **Exact 9–10 Month Gestational Tracking (2025–2026):** Standardized monthly live births ($n = 22$ observed months, Jan 2025 – Oct 2026) correlate at **$r = -0.876$ ($p = 9.3 \times 10^{-8}$)** with ACLED Gaza political-violence fatalities at lag $k = 9$ months, and at **$r = -0.931$ ($p = 3.2 \times 10^{-10}, R^2 = 86.7\%$)** with the 38–40 week gestational kernel. Under AR(1) pre-whitening, lag $k = +9$ is the single significant lag across $[-4, +14]$ months ($r_{\text{pw}} = -0.494, p = 0.023$), whereas delivery-month correlation ($k = 0$) is null ($p = 0.303$).
- **Realism-Bounded No-War Counterfactual (`< 59,000/yr`):** Applying Gaza's documented **`-2.15%/yr`** secular General Fertility Rate decline anchored to 2022 peacetime live births (`57,442`) offsets working-age cohort growth so annual no-war counterfactual totals plateau below `59,000/yr` across the entire war horizon (`57,640` in 2023, `57,990` in 2024, `58,039` in 2025, `58,239` in 2026; **3-year cumulative 2024–2026 deficit: `-29,266` missing live births, `-16.8%`**).
- **Blind Out-of-Sample 2024 Validation (Stage A):** Incorporating annual harmonic seasonality, saturating high-fatality survival floors, bounded Michaelis–Menten in-utero attrition, ACLED event-breadth controls, and day-weighted Oct/Nov 2023 truce transitions achieves 22-fold LOOCV $R^2 =$ **`0.883`** and predicts **`37,419` live births in 2024** strictly blind to 2024 vital data (**`-1.53%`** error vs. the official `38,000` Ministry of Health annual record).
- **Benchmark-Calibrated 2024 Monthly Reconstruction (Stage B):** Jointly calibrated to `38,000` (`R² = 0.921`), 2024 splits into **`24,809` births in H1 2024** (`95% PI: 23,187–26,419`, `-5.0%`) and **`13,191` births in H2 2024** (`95% PI: 11,581–14,813`, `-58.6%`), reaching a trough of **`1,484` births in September 2024** nine months after peak late-2023 fatalities.

## Repository Contents

- `index.html` — Self-contained public interactive web application (GitHub Pages entry point; all chart SVG/PNG/CSV exports and `.zip` downloads run client-side).
- `data/` — All 9 raw, harmonized, diagnostic, and reconstructed `.csv` datasets (`2018–2026`).
- `figures/` — All 3 multi-panel publication figures in both 300-DPI `.png` and editable vector `.svg` formats.
- `src/` — Sequential Python replication scripts (`01_harmonize_panel.py` through `06_package_public_assets.py`).
- `gaza_birth_study_replication_package.zip` — Complete single-file downloadable replication archive.

## Local Replication

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/01_harmonize_panel.py
python src/02_lag_diagnostics.py
python src/03_fit_fertility_models.py
python src/04_validate_and_backcast.py
python src/06_package_public_assets.py
```

## Data Sources & Attribution

- **Conflict Fatalities:** Armed Conflict Location & Event Data Project (**ACLED**), `admin1 = Gaza Strip` across all 5 governorates (via ACLED Palestine / UN OCHA HDX HAPI releases).
- **Vital Statistics:** Observed 2025–2026 monthly live births and 2024 annual total (`38,000`) from the Palestinian Ministry of Health (MoH) and Ministry of Interior (MoI).
- **Demographic Baselines:** Pre-war annual births (`57,442` in 2022) and 2023 Women of Reproductive Age (`545,428`) from the Palestinian Central Bureau of Statistics (**PCBS**).
