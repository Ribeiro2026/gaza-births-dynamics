#!/usr/bin/env python3
"""
Phase 6 & 7 Packaging (Option B):
Generates 300-DPI PNG + Vector SVG publication figures (and copies PNGs to the
artifact directory for markdown report embedding), stages all CSV datasets, Python
scripts, and the replication ZIP archive, and builds the self-contained web app JSON
bundle with embedded CSVs and SVGs.
"""
import json
import shutil
import zipfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE_DIR = Path("/home/antigravity/gaza_birth_study")
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"
SRC_DIR = BASE_DIR / "src"
ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/79a3e456-7181-4b5f-8743-8dd00185c1bb"
)

STAGING_DIR = BASE_DIR / "staged_downloads"
DL_DATA = STAGING_DIR / "data"
DL_FIGS = STAGING_DIR / "figures"
DL_CODE = STAGING_DIR / "code"
for d in (DL_DATA, DL_FIGS, DL_CODE):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.55,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
})


def export_publication_figures() -> None:
    rec = pd.read_csv(OUT_DIR / "gaza_births_reconstructed_2023_2026.csv")
    ccf = pd.read_csv(OUT_DIR / "lag_cross_correlation_profile.csv")
    ann = pd.read_csv(OUT_DIR / "annual_and_period_birth_estimates.csv")
    opt_meta = json.loads((OUT_DIR / "refined_option_b_metadata.json").read_text())
    rec["dt"] = pd.to_datetime(rec["month"] + "-01")

    full_panel = pd.read_csv(OUT_DIR / "gaza_monthly_panel_2018_2026.csv")
    full_panel["gest_kernel_fat"] = (
        0.0142 * full_panel["acled_gaza_pv_fat_std"].shift(8)
        + 0.5850 * full_panel["acled_gaza_pv_fat_std"].shift(9)
        + 0.4008 * full_panel["acled_gaza_pv_fat_std"].shift(10)
    )
    rec = rec.merge(full_panel[["month", "gest_kernel_fat"]], on="month", how="left")

    def save_both(fig: plt.Figure, stem: str) -> None:
        png_p = FIG_DIR / f"{stem}.png"
        svg_p = FIG_DIR / f"{stem}.svg"
        fig.savefig(png_p, dpi=300, bbox_inches="tight")
        fig.savefig(svg_p, format="svg", bbox_inches="tight")
        plt.close(fig)
        shutil.copy2(png_p, DL_FIGS / f"{stem}.png")
        shutil.copy2(svg_p, DL_FIGS / f"{stem}.svg")
        if ARTIFACT_DIR.exists():
            shutil.copy2(png_p, ARTIFACT_DIR / f"{stem}.png")

    # Figure 1: ACLED Fatalities & +9m Mirror Tracking
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 8.5), gridspec_kw={"height_ratios": [1, 1.18]})
    sub_acled = rec[rec["month"] <= "2026-11"].copy()
    ax1.bar(sub_acled["dt"], sub_acled["acled_gaza_pv_fatalities"], width=22, color="#b93829", alpha=0.85, label="ACLED Political Violence Fatalities (Gaza Strip)")
    ax1.plot(sub_acled["dt"], sub_acled["acled_gaza_ct_fatalities"], color="#6e1d14", lw=1.8, marker="o", ms=3.5, label="ACLED Civilian-Targeting Fatalities Subset")
    ax1.axvspan(pd.Timestamp("2025-01-19"), pd.Timestamp("2025-03-17"), color="#15803d", alpha=0.16, label="Ceasefire Windows")
    ax1.axvspan(pd.Timestamp("2025-10-10"), pd.Timestamp("2026-11-30"), color="#15803d", alpha=0.11)
    ax1.set_title("A. Gaza Strip Monthly Conflict Fatalities (ACLED, Jan 2023 – Nov 2026)", fontsize=12, fontweight="bold", loc="left")
    ax1.set_ylabel("Reported Monthly Fatalities", fontsize=10.5)
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=4))

    obs_25_26 = rec[(rec["month"] >= "2025-01") & (rec["month"] <= "2026-12")].copy()
    ax2.plot(obs_25_26["dt"], obs_25_26["health_births_std"], color="#1d4e89", lw=2.6, marker="o", ms=5.5, label="MoH Live Births (Standardized to 30.44d Month)")
    moi_sub = obs_25_26.dropna(subset=["interior_births_std"])
    ax2.plot(moi_sub["dt"], moi_sub["interior_births_std"], color="#0e7490", lw=1.8, ls="--", marker="s", ms=4.5, label="MoI Civil Birth Registrations (Std.)")
    ax2.set_ylabel("Standardized Monthly Live Births", fontsize=10.5, color="#1d4e89")
    ax2.set_ylim(1500, 7500)
    ax2.tick_params(axis="y", labelcolor="#1d4e89")
    ax2.grid(True)

    ax2_r = ax2.twinx()
    ax2_r.plot(obs_25_26["dt"], obs_25_26["gest_kernel_fat"], color="#b93829", lw=2.2, ls="-.", marker="^", ms=4.5, label="Fitted 9–10m ACLED Fatality Kernel (Inverted Axis)")
    ax2_r.set_ylim(-150, 3050)
    ax2_r.invert_yaxis()
    ax2_r.set_ylabel("Lagged ACLED Fatalities 9–10 Mo. Earlier (Inverted)", fontsize=10.5, color="#b93829")
    ax2_r.tick_params(axis="y", labelcolor="#b93829")
    from scipy import stats as _st
    _kr, _kp = _st.pearsonr(obs_25_26["gest_kernel_fat"], obs_25_26["health_births_std"])
    ax2.set_title(f"B. 2025–2026 Monthly Birth Counts Mirror ACLED Fatalities 9–10 Months Earlier (Fitted 9–10m Kernel r = {_kr:.2f}, p = {_kp:.1e})", fontsize=11.4, fontweight="bold", loc="left")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)
    fig.tight_layout()
    save_both(fig, "fig1_aligned_mortality_and_births")

    # Figure 2: Cross-Correlation Lag Spectrum & Dose-Response
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.3))
    ax1.axhline(0, color="#475569", lw=1)
    ci_bound = 1.96 / np.sqrt(len(obs_25_26))
    ax1.axhspan(-ci_bound, ci_bound, color="#94a3b8", alpha=0.18, label="95% White-Noise Null Band")
    ax1.plot(ccf["lag_k"], ccf["r_linear"], color="#1d4e89", lw=2.3, marker="o", ms=5, label="Linear Pearson r(k)")
    ax1.plot(ccf["lag_k"], ccf["r_prewhitened"], color="#b93829", lw=2.1, ls="--", marker="s", ms=4.8, label="AR(1) Pre-Whitened CCF (Causal Shock)")
    ax1.axvline(0, color="#64748b", ls=":", lw=1.2)
    ax1.axvline(9, color="#15803d", ls="--", lw=1.5, label="9-Month Gestation Lag (k = 9)")
    ax1.set_title("A. Cross-Correlation Profile Across Lags (-4 to +14 Mo.)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Lag k in Months (k < 0: Placebo Leads | k > 0: Past Fatalities)")
    ax1.set_ylabel("Correlation with Standardized Births")
    ax1.set_ylim(-0.96, 0.55)
    ax1.set_xticks(range(-4, 15, 2))
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    ax2.scatter(obs_25_26["gest_kernel_fat"], obs_25_26["health_births_std"], c=np.arange(len(obs_25_26)), cmap="YlGnBu", s=65, edgecolor="#16191d", linewidth=0.7, zorder=4)
    offsets = {"2025-04": (7, -11), "2025-11": (7, 4), "2026-04": (7, 5), "2026-05": (-46, -12), "2026-07": (7, 5), "2026-10": (9, 3), "2026-11": (9, 2), "2026-12": (-16, -26)}
    for _, r_row in obs_25_26.iterrows():
        m_lbl = r_row["month"]
        if m_lbl in offsets:
            ax2.annotate(m_lbl, (r_row["gest_kernel_fat"], r_row["health_births_std"]), textcoords="offset points", xytext=offsets[m_lbl], fontsize=8.2, fontweight="bold")
    x_grid = np.linspace(0, 3150, 200)
    slope, intercept = np.polyfit(obs_25_26["gest_kernel_fat"], np.log(obs_25_26["health_births_std"]), 1)
    _ly = np.log(obs_25_26["health_births_std"])
    _r2 = 1 - np.sum((_ly - (intercept + slope * obs_25_26["gest_kernel_fat"])) ** 2) / np.sum((_ly - _ly.mean()) ** 2)
    ax2.plot(x_grid, np.exp(intercept + slope * x_grid), color="#b93829", lw=2.2, label=f"Semi-Log Fit (R² = {_r2*100:.1f}%)")
    ax2.axhline(4787, color="#475569", ls=":", lw=1.4, label="2022 Peacetime Baseline (4,787/mo)")
    ax2.set_xlim(-80, 3300)
    ax2.set_ylim(1650, 7700)
    ax2.set_title("B. Conception-Lag Fatalities vs. Standardized Births", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Fitted 9–10 Mo. Lag ACLED Fatality Kernel (Std.)")
    ax2.set_ylabel("Standardized Monthly Live Births (30.44d Month)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    save_both(fig, "fig2_ccf_and_dose_response")

    # Figure 3: Option B Reconstructed 2023-2026 Trajectory (Blind v2 + 38k Calibrated) & Annual Totals
    blind_mle = int(opt_meta["unconstrained_blind_2024_mle"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.9), gridspec_kw={"width_ratios": [2.25, 1]})
    ax1.plot(rec["dt"], rec["counterfactual_no_war_births"], color="#64748b", ls=":", lw=1.9, label="Seasonal No-War Counterfactual (<59k/yr)")
    ax1.fill_between(rec["dt"], rec["pi95_low_counts"], rec["pi95_high_counts"], color="#b86b14", alpha=0.20, label="95% Monte Carlo PI (38k-Calibrated)")
    ax1.plot(rec["dt"], rec["uncon_ensemble_mean"], color="#7c3aed", lw=1.7, ls="--", label=f"Stage A: Unconstrained Blind v2 (2024 = {blind_mle:,} MLE)")
    ax1.plot(rec["dt"], rec["ensemble_mean"], color="#b86b14", lw=2.2, ls="-", label="Stage B: 38,000 MoH-Calibrated Ensemble")
    b24 = rec[(rec["month"] >= "2024-01") & (rec["month"] <= "2024-12")]
    ax1.plot(b24["dt"], b24["ensemble_mean"], color="#92400e", lw=2.6, marker="D", ms=5.0, label="2024 Calibrated Monthly Backcast (Sum = 38,000)")
    obs_p = rec[rec["health_births"].notna()]
    ax1.plot(obs_p["dt"], obs_p["health_births"], color="#1d4e89", lw=2.5, marker="o", ms=5.4, zorder=5, label="Observed 2025–2026 Births (MoH CSV)")
    now_p = rec[(rec["month"] >= "2025-01") & rec["health_births"].isna()]
    if len(now_p):
        ax1.plot(now_p["dt"], now_p["ensemble_mean"], color="#15803d", lw=2.3, marker="s", ms=5.4, zorder=5, label="2026 Nowcast")

    ax1.axvline(pd.Timestamp("2023-10-07"), color="#b93829", ls="--", lw=1.3)
    ax1.axvline(pd.Timestamp("2024-07-01"), color="#1d4e89", ls="--", lw=1.5)
    ax1.text(pd.Timestamp("2023-10-14"), 6350, "War Onset\n(Oct 2023)", color="#b93829", fontsize=8.3, fontweight="bold")
    ax1.text(pd.Timestamp("2024-07-10"), 8450, "+9 Mo. Cliff\n(Jul 2024)", color="#1d4e89", fontsize=8.3, fontweight="bold")
    ax1.set_title("A. Reconstructed Gaza Monthly Live Births (2023–2026): Blind v2 & 38k-Calibrated Backcast", fontsize=11.3, fontweight="bold")
    ax1.set_ylabel("Monthly Live Births (Exact Calendar Month)")
    ax1.set_ylim(0, 9600)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.93)

    row_24_uncon = ann[ann["period"].str.startswith("2024 Full Year — Unconstrained")].iloc[0]
    row_24_cal = ann[ann["period"].str.startswith("2024 Full Year — Official")].iloc[0]
    row_25 = ann[ann["period"].str.startswith("2025 Full Year")].iloc[0]
    row_26 = ann[ann["period"].str.startswith("2026 Full Year")].iloc[0]

    years_lbl = ["2022\nPre-War\n(MoH)", "2024\nBlind v2\n(95% PI)", "2024\nMoH Total\n(Calib.)", "2025\nObserved\n(CSV)", "2026\nObserved\n(CSV)"]
    vals = [57442, row_24_uncon["estimate_mean"], row_24_cal["estimate_mean"], row_25["estimate_mean"], row_26["estimate_mean"]]
    cf_vals = [57442, row_24_uncon["counterfactual_no_war"], row_24_cal["counterfactual_no_war"], row_25["counterfactual_no_war"], row_26["counterfactual_no_war"]]
    yerr_lo = [0, row_24_uncon["estimate_mean"] - row_24_uncon["pi95_low"], 0, 0, row_26["estimate_mean"] - row_26["pi95_low"]]
    yerr_hi = [0, row_24_uncon["pi95_high"] - row_24_uncon["estimate_mean"], 0, 0, row_26["pi95_high"] - row_26["estimate_mean"]]
    colors = ["#475569", "#7c3aed", "#b86b14", "#1d4e89", "#15803d"]
    x_pos = np.arange(len(years_lbl))
    ax2.bar(x_pos, cf_vals, width=0.62, color="#e2e8f0", edgecolor="#94a3b8", ls="--", label="No-War Counterfactual (<59k/yr)")
    ax2.bar(x_pos, vals, width=0.48, color=colors, alpha=0.92, yerr=[yerr_lo, yerr_hi], capsize=4, error_kw={"lw": 1.4})
    for i, (xp, v) in enumerate(zip(x_pos, vals)):
        ax2.text(xp, v + yerr_hi[i] + 1000, f"{int(round(v)):,}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(years_lbl, fontsize=8.0)
    ax2.set_ylim(0, 68000)
    ax2.set_ylabel("Annual Live Births")
    ax2.set_title("B. Annual Totals vs. Counterfactual", fontsize=11.3, fontweight="bold")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)
    fig.tight_layout()
    save_both(fig, "fig3_reconstructed_2023_2026_backcast")


def stage_datasets_code_and_bundle() -> None:
    panel = pd.read_csv(OUT_DIR / "gaza_monthly_panel_2018_2026.csv")
    acled_cols = [
        "month", "year", "cal_month", "days_in_month",
        "acled_gaza_pv_events", "acled_gaza_pv_fatalities", "acled_gaza_pv_fat_std",
        "acled_gaza_ct_events", "acled_gaza_ct_fatalities", "acled_gaza_ct_fat_std",
        "acled_gaza_demo_events",
        "acled_fat_north_gaza", "acled_fat_gaza_city", "acled_fat_deir_al_balah",
        "acled_fat_khan_younis", "acled_fat_rafah",
        "acled_wb_pv_events", "acled_wb_pv_fatalities",
    ]
    acled_clean = panel[acled_cols].copy()
    acled_clean.to_csv(DL_DATA / "acled_gaza_monthly_conflict_2018_2026.csv", index=False)

    pop = pd.read_csv(DATA_DIR / "hdx_hapi_population_pse.csv", comment="#")
    gaza_pop = pop[pop["admin1_name"] == "Gaza Strip"].copy()
    gaza_pop.to_csv(DL_DATA / "gaza_wra_population_baseline_2023.csv", index=False)

    shutil.copy2(DATA_DIR / "gaza-monthly-birth-counts-2025-2026-assumed.csv", DL_DATA / "gaza-monthly-birth-counts-2025-2026-assumed.csv")
    for csv_name in [
        "gaza_monthly_panel_2018_2026.csv",
        "gaza_births_reconstructed_2023_2026.csv",
        "annual_and_period_birth_estimates.csv",
        "lag_cross_correlation_profile.csv",
        "dlm_model_comparison.csv",
        "backcast_cross_validation_results.csv",
    ]:
        shutil.copy2(OUT_DIR / csv_name, DL_DATA / csv_name)

    req_txt = "numpy>=2.0\npandas>=2.2\nscipy>=1.13\nstatsmodels>=0.14\nmatplotlib>=3.9\nopenpyxl>=3.1\nscikit-learn>=1.5\n"
    (BASE_DIR / "requirements.txt").write_text(req_txt)
    (DL_CODE / "requirements.txt").write_text(req_txt)
    shutil.copy2(BASE_DIR / "README.md", DL_CODE / "README.md")
    for cf in sorted(SRC_DIR.glob("*.py")):
        shutil.copy2(cf, DL_CODE / cf.name)

    zip_path = STAGING_DIR / "gaza_birth_study_replication_package.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder_name, folder_path in [("data", DL_DATA), ("figures", DL_FIGS), ("src", DL_CODE)]:
            for fp in sorted(folder_path.iterdir()):
                arcname = fp.name if fp.name in ("README.md", "requirements.txt") else f"{folder_name}/{fp.name}"
                zf.write(fp, arcname=arcname)

    rec = pd.read_csv(OUT_DIR / "gaza_births_reconstructed_2023_2026.csv")
    ccf = pd.read_csv(OUT_DIR / "lag_cross_correlation_profile.csv")
    ann = pd.read_csv(OUT_DIR / "annual_and_period_birth_estimates.csv")
    dlm = pd.read_csv(OUT_DIR / "dlm_model_comparison.csv")
    cv = pd.read_csv(OUT_DIR / "backcast_cross_validation_results.csv")
    opt_meta = json.loads((OUT_DIR / "refined_option_b_metadata.json").read_text())

    sp = spec_from_file_location("val_mod", SRC_DIR / "04_validate_and_backcast.py")
    val_mod = module_from_spec(sp)
    sp.loader.exec_module(val_mod)

    # Add educational static unanchored fallacy curve (on identical secular GFR baseline) + refined OOS wave-to-wave predictions
    STD_D = 365.25 / 12.0
    p_all = panel.copy()
    gfr_all = val_mod.compute_baseline_gfr(p_all)
    p_all["c_static"] = 1.5918 * np.exp(-0.3705 * (p_all["acled_gaza_pv_fat_std"] / 1000.0))
    idx_o23 = p_all.index[p_all["month"] == "2023-10"][0]
    m_o23_rate = (p_all.loc[idx_o23, "acled_gaza_pv_fatalities"] * (STD_D / 25.0)) / 1000.0
    p_all.loc[idx_o23, "c_static"] = 1.5918 * ((6.0 / 31.0) + (25.0 / 31.0) * np.exp(-0.3705 * m_o23_rate))
    p_all["pred_static_unanchored"] = (
        gfr_all * p_all["wra_est"] * (p_all["days_in_month"] / STD_D)
        * (0.0142 * p_all["c_static"].shift(8) + 0.5850 * p_all["c_static"].shift(9) + 0.4008 * p_all["c_static"].shift(10))
    ).round(1)
    p_all["gest_kernel_fat"] = (
        0.0142 * p_all["acled_gaza_pv_fat_std"].shift(8)
        + 0.5850 * p_all["acled_gaza_pv_fat_std"].shift(9)
        + 0.4008 * p_all["acled_gaza_pv_fat_std"].shift(10)
    ).round(1)
    rec = rec.merge(p_all[["month", "pred_static_unanchored", "gest_kernel_fat"]], on="month", how="left")

    p21 = panel[panel["month"] >= "2021-01"].copy().reset_index(drop=True)
    y21 = p21["health_births"].values
    m21 = p21["month"].values
    obs_m = ~np.isnan(y21)
    m_25 = obs_m & (m21 >= "2025-01") & (m21 <= "2025-12")
    m_26 = obs_m & (m21 >= "2026-01") & (m21 <= "2026-12")
    fit_26_only = val_mod.fit_refined(p21, m_26, "sat_hill_conc", constrain_2024_total=None)
    fit_25_only = val_mod.fit_refined(p21, m_25, "sat_hill_conc", constrain_2024_total=None)
    p21["oos_backcast_from_2026"] = np.round(fit_26_only["mu_all"], 1)
    p21["oos_forecast_from_2025"] = np.round(fit_25_only["mu_all"], 1)
    rec = rec.merge(p21[["month", "oos_backcast_from_2026", "oos_forecast_from_2025"]], on="month", how="left")

    def clean_records(df_in: pd.DataFrame) -> list[dict]:
        return json.loads(df_in.to_json(orient="records"))

    blind_mle = int(opt_meta["unconstrained_blind_2024_mle"])
    blind_mc = int(opt_meta["unconstrained_blind_2024_mean"])
    blind_err = float(opt_meta["unconstrained_blind_2024_err_pct"])
    err_sign = "+" if blind_err > 0 else ""
    cal_h1 = int(opt_meta["calibrated_2024_h1"])
    cal_h2 = int(opt_meta["calibrated_2024_h2"])

    from scipy import stats as _stats
    _obs_diag = p_all[p_all["health_births_std"].notna() & p_all["gest_kernel_fat"].notna()]
    _n_obs = int(len(_obs_diag))
    _kr_val, _kp_val = _stats.pearsonr(_obs_diag["gest_kernel_fat"], _obs_diag["health_births_std"])
    _lag0_row = ccf.loc[ccf["lag_k"] == 0].iloc[0]
    _lag9_row = ccf.loc[ccf["lag_k"] == 9].iloc[0]

    dataset_catalog = [
        {
            "filename": "gaza_births_reconstructed_2023_2026.csv",
            "title": "Reconstructed Monthly Births & 2024 Backcasts (Blind v2 & 38k-Calibrated)",
            "category": "Primary Output",
            "rows": len(rec),
            "size_kb": round((DL_DATA / "gaza_births_reconstructed_2023_2026.csv").stat().st_size / 1024, 1),
            "path": "/files/data/gaza_births_reconstructed_2023_2026.csv",
            "description": f"48-month reconstructed Gaza birth trajectory with Stage A blind unconstrained v2 estimates (2024 = {blind_mle:,} MLE / {blind_mc:,} MC), secular fertility-decline counterfactuals (<59k/yr), and Stage B 38,000 MoH-calibrated monthly estimates & 95% intervals.",
            "content": (DL_DATA / "gaza_births_reconstructed_2023_2026.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "annual_and_period_birth_estimates.csv",
            "title": "Annual, Half-Year & Cumulative War Birth Deficit Estimates",
            "category": "Summary Output",
            "rows": len(ann),
            "size_kb": round((DL_DATA / "annual_and_period_birth_estimates.csv").stat().st_size / 1024, 1),
            "path": "/files/data/annual_and_period_birth_estimates.csv",
            "description": "Aggregated birth totals, seasonal no-war counterfactuals, 95% intervals, and percentage deficits for Blind v2 2024, 38,000-Calibrated 2024 H1/H2, 2025, 2026, and 3-year cumulative window.",
            "content": (DL_DATA / "annual_and_period_birth_estimates.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "gaza-monthly-birth-counts-2025-2026-assumed.csv",
            "title": "Observed Gaza Monthly Birth Counts (2025–2026 Input CSV)",
            "category": "Input Dataset",
            "rows": 24,
            "size_kb": round((DL_DATA / "gaza-monthly-birth-counts-2025-2026-assumed.csv").stat().st_size / 1024, 1),
            "path": "/files/data/gaza-monthly-birth-counts-2025-2026-assumed.csv",
            "description": "Compiled Palestinian Ministry of Health live births (2025-01 to 2026-12) and Ministry of Interior civil birth registrations (2026-02 to 2026-10) with source URLs.",
            "content": (DL_DATA / "gaza-monthly-birth-counts-2025-2026-assumed.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "acled_gaza_monthly_conflict_2018_2026.csv",
            "title": "ACLED Gaza Strip & Governorate Monthly Conflict Fatalities (2018–2026)",
            "category": "Input Dataset",
            "rows": len(acled_clean),
            "size_kb": round((DL_DATA / "acled_gaza_monthly_conflict_2018_2026.csv").stat().st_size / 1024, 1),
            "path": "/files/data/acled_gaza_monthly_conflict_2018_2026.csv",
            "description": "Monthly political-violence and civilian-targeting events and fatalities in the Gaza Strip (disaggregated across 5 governorates) and West Bank from ACLED.",
            "content": (DL_DATA / "acled_gaza_monthly_conflict_2018_2026.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "gaza_monthly_panel_2018_2026.csv",
            "title": "Full Harmonized Longitudinal Study Panel (2018–2026)",
            "category": "Harmonized Panel",
            "rows": len(panel),
            "size_kb": round((DL_DATA / "gaza_monthly_panel_2018_2026.csv").stat().st_size / 1024, 1),
            "path": "/files/data/gaza_monthly_panel_2018_2026.csv",
            "description": "Complete 108-month analysis panel combining 30.4375-day standardized ACLED fatalities (lags 0–12), dynamic WRA (15–49) denominators, and birth rates.",
            "content": (DL_DATA / "gaza_monthly_panel_2018_2026.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "lag_cross_correlation_profile.csv",
            "title": "Lag Cross-Correlation & Pre-Whitened Causal Diagnostics (-4 to +14 Mo.)",
            "category": "Diagnostics",
            "rows": len(ccf),
            "size_kb": round((DL_DATA / "lag_cross_correlation_profile.csv").stat().st_size / 1024, 1),
            "path": "/files/data/lag_cross_correlation_profile.csv",
            "description": "Pearson linear, log-log, Spearman rank, AR(1) pre-whitened, and first-differenced correlations across placebo leads and causal gestation lags.",
            "content": (DL_DATA / "lag_cross_correlation_profile.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "backcast_cross_validation_results.csv",
            "title": "Refined Wave-to-Wave Validation, 24-Fold LOOCV & Blind 2024 Accuracy",
            "category": "Diagnostics",
            "rows": len(cv),
            "size_kb": round((DL_DATA / "backcast_cross_validation_results.csv").stat().st_size / 1024, 1),
            "path": "/files/data/backcast_cross_validation_results.csv",
            "description": "Out-of-sample evaluation metrics across all 4 saturating seasonal specifications, including blind 2024 accuracy vs. official MoH 38,000.",
            "content": (DL_DATA / "backcast_cross_validation_results.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "dlm_model_comparison.csv",
            "title": "Negative Binomial Distributed Lag Model Comparison Table",
            "category": "Diagnostics",
            "rows": len(dlm),
            "size_kb": round((DL_DATA / "dlm_model_comparison.csv").stat().st_size / 1024, 1),
            "path": "/files/data/dlm_model_comparison.csv",
            "description": "Log-likelihood, AIC, BIC, dispersion alpha, R², RMSE, and MAPE across candidate distributed lag count regressions.",
            "content": (DL_DATA / "dlm_model_comparison.csv").read_text(encoding="utf-8"),
        },
        {
            "filename": "gaza_wra_population_baseline_2023.csv",
            "title": "Gaza Strip 2023 Age-Sex Population Pyramid Baseline (PCBS / HDX HAPI)",
            "category": "Input Dataset",
            "rows": len(gaza_pop),
            "size_kb": round((DL_DATA / "gaza_wra_population_baseline_2023.csv").stat().st_size / 1024, 1),
            "path": "/files/data/gaza_wra_population_baseline_2023.csv",
            "description": "Pre-war 5-year age-group population distribution establishing the 545,428 Women of Reproductive Age (15–49) Gaza Strip denominator.",
            "content": (DL_DATA / "gaza_wra_population_baseline_2023.csv").read_text(encoding="utf-8"),
        },
    ]

    figure_catalog = [
        {
            "id": "fig1",
            "title": "Figure 1 — Monthly ACLED Conflict Fatalities & +9-Month Mirror Tracking of Births",
            "caption": f"Top: Gaza Strip monthly political-violence and civilian-targeting fatalities (Jan 2023 – Nov 2026). Bottom: 2025–2026 standardized MoH & MoI birth counts overlaid against the inverted fitted 9–10 month lagged ACLED fatality kernel (r = {_kr_val:.3f}, n = {_n_obs}).",
            "png_path": "/files/figures/fig1_aligned_mortality_and_births.png",
            "svg_path": "/files/figures/fig1_aligned_mortality_and_births.svg",
            "png_kb": round((DL_FIGS / "fig1_aligned_mortality_and_births.png").stat().st_size / 1024, 1),
            "svg_kb": round((DL_FIGS / "fig1_aligned_mortality_and_births.svg").stat().st_size / 1024, 1),
            "svg_content": (DL_FIGS / "fig1_aligned_mortality_and_births.svg").read_text(encoding="utf-8"),
        },
        {
            "id": "fig2",
            "title": "Figure 2 — Cross-Correlation Lag Spectrum (-4 to +14 Mo.) & Dose–Response Fit",
            "caption": "Left: Raw Pearson r(k) and AR(1) pre-whitened causal shock correlation peaking sharply at k = 9 months while null at placebo leads and k = 0. Right: Empirical dose–response scatter and semi-log fit across 2025–2026.",
            "png_path": "/files/figures/fig2_ccf_and_dose_response.png",
            "svg_path": "/files/figures/fig2_ccf_and_dose_response.svg",
            "png_kb": round((DL_FIGS / "fig2_ccf_and_dose_response.png").stat().st_size / 1024, 1),
            "svg_kb": round((DL_FIGS / "fig2_ccf_and_dose_response.svg").stat().st_size / 1024, 1),
            "svg_content": (DL_FIGS / "fig2_ccf_and_dose_response.svg").read_text(encoding="utf-8"),
        },
        {
            "id": "fig3",
            "title": "Figure 3 — Reconstructed 2023–2026 Monthly Births (Blind v2 & 38k-Calibrated) & Annual Totals",
            "caption": f"Left: 48-month trajectory comparing Stage A Blind Unconstrained v2 (2024 = {blind_mle:,} MLE, {err_sign}{blind_err:.2f}% vs MoH) and Stage B 38,000 MoH-Calibrated Ensemble (H1 = {cal_h1:,}, H2 = {cal_h2:,}) with secular-trend counterfactual (<59k/yr). Right: Annual birth totals vs. counterfactual.",
            "png_path": "/files/figures/fig3_reconstructed_2023_2026_backcast.png",
            "svg_path": "/files/figures/fig3_reconstructed_2023_2026_backcast.svg",
            "png_kb": round((DL_FIGS / "fig3_reconstructed_2023_2026_backcast.png").stat().st_size / 1024, 1),
            "svg_kb": round((DL_FIGS / "fig3_reconstructed_2023_2026_backcast.svg").stat().st_size / 1024, 1),
            "svg_content": (DL_FIGS / "fig3_reconstructed_2023_2026_backcast.svg").read_text(encoding="utf-8"),
        },
    ]

    code_catalog = []
    for fn, role in [
        ("01_harmonize_panel.py", "Panel assembly, 30.44d month standardization & dynamic WRA reconstruction"),
        ("02_lag_diagnostics.py", "Cross-correlation, AR(1) pre-whitening, placebo leads & MoH-MoI audit"),
        ("03_fit_fertility_models.py", "Negative Binomial Distributed Lag & seasonality specification tests"),
        ("04_validate_and_backcast.py", "Option B: Stage A blind seasonal/saturating models + Stage B 38k MoH benchmark calibration"),
        ("05_generate_figures.py", "Standalone diagnostic and backcast figure generator"),
        ("06_package_public_assets.py", "Vector SVG export, replication ZIP builder & standalone web bundle packager"),
        ("requirements.txt", "Python package versions for exact environment reproduction"),
        ("README.md", "Project documentation and sequential execution instructions"),
    ]:
        fp = DL_CODE / fn
        if fp.exists():
            content = fp.read_text(encoding="utf-8")
            code_catalog.append({
                "filename": fn,
                "role": role,
                "lines": len(content.splitlines()),
                "size_kb": round(fp.stat().st_size / 1024, 1),
                "path": f"/files/code/{fn}",
                "content": content,
            })

    panel_slim_cols = [
        "month", "year", "cal_month", "days_in_month",
        "acled_gaza_pv_events", "acled_gaza_pv_fatalities", "acled_gaza_pv_fat_std",
        "acled_gaza_ct_events", "acled_gaza_ct_fatalities", "acled_gaza_ct_fat_std",
        "acled_fat_north_gaza", "acled_fat_gaza_city", "acled_fat_deir_al_balah",
        "acled_fat_khan_younis", "acled_fat_rafah",
        "acled_wb_pv_fatalities", "wra_est",
        "health_births", "health_births_std", "health_source_status",
        "interior_birth_registrations", "interior_births_std", "gfr_annualized_per_1000",
    ]
    rec_slim_cols = [
        "month", "year", "cal_month", "days_in_month",
        "acled_gaza_pv_fatalities", "acled_gaza_pv_fat_std",
        "acled_gaza_ct_fatalities", "acled_gaza_ct_fat_std",
        "acled_fat_north_gaza", "acled_fat_gaza_city", "acled_fat_deir_al_balah",
        "acled_fat_khan_younis", "acled_fat_rafah",
        "pv_fat_std_lag9", "gest_kernel_fat", "wra_est",
        "health_births", "health_births_std", "health_source_status",
        "interior_birth_registrations", "interior_births_std", "gfr_annualized_per_1000",
        "counterfactual_no_war_births",
        "uncon_ensemble_mean", "uncon_pi95_low", "uncon_pi95_high",
        "pred_sat_exp_floor", "pred_sat_hill_conc", "pred_sat_log_conc", "pred_sat_composite",
        "pred_static_unanchored", "oos_backcast_from_2026", "oos_forecast_from_2025",
        "ensemble_mean", "ensemble_median", "ci95_low_mean", "ci95_high_mean",
        "pi95_low_counts", "pi95_high_counts", "unified_births_best", "series_role",
    ]

    bundle = {
        "meta": {
            "generated_date": "2026-12-25",
            "zip_path": "/files/gaza_birth_study_replication_package.zip",
            "zip_size_kb": round(zip_path.stat().st_size / 1024, 1),
            "prewar_2022_births": 57442,
            "prewar_2022_monthly_avg": 4786.8,
            "wra_2023_baseline": 545428,
            "observed_2024_moh_total": 38000,
            "n_obs": _n_obs,
            "kernel_r": round(float(_kr_val), 4),
            "kernel_p": float(_kp_val),
            "kernel_r2_pct": round(float(_kr_val ** 2 * 100), 1),
            "lag0_r": round(float(_lag0_row["r_linear"]), 4),
            "lag0_p": round(float(_lag0_row["p_linear"]), 4),
            "lag9_r": round(float(_lag9_row["r_linear"]), 4),
            "lag9_p": float(_lag9_row["p_linear"]),
            "lag9_pw_r": round(float(_lag9_row["r_prewhitened"]), 4),
            "lag9_pw_p": round(float(_lag9_row["p_prewhitened"]), 4),
            "option_b": opt_meta,
        },
        "panel_2018_2026": clean_records(panel[panel_slim_cols]),
        "reconstructed_2023_2026": clean_records(rec[rec_slim_cols]),
        "ccf_profile": clean_records(ccf),
        "annual_summaries": clean_records(ann),
        "dlm_comparison": clean_records(dlm),
        "cross_validation": clean_records(cv),
        "datasets": dataset_catalog,
        "figures": figure_catalog,
        "code_files": code_catalog,
    }

    bundle_path = BASE_DIR / "webapp_data_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    shutil.copy2(bundle_path, BASE_DIR / "webapp" / "src" / "data" / "studyBundle.json")

    # Sync staged files to webapp/public/files
    pub_files = BASE_DIR / "webapp" / "public" / "files"
    if pub_files.exists():
        shutil.rmtree(pub_files)
    shutil.copytree(STAGING_DIR, pub_files)
    print(f"Repackaged all Option B assets -> studyBundle.json ({bundle_path.stat().st_size/1024:.1f} KB) & ZIP ({zip_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    export_publication_figures()
    stage_datasets_code_and_bundle()
