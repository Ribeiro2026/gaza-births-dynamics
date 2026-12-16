#!/usr/bin/env python3
"""
Phase 3: Cross-Correlation, Pre-Whitened Lag Profile, Placebo Lead Tests,
and MoH vs. MoI Civil Registration Diagnostics.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

from project_paths import ROOT as BASE_DIR, DATA_DIR, OUT_DIR, FIG_DIR, BUILD_DIR


def run_lag_diagnostics() -> None:
    panel = pd.read_csv(OUT_DIR / "gaza_monthly_panel_2018_2026.csv")
    panel["log_pv_fat"] = np.log1p(panel["acled_gaza_pv_fat_std"])
    panel["log_ct_fat"] = np.log1p(panel["acled_gaza_ct_fat_std"])
    panel["log_pv_ev"] = np.log1p(panel["acled_gaza_pv_ev_std"])
    panel["log_births"] = np.log(panel["health_births_std"])

    obs_mask = panel["health_births_std"].notna()
    obs_idx = panel.index[obs_mask]
    print(f"Observed birth months: {panel.loc[obs_idx[0], 'month']} to {panel.loc[obs_idx[-1], 'month']} (n={len(obs_idx)})")

    # Pre-whiten log_pv_fat over the conflict/post-war window (2023-10 to 2026-11) using AR(1)
    conflict_slice = panel[(panel["month"] >= "2023-10") & (panel["month"] <= "2026-11")].copy()
    ar_fit = ARIMA(conflict_slice["log_pv_fat"], order=(1, 0, 0)).fit()
    phi1 = ar_fit.arparams[0]
    mu_x = ar_fit.params["const"]
    print(f"\nAR(1) pre-whitening parameter on log(1 + ACLED_fat_std): phi1 = {phi1:.4f}")

    # Filter both log_pv_fat and log_births with (1 - phi1 * L)
    panel["pw_log_pv_fat"] = panel["log_pv_fat"] - phi1 * panel["log_pv_fat"].shift(1)
    panel["pw_log_births"] = panel["log_births"] - phi1 * panel["log_births"].shift(1)

    rows = []
    # Lag k: mortality at t-k predicting births at t.
    # k > 0 means past mortality -> future births; k < 0 means future mortality -> past births (placebo lead)
    for k in range(-4, 15):
        #Note: shift(k) shifts mortality forward by k rows so row t holds M_{t-k}
        x_raw = panel["acled_gaza_pv_fat_std"].shift(k)
        x_log = panel["log_pv_fat"].shift(k)
        x_ct_log = panel["log_ct_fat"].shift(k)
        x_ev_log = panel["log_pv_ev"].shift(k)
        x_pw = panel["pw_log_pv_fat"].shift(k)

        sub = pd.DataFrame({
            "y_raw": panel["health_births_std"],
            "y_log": panel["log_births"],
            "y_pw": panel["pw_log_births"],
            "x_raw": x_raw,
            "x_log": x_log,
            "x_ct_log": x_ct_log,
            "x_ev_log": x_ev_log,
            "x_pw": x_pw,
        }).loc[obs_idx]

        valid = sub.dropna(subset=["y_raw", "x_raw", "y_log", "x_log"])
        n = len(valid)
        if n < 10:
            continue

        r_lin, p_lin = stats.pearsonr(valid["x_raw"], valid["y_raw"])
        r_log, p_log = stats.pearsonr(valid["x_log"], valid["y_log"])
        rho_sp, p_sp = stats.spearmanr(valid["x_raw"], valid["y_raw"])
        r_ct, p_ct = stats.pearsonr(valid["x_ct_log"], valid["y_log"])
        r_ev, p_ev = stats.pearsonr(valid["x_ev_log"], valid["y_log"])

        # Newey-West HAC OLS t-stat for log_births ~ log_pv_fat at lag k
        X_ols = sm.add_constant(valid["x_log"])
        ols_hac = sm.OLS(valid["y_log"], X_ols).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        beta_log = ols_hac.params["x_log"]
        t_hac = ols_hac.tvalues["x_log"]
        p_hac = ols_hac.pvalues["x_log"]
        r2_log = ols_hac.rsquared

        # Pre-whitened correlation
        valid_pw = sub.dropna(subset=["y_pw", "x_pw"])
        if len(valid_pw) >= 10:
            r_pw, p_pw = stats.pearsonr(valid_pw["x_pw"], valid_pw["y_pw"])
        else:
            r_pw, p_pw = np.nan, np.nan

        # Also test first-differenced correlation: Delta log(B_t) vs Delta log(1 + M_{t-k})
        dy = panel["log_births"].diff()
        dx = panel["log_pv_fat"].diff().shift(k)
        valid_diff = pd.DataFrame({"dy": dy, "dx": dx}).loc[obs_idx].dropna()
        if len(valid_diff) >= 10 and valid_diff["dx"].std() > 0:
            r_diff, p_diff = stats.pearsonr(valid_diff["dx"], valid_diff["dy"])
        else:
            r_diff, p_diff = np.nan, np.nan

        rows.append({
            "lag_k": k,
            "n": n,
            "r_linear": r_lin,
            "p_linear": p_lin,
            "r_log_log": r_log,
            "p_log_log": p_log,
            "r2_log": r2_log,
            "spearman_rho": rho_sp,
            "p_spearman": p_sp,
            "beta_log_hac": beta_log,
            "t_hac": t_hac,
            "p_hac": p_hac,
            "r_prewhitened": r_pw,
            "p_prewhitened": p_pw,
            "r_first_diff": r_diff,
            "p_first_diff": p_diff,
            "r_civ_targ_log": r_ct,
            "r_events_log": r_ev,
        })

    ccf_df = pd.DataFrame(rows)
    ccf_df.to_csv(OUT_DIR / "lag_cross_correlation_profile.csv", index=False)

    print("\n=== Cross-Correlation & Lag Profile: ACLED Gaza Fatalities (t - k) vs. Monthly Births (t) ===")
    print("Note: k < 0 are Placebo Leads (future fatalities vs earlier births); k > 0 are Hypothesized Gestational Lags.")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 25)
    print(ccf_df.to_string(index=False, float_format=lambda v: f"{v:7.4f}"))

    # Test 2-month & 3-month gestational kernel averages around k=9 (e.g., 0.5*M_{t-9} + 0.25*M_{t-8} + 0.25*M_{t-10}
    # vs exact 38-40 week conception kernel: 0.15*M_{t-8} + 0.60*M_{t-9} + 0.25*M_{t-10})
    obs = panel.loc[obs_idx].copy()
    obs["kern_8_9_10"] = (
        0.15 * panel["acled_gaza_pv_fat_std"].shift(8)
        + 0.60 * panel["acled_gaza_pv_fat_std"].shift(9)
        + 0.25 * panel["acled_gaza_pv_fat_std"].shift(10)
    ).loc[obs_idx]
    obs["log_kern_8_9_10"] = np.log1p(obs["kern_8_9_10"])
    r_k_lin, p_k_lin = stats.pearsonr(obs["kern_8_9_10"], obs["health_births_std"])
    r_k_log, p_k_log = stats.pearsonr(obs["log_kern_8_9_10"], obs["log_births"])
    rho_k, p_rho_k = stats.spearmanr(obs["kern_8_9_10"], obs["health_births_std"])
    print(
        f"\nGestational Kernel [0.15*M_{{t-8}} + 0.60*M_{{t-9}} + 0.25*M_{{t-10}}]:\n"
        f"  Linear r = {r_k_lin:.4f} (p = {p_k_lin:.2e}, R^2 = {r_k_lin**2:.4f})\n"
        f"  Log-Log r = {r_k_log:.4f} (p = {p_k_log:.2e}, R^2 = {r_k_log**2:.4f})\n"
        f"  Spearman rho = {rho_k:.4f} (p = {p_rho_k:.2e})"
    )

    # MoH vs MoI registration diagnostics (2026-02 to 2026-10)
    moi = obs.dropna(subset=["interior_births_std"]).copy()
    moi["ratio_moi_to_moh"] = moi["interior_birth_registrations"] / moi["health_births"]
    r_moi_moh, p_moi_moh = stats.pearsonr(moi["health_births_std"], moi["interior_births_std"])
    r_moi_fat9, p_moi_fat9 = stats.pearsonr(np.log1p(moi["pv_fat_std_lag9"]), np.log(moi["interior_births_std"]))
    r_moh_fat9_sub, _ = stats.pearsonr(np.log1p(moi["pv_fat_std_lag9"]), np.log(moi["health_births_std"]))
    print("\n=== MoH (health_births) vs. MoI (interior_birth_registrations) Audit (2026-02 to 2026-10, n=9) ===")
    print(f"  Correlation MoH vs MoI standardized births: r = {r_moi_moh:.4f} (p = {p_moi_moh:.2e})")
    print(f"  MoI-to-MoH ratio median = {moi['ratio_moi_to_moh'].median():.4f}, mean = {moi['ratio_moi_to_moh'].mean():.4f}")
    print(f"  Lag-9 ACLED log-fatality correlation on 2026 overlap: MoI r = {r_moi_fat9:.4f} (p = {p_moi_fat9:.2e}) vs MoH r = {r_moh_fat9_sub:.4f}")
    print(moi[["month", "health_births", "interior_birth_registrations", "ratio_moi_to_moh", "pv_fat_std_lag9"]].to_string(index=False))


if __name__ == "__main__":
    run_lag_diagnostics()
