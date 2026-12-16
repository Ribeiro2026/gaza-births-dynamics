#!/usr/bin/env python3
"""
Phase 4: Fit Distributed Lag Count Models & Dynamic Susceptible-Pool / Recuperation
Fertility Models linking ACLED Gaza conflict fatalities to monthly live births.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels.api as sm
from statsmodels.genmod.families import NegativeBinomial, Poisson

from project_paths import ROOT as BASE_DIR, DATA_DIR, OUT_DIR, FIG_DIR, BUILD_DIR
STD_MONTH_DAYS = 365.25 / 12.0

# Official pre-war Gaza Strip baselines (Palestinian MoH / PCBS):
# 2021 live births = 56,658; 2022 live births = 57,442; 2023 WRA = 545,428
# In 2022, WRA was ~545,428 / 1.0255 = 531,865 => steady-state GFR = 57,442 / 531,865 = 0.10800 births/WRA/yr
# => 0.009000 births per WRA per standard 30.4375-day month (~4,909 births/std month at 545.4k WRA, or ~4,787 in 2022).
PREWAR_GFR_MONTHLY = (57442.0 / 12.0) / (545428.0 / 1.0255)  # 0.00900005 births / WRA / std month


def prepare_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    m = df["acled_gaza_pv_fat_std"].values

    # Note: In Oct 2023, hostilities began Oct 7 (6 full peacetime days out of 31 = 19.35% peacetime, 80.65% war).
    # Note also: Jan 19, 2025 ceasefire (18 war days, 13 truce days); Mar 18, 2025 escalation (17 truce, 14 war);
    # Oct 10, 2025 ceasefire (9.5 war days, 21.5 truce days). Monthly totals already reflect sum of days,
    # except for nonlinear saturation in Oct 2023 where 9,034 deaths occurred entirely in 25 days (Oct 7-31) while Oct 1-6 had 0!
    df["sin_m"] = np.sin(2 * np.pi * df["cal_month"] / 12.0)
    df["cos_m"] = np.cos(2 * np.pi * df["cal_month"] / 12.0)

    # Biological gestational conception kernel (an illustrative monthly lag kernel spanning lags 8, 9, 10)
    # Free lags 8, 9, 10 and combined kernel
    df["fat_lag8"] = df["acled_gaza_pv_fat_std"].shift(8)
    df["fat_lag9"] = df["acled_gaza_pv_fat_std"].shift(9)
    df["fat_lag10"] = df["acled_gaza_pv_fat_std"].shift(10)

    # In-utero exposure: average monthly standardized ACLED fatalities during gestation lags 1..7
    df["fat_inutero_1_7"] = sum(df["acled_gaza_pv_fat_std"].shift(k) for k in range(1, 8)) / 7.0
    df["fat_late_1_3"] = sum(df["acled_gaza_pv_fat_std"].shift(k) for k in range(1, 4)) / 3.0
    df["fat_early_4_7"] = sum(df["acled_gaza_pv_fat_std"].shift(k) for k in range(4, 8)) / 4.0
    df["fat_deliv_0"] = df["acled_gaza_pv_fat_std"]

    # Pre-conception deferred fertility pressure: average fatalities in the 5 months BEFORE the conception window (lags 11..15)
    df["fat_preconc_11_15"] = sum(df["acled_gaza_pv_fat_std"].shift(k) for k in range(11, 16)) / 5.0

    # Civilian targeting kernel
    df["ct_kern_8_10"] = (
        0.18 * df["acled_gaza_ct_fat_std"].shift(8)
        + 0.54 * df["acled_gaza_ct_fat_std"].shift(9)
        + 0.28 * df["acled_gaza_ct_fat_std"].shift(10)
    )

    # Exposure offset: WRA * (days_in_month / 30.4375)
    df["exposure_wra_months"] = df["wra_est"] * (df["days_in_month"] / STD_MONTH_DAYS)
    df["log_exposure"] = np.log(df["exposure_wra_months"])
    return df


def estimate_unconstrained_dlm(df: pd.DataFrame) -> dict:
    obs = df[df["health_births"].notna()].copy()
    y = obs["health_births"].values
    offset = obs["log_exposure"].values

    print("=== 1. Free Distributed Lag Regression around Conception Window (Lags 8, 9, 10) ===")
    X_free = sm.add_constant(obs[["fat_lag8", "fat_lag9", "fat_lag10"]] / 1000.0)
    glm_pois = sm.GLM(y, X_free, family=Poisson(), offset=offset).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    print(glm_pois.summary())

    # Derive empirical gestational kernel weights from free lag coefficients
    b8, b9, b10 = glm_pois.params["fat_lag8"], glm_pois.params["fat_lag9"], glm_pois.params["fat_lag10"]
    b_sum = b8 + b9 + b10
    w8, w9, w10 = b8 / b_sum, b9 / b_sum, b10 / b_sum
    print(f"\nEmpirical gestational lag weights: w8 = {w8:.4f}, w9 = {w9:.4f}, w10 = {w10:.4f} (total beta = {b_sum:.4f} per 1,000 deaths)")

    df["fat_conc_kernel"] = (
        w8 * df["fat_lag8"] + w9 * df["fat_lag9"] + w10 * df["fat_lag10"]
    )
    obs = df[df["health_births"].notna()].copy()

    # Test adding in-utero exposure (lags 1..7), delivery-month (lag 0), pre-conception recuperation (lags 11..15), and seasonality
    specs = {
        "M1_Conception_Only": ["fat_conc_kernel"],
        "M2_Conception_Plus_InUtero": ["fat_conc_kernel", "fat_inutero_1_7"],
        "M3_Conception_InUtero_Recuperation": ["fat_conc_kernel", "fat_inutero_1_7", "fat_preconc_11_15"],
        "M4_Full_With_DeliveryLag0": ["fat_conc_kernel", "fat_inutero_1_7", "fat_preconc_11_15", "fat_deliv_0"],
        "M5_Conception_Recuperation_Seasonality": ["fat_conc_kernel", "fat_inutero_1_7", "fat_preconc_11_15", "sin_m", "cos_m"],
        "M6_Log_Elasticity_DLM": ["log_conc", "log_inutero", "log_preconc"],
    }

    obs["log_conc"] = np.log1p(obs["fat_conc_kernel"])
    obs["log_inutero"] = np.log1p(obs["fat_inutero_1_7"])
    obs["log_preconc"] = np.log1p(obs["fat_preconc_11_15"])

    summary_rows = []
    for name, cols in specs.items():
        X = obs[cols].copy()
        if not cols[0].startswith("log_"):
            for c in cols:
                if c.startswith("fat_"):
                    X[c] = X[c] / 1000.0
        X = sm.add_constant(X)

        # Fit Negative Binomial via profile likelihood over dispersion alpha_nb
        def neg_ll_nb(log_alpha):
            alpha_nb = float(np.exp(log_alpha))
            res = sm.GLM(y, X, family=NegativeBinomial(alpha=alpha_nb), offset=offset).fit()
            return -res.llf

        opt = optimize.minimize_scalar(neg_ll_nb, bounds=(-9, 1), method="bounded")
        alpha_hat = float(np.exp(opt.x))
        fit_nb = sm.GLM(y, X, family=NegativeBinomial(alpha=alpha_hat), offset=offset).fit(
            cov_type="HAC", cov_kwds={"maxlags": 2}
        )
        mu_hat = fit_nb.predict(X, offset=offset)
        rmse = float(np.sqrt(np.mean((y - mu_hat) ** 2)))
        mape = float(np.mean(np.abs(y - mu_hat) / y) * 100.0)
        r2 = float(1.0 - np.sum((y - mu_hat) ** 2) / np.sum((y - np.mean(y)) ** 2))
        k_params = X.shape[1] + 1  # +1 for alpha_nb
        aic = float(-2.0 * fit_nb.llf + 2.0 * k_params)
        bic = float(-2.0 * fit_nb.llf + np.log(len(y)) * k_params)

        print(f"\n--- {name} (NB alpha={alpha_hat:.5f}, R2={r2:.4f}, RMSE={rmse:.1f}, MAPE={mape:.2f}%, AIC={aic:.1f}) ---")
        for p_name in fit_nb.params.index:
            print(
                f"  {p_name:20s}: coef = {fit_nb.params[p_name]:8.4f}, "
                f"SE_HAC = {fit_nb.bse[p_name]:7.4f}, z = {fit_nb.tvalues[p_name]:7.2f}, p = {fit_nb.pvalues[p_name]:.4f}"
            )
        summary_rows.append({
            "model": name,
            "n_params": k_params,
            "alpha_nb": alpha_hat,
            "llf": float(fit_nb.llf),
            "aic": aic,
            "bic": bic,
            "r2_counts": r2,
            "rmse": rmse,
            "mape_pct": mape,
        })

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "dlm_model_comparison.csv", index=False)
    return {"w8": float(w8), "w9": float(w9), "w10": float(w10)}


def fit_structural_demographic_models(df: pd.DataFrame, weights: dict) -> dict:
    """
    Fit structural cohort-conception-survival models anchored at pre-war peacetime
    equilibrium (2021-2022 Gaza live births: 56,658 and 57,442 => GFR_monthly = 0.009000/WRA/mo)
    and calibrated to 2025-01..2026-10 observed monthly births (n=22, down-weighting approximate 2026-09).

    Compares three dose-response & recuperation specifications for backcasting reliability:
      Model S1 (Semi-Log + Dynamic Deferred-Pool Recuperation + In-Utero Attrition):
        Conception hazard multiplier at month tau:
          h_conc(tau) = [1 + gamma * D_tau] * [(1 - f_min) * exp(-kappa * M_eff(tau)) + f_min]
        where:
          - At M = 0 and steady state (D_tau = 0), h_conc = 1.0 => matches pre-war PCBS baseline!
          - D_tau = rho * D_{tau-1} + (1 - h_conc(tau-1)) accumulates deferred desired conceptions
            during violent droughts and releases them during ceasefires (explaining why Nov 2025 &
            Aug-Oct 2026 exceed 6,000 births/month while pre-war steady state was ~4,850/month!).
          - f_min in [0, 0.35] is the physiological/behavioral survival fertility floor under extreme
            bombardment (tested both constrained f_min=0 and estimated/profiled).
          - In October 2023 (2023-10), Oct 1-6 (6/31 = 19.35% of month) had M=0 peacetime conceptions
            and Oct 7-31 (25/31 = 80.65% of month) experienced intense war onset (rate = 9034 * 30.4375 / 25).
          - Subsequent in-utero survival across gestation months tau+1..t:
            S_iu(t) = exp(-lambda_iu * mean(M*_{t-7..t-1}) / 1000)
    """
    panel = df[df["month"] >= "2021-01"].copy().reset_index(drop=True)
    n_tot = len(panel)
    months = panel["month"].values
    m_std = panel["acled_gaza_pv_fat_std"].values
    m_raw = panel["acled_gaza_pv_fatalities"].values
    days = panel["days_in_month"].values
    wra = panel["wra_est"].values
    y_obs = panel["health_births"].values
    is_approx = (panel["health_source_status"] == "approximate").values
    obs_mask = ~np.isnan(y_obs)

    idx_oct23 = int(np.where(months == "2023-10")[0][0])
    w8, w9, w10 = weights["w8"], weights["w9"], weights["w10"]

    def simulate_births(params, mode="dynamic_floor"):
        # Unpack parameters depending on mode
        if mode == "dynamic_floor":
            kappa, gamma, rho, lam_iu, f_min = params
        elif mode == "dynamic_semilog":
            kappa, gamma, rho, lam_iu = params
            f_min = 0.0
        elif mode == "dynamic_power":
            kappa, p_exp, gamma, rho, lam_iu = params
            f_min = 0.0
        elif mode == "static_unanchored":
            b0_mult, kappa, lam_iu = params
            gamma, rho, f_min = 0.0, 0.0, 0.0
        else:
            raise ValueError(mode)

        c_mult = np.ones(n_tot, dtype=float)
        d_pool = np.zeros(n_tot, dtype=float)

        for t in range(1, n_tot):
            d_pool[t] = rho * d_pool[t - 1] + max(0.0, 1.0 - c_mult[t - 1])
            recup = 1.0 + gamma * d_pool[t]

            if t == idx_oct23:
                # Oct 1-6 (6 days): peacetime M=0; Oct 7-31 (25 days): onset intensity
                m_oct_war_rate = (m_raw[t] * (STD_MONTH_DAYS / 25.0)) / 1000.0
                if mode == "dynamic_power":
                    supp_war = np.exp(-kappa * (m_oct_war_rate ** p_exp))
                else:
                    supp_war = f_min + (1.0 - f_min) * np.exp(-kappa * m_oct_war_rate)
                supp = (6.0 / 31.0) * 1.0 + (25.0 / 31.0) * supp_war
            else:
                mk = m_std[t] / 1000.0
                if mode == "dynamic_power":
                    supp = np.exp(-kappa * (max(mk, 0.0) ** p_exp))
                else:
                    supp = f_min + (1.0 - f_min) * np.exp(-kappa * mk)

            if mode == "static_unanchored":
                c_mult[t] = b0_mult * supp
            else:
                c_mult[t] = recup * supp

        # Convolve conceptions with gestational delivery kernel (lags 8, 9, 10) and apply in-utero survival
        mu_births = np.full(n_tot, np.nan)
        for t in range(10, n_tot):
            # Base steady-state births in calendar month t given resident WRA_t and days_in_month
            base_bt = PREWAR_GFR_MONTHLY * wra[t] * (days[t] / STD_MONTH_DAYS)
            conc_cohort = w8 * c_mult[t - 8] + w9 * c_mult[t - 9] + w10 * c_mult[t - 10]
            iu_exposure = np.mean(m_std[t - 7 : t]) / 1000.0
            iu_surv = np.exp(-lam_iu * iu_exposure)
            mu_births[t] = base_bt * conc_cohort * iu_surv

        return mu_births, c_mult, d_pool

    # Pre-war annual totals anchor: 2022 Gaza live births = 57,442 (already matched identically when M~0!)
    # Fit each structural model by Negative Binomial maximum likelihood on the 22 observed months
    # (down-weighting approximate 2026-09 slightly via weight=0.5 vs 1.0 for exact reported months)
    obs_weights = np.where(is_approx[obs_mask], 0.5, 1.0)
    y_fit = y_obs[obs_mask]

    def fit_mode(mode, x0, bounds):
        def obj(theta):
            model_params = theta[:-1]
            alpha_nb = np.exp(theta[-1])
            mu, _, _ = simulate_births(model_params, mode=mode)
            mu_obs = np.clip(mu[obs_mask], 1.0, 1e6)
            # Negative Binomial log-likelihood (NB2 parameterization: var = mu + alpha * mu^2)
            r = 1.0 / alpha_nb
            p = r / (r + mu_obs)
            ll = stats.nbinom.logpmf(np.round(y_fit).astype(int), r, p)
            return -float(np.sum(obs_weights * ll))

        res = optimize.minimize(obj, x0=x0, bounds=bounds, method="L-BFGS-B")
        best_params = res.x[:-1]
        alpha_nb = float(np.exp(res.x[-1]))
        mu_all, c_mult, d_pool = simulate_births(best_params, mode=mode)
        mu_obs = mu_all[obs_mask]

        # Unweighted log-likelihood for fair AIC/BIC across models
        r = 1.0 / alpha_nb
        ll_unw = float(np.sum(stats.nbinom.logpmf(np.round(y_fit).astype(int), r, r / (r + mu_obs))))
        k_p = len(res.x)
        aic = -2.0 * ll_unw + 2.0 * k_p
        bic = -2.0 * ll_unw + np.log(len(y_fit)) * k_p
        rmse = float(np.sqrt(np.mean((y_fit - mu_obs) ** 2)))
        mape = float(np.mean(np.abs(y_fit - mu_obs) / y_fit) * 100.0)
        r2 = float(1.0 - np.sum((y_fit - mu_obs) ** 2) / np.sum((y_fit - np.mean(y_fit)) ** 2))
        sum_2024 = float(np.sum(mu_all[(months >= "2024-01") & (months <= "2024-12")]))
        h1_2024 = float(np.sum(mu_all[(months >= "2024-01") & (months <= "2024-06")]))
        h2_2024 = float(np.sum(mu_all[(months >= "2024-07") & (months <= "2024-12")]))
        oct23_jun24 = float(np.sum(mu_all[(months >= "2023-10") & (months <= "2024-06")]))

        return {
            "mode": mode,
            "params": [float(v) for v in best_params],
            "alpha_nb": alpha_nb,
            "llf": ll_unw,
            "aic": float(aic),
            "bic": float(bic),
            "r2": r2,
            "rmse": rmse,
            "mape_pct": mape,
            "pred_2024_total": sum_2024,
            "pred_2024_h1": h1_2024,
            "pred_2024_h2": h2_2024,
            "pred_oct23_jun24_9m": oct23_jun24,
            "mu_all": mu_all,
            "c_mult": c_mult,
            "d_pool": d_pool,
            "raw_x": res.x,
            "bounds": bounds,
        }

    print("\n=== 2. Structural Demographic & Recuperation Model Suite ===")
    m_semilog = fit_mode(
        "dynamic_semilog",
        x0=[0.35, 0.20, 0.75, 0.05, -5.0],
        bounds=[(0.05, 2.0), (0.0, 1.5), (0.1, 0.98), (0.0, 0.5), (-10.0, 0.0)],
    )
    m_floor = fit_mode(
        "dynamic_floor",
        x0=[0.45, 0.20, 0.75, 0.05, 0.18, -5.0],
        bounds=[(0.05, 3.0), (0.0, 1.5), (0.1, 0.98), (0.0, 0.5), (0.05, 0.40), (-10.0, 0.0)],
    )
    m_power = fit_mode(
        "dynamic_power",
        x0=[0.35, 0.85, 0.20, 0.75, 0.05, -5.0],
        bounds=[(0.05, 2.0), (0.30, 1.50), (0.0, 1.5), (0.1, 0.98), (0.0, 0.5), (-10.0, 0.0)],
    )
    m_static = fit_mode(
        "static_unanchored",
        x0=[1.40, 0.38, 0.02, -5.0],
        bounds=[(0.5, 2.5), (0.05, 2.0), (0.0, 0.5), (-10.0, 0.0)],
    )

    for res in [m_semilog, m_floor, m_power, m_static]:
        print(
            f"  {res['mode']:20s} | R2={res['r2']:.4f} | RMSE={res['rmse']:6.1f} | MAPE={res['mape_pct']:5.2f}% | "
            f"AIC={res['aic']:6.1f} | BIC={res['bic']:6.1f} | "
            f"2024 Total={res['pred_2024_total']:,.0f} (H1={res['pred_2024_h1']:,.0f}, H2={res['pred_2024_h2']:,.0f}) | "
            f"Oct23-Jun24(9m)={res['pred_oct23_jun24_9m']:,.0f} | params={[round(p, 4) for p in res['params']]}"
        )

    # Save structural comparison table
    struct_rows = [
        {k: v for k, v in res.items() if k not in ("mu_all", "c_mult", "d_pool", "raw_x", "bounds")}
        for res in [m_semilog, m_floor, m_power, m_static]
    ]
    with open(OUT_DIR / "structural_models_summary.json", "w") as f:
        json.dump({"kernel_weights": weights, "models": struct_rows}, f, indent=2)

    return {"panel": panel, "semilog": m_semilog, "floor": m_floor, "power": m_power, "static": m_static}


if __name__ == "__main__":
    panel_df = pd.read_csv(OUT_DIR / "gaza_monthly_panel_2018_2026.csv")
    feat_df = prepare_features(panel_df)
    w_dict = estimate_unconstrained_dlm(feat_df)
    fit_structural_demographic_models(feat_df, w_dict)
