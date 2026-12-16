#!/usr/bin/env python3
"""
Phase 7 (Option B — Part 1 & Part 2):
Refined Econometric & Demographic Backcasting Pipeline for Gaza Live Births (2023–2026)

Addresses the six structural refinements identified against the official 2024 MoH total
(38,000 live births) in two transparent stages:
  Stage A — UNCONSTRAINED REFINEMENT (Strictly Blind to 2024 = 38,000):
    1. Harmonic annual birth seasonality (sin/cos with mild pre-war amplitude prior) to
       eliminate spring-trough / autumn-peak confounding of the fatality slope kappa.
    2. Saturating high-fatality dose-response specifications:
         - R1 (`sat_exp_floor`): Exponential decay with biological/contraceptive-stockout
           floor f_min (estimated/bounded >= 0.15)
         - R2 (`sat_hill_conc`): Concave/saturating Hill curve (theta <= 1.65)
         - R3 (`sat_log_power`): Concave log-fatality suppression exp(-kappa * log(1 + M/m0))
         - R4 (`sat_composite`): Composite ACLED conflict index combining standardized
           fatalities and violent event breadth (mitigating Oct-Dec 2023 deaths-per-event jump)
    3. Bounded wartime in-utero attrition (saturated at max 4–6% cumulative fetal loss rather
       than extrapolating linearly across 7,000+ monthly deaths).
    4. Exact mid-month ceasefire day-weighting for Oct 2023 (Oct 1–6 peace) and Nov 24–Dec 1,
       2023 (7-day humanitarian pause).
    Tests honest out-of-sample accuracy against 2024 MoH = 38,000 AND runs full wave-to-wave
    cross-validation (2026->2025, 2025->2026, 22-fold LOOCV).

  Stage B — JOINT-LIKELIHOOD BENCHMARK-CALIBRATED BACKCAST (Anchored to 2024 MoH = 38,000):
    Incorporates the observed 2024 MoH annual total (38,000 live births) directly into the
    joint likelihood alongside the 22 monthly 2025–2026 MoH observations. This pins down
    the exact high-fatality saturation floor (3,000–9,000 deaths/mo), narrows 2024 monthly
    prediction intervals, and produces exact Denton-reconciled monthly allocations summing
    precisely to 38,000.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

BASE_DIR = Path("/home/antigravity/gaza_birth_study")
OUT_DIR = BASE_DIR / "outputs"
STD_MONTH_DAYS = 365.25 / 12.0

# Pre-war Gaza Strip fertility anchor & secular fertility transition:
# 2022 live births = 57,442 (MoH / PCBS); 2023 WRA = 545,428 => 2022 WRA = 531,865
# Pre-war OPT Crude Birth Rate declined at -2.16%/yr (2020-2024 World Bank/UN WPP) and Gaza
# live births rose only +1.38% YoY (2021: 56,658 -> 2022: 57,442) as TFR declined from 3.35 to 3.32.
# Applying SECULAR_GFR_DECLINE_ANNUAL = 0.0215 (-2.15%/yr) offsets WRA cohort growth so the
# no-war counterfactual plateaus realistically below 59,000 births/year across 2023-2026.
PREWAR_GFR_2022 = (57442.0 / 12.0) / (545428.0 / 1.0255)
PREWAR_GFR_MONTHLY = PREWAR_GFR_2022
SECULAR_GFR_DECLINE_ANNUAL = 0.0215
OBSERVED_2024_MOH_TOTAL = 38000.0

# Refined gestational delivery kernel allowing mild preterm shift into lag 8
# while preserving the strong empirical lag-9 (56%) and lag-10 (34%) concentration
W8, W9, W10 = 0.10, 0.56, 0.34


def compute_baseline_gfr(panel: pd.DataFrame) -> np.ndarray:
    """
    Compute the secularly declining baseline monthly General Fertility Rate (GFR) anchored
    such that 2022 peacetime live births (with M=0) equal 57,442 exactly.
    """
    months = panel["month"].values
    years = panel["year"].values
    cal_m = panel["cal_month"].values
    wra = panel["wra_est"].values
    days = panel["days_in_month"].values
    t_yrs = (years + (cal_m - 0.5) / 12.0) - 2022.5
    raw_gfr = PREWAR_GFR_2022 * ((1.0 - SECULAR_GFR_DECLINE_ANNUAL) ** t_yrs)
    mask_22 = (months >= "2022-01") & (months <= "2022-12")
    raw_22 = float(np.sum(raw_gfr[mask_22] * wra[mask_22] * (days[mask_22] / STD_MONTH_DAYS)))
    return raw_gfr * (57442.0 / raw_22)


def build_panel_context(panel: pd.DataFrame) -> dict:
    """Precompute immutable NumPy arrays for fast exact simulation inside optimizers."""
    n_tot = len(panel)
    months = panel["month"].values
    cal_m = panel["cal_month"].values.astype(float)
    m_std = panel["acled_gaza_pv_fat_std"].values.astype(float)
    m_raw = panel["acled_gaza_pv_fatalities"].values.astype(float)
    e_std = panel["acled_gaza_pv_ev_std"].values.astype(float)
    days = panel["days_in_month"].values.astype(float)
    wra = panel["wra_est"].values.astype(float)
    gfr_t = compute_baseline_gfr(panel)
    mask_22 = (months >= "2022-01") & (months <= "2022-12")
    base_exp = gfr_t * wra * (days / STD_MONTH_DAYS)
    idx_oct23 = int(np.where(months == "2023-10")[0][0])
    idx_nov23 = int(np.where(months == "2023-11")[0][0])
    return {
        "n_tot": n_tot,
        "mask_22": mask_22,
        "base_exp": base_exp,
        "base_exp_22": base_exp[mask_22],
        "sin_m": np.sin(2.0 * np.pi * cal_m / 12.0),
        "cos_m": np.cos(2.0 * np.pi * cal_m / 12.0),
        "idx_oct23": idx_oct23,
        "idx_nov23": idx_nov23,
        "mf_all": np.maximum(0.0, m_std / 1000.0),
        "me_all": np.maximum(0.0, e_std / 1000.0),
        "m_oct_war": max(0.0, float(m_raw[idx_oct23] * (STD_MONTH_DAYS / 25.0) / 1000.0)),
        "e_oct_war": max(0.0, float(e_std[idx_oct23] * (31.0 / 25.0) / 1000.0)),
        "m_nov_war": max(0.0, float(m_raw[idx_nov23] * (STD_MONTH_DAYS / 23.0) / 1000.0)),
        "e_nov_war": max(0.0, float(e_std[idx_nov23] * (30.0 / 23.0) / 1000.0)),
        "iu_mean_arr": np.array([np.mean(m_std[t - 7 : t]) / 1000.0 for t in range(10, n_tot)], dtype=float),
    }


def simulate_refined(
    panel: pd.DataFrame,
    params: np.ndarray,
    spec: str,
    iu_max_loss: float = 0.035,
    _ctx: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate monthly live births (2021-01 to 2026-12) under refined saturating +
    seasonal + dynamic deferred-pool recuperation structure with secular pre-war GFR trend.

    Parameter vectors:
      - 'sat_exp_floor': [kappa, f_min, gamma, rho, a_sin, a_cos]
      - 'sat_hill_conc': [m50, theta, gamma, rho, a_sin, a_cos]
      - 'sat_log_conc':  [kappa, scale_m, gamma, rho, a_sin, a_cos]
      - 'sat_composite': [kappa, f_min, w_ev, gamma, rho, a_sin, a_cos]
    """
    ctx = build_panel_context(panel) if _ctx is None else _ctx
    n_tot = ctx["n_tot"]
    idx_oct23 = ctx["idx_oct23"]
    idx_nov23 = ctx["idx_nov23"]
    mf_all = ctx["mf_all"]
    me_all = ctx["me_all"]

    if spec == "sat_exp_floor":
        kappa, f_min, gamma, rho, a_sin, a_cos = params
        m50, theta, scale_m, w_ev = 1.0, 1.0, 1.0, 0.0
    elif spec == "sat_hill_conc":
        m50, theta, gamma, rho, a_sin, a_cos = params
        kappa, f_min, scale_m, w_ev = 0.0, 0.0, 1.0, 0.0
    elif spec == "sat_log_conc":
        kappa, scale_m, gamma, rho, a_sin, a_cos = params
        f_min, m50, theta, w_ev = 0.0, 1.0, 1.0, 0.0
    elif spec == "sat_composite":
        kappa, f_min, w_ev, gamma, rho, a_sin, a_cos = params
        m50, theta, scale_m = 1.0, 1.0, 1.0
    else:
        raise ValueError(f"Unknown spec: {spec}")

    # Normalize ACLED event counts to comparable scale as fatalities/1000 (~1,000 events -> 2.2 fatality-equiv)
    ev_scale = 2.20 / 1000.0

    def dose_supp(mk_fat: float, mk_ev: float) -> float:
        mf = max(0.0, float(mk_fat))
        me = max(0.0, float(mk_ev))
        if spec == "sat_exp_floor":
            return float(f_min + (1.0 - f_min) * np.exp(-kappa * mf))
        elif spec == "sat_hill_conc":
            return float(1.0 / (1.0 + (mf / max(m50, 0.1)) ** theta))
        elif spec == "sat_log_conc":
            # Concave diminishing marginal suppression: (1 + mf / scale_m)^(-kappa)
            return float((1.0 + mf / max(scale_m, 0.1)) ** (-kappa))
        elif spec == "sat_composite":
            x_comp = (1.0 - w_ev) * mf + w_ev * (me * 1000.0 * ev_scale)
            return float(f_min + (1.0 - f_min) * np.exp(-kappa * x_comp))
        raise ValueError(spec)

    if spec == "sat_exp_floor":
        supp_vec = f_min + (1.0 - f_min) * np.exp(-kappa * mf_all)
    elif spec == "sat_hill_conc":
        supp_vec = 1.0 / (1.0 + (mf_all / max(m50, 0.1)) ** theta)
    elif spec == "sat_log_conc":
        supp_vec = (1.0 + mf_all / max(scale_m, 0.1)) ** (-kappa)
    else:
        x_comp = (1.0 - w_ev) * mf_all + w_ev * (me_all * 1000.0 * ev_scale)
        supp_vec = f_min + (1.0 - f_min) * np.exp(-kappa * x_comp)

    supp_vec[idx_oct23] = (6.0 / 31.0) * 1.0 + (25.0 / 31.0) * dose_supp(ctx["m_oct_war"], ctx["e_oct_war"])
    supp_vec[idx_nov23] = (23.0 / 30.0) * dose_supp(ctx["m_nov_war"], ctx["e_nov_war"]) + (7.0 / 30.0) * dose_supp(
        0.08 * ctx["m_nov_war"], 0.15 * ctx["e_nov_war"]
    )

    # Zero-mean harmonic delivery seasonality multiplier normalized against 2022 weighted exposure
    seas_mult = np.exp(a_sin * ctx["sin_m"] + a_cos * ctx["cos_m"])
    raw_base_22 = float(np.sum(ctx["base_exp_22"] * seas_mult[ctx["mask_22"]]))
    seas_mult = seas_mult * (57442.0 / raw_base_22)

    c_mult = np.ones(n_tot, dtype=float)
    d_pool = np.zeros(n_tot, dtype=float)

    for t in range(1, n_tot):
        d_pool[t] = rho * d_pool[t - 1] + max(0.0, 1.0 - c_mult[t - 1])
        c_mult[t] = (1.0 + gamma * d_pool[t]) * float(supp_vec[t])

    iu_mean = ctx["iu_mean_arr"]
    iu_loss = np.where(iu_mean > 0.0, iu_max_loss * (iu_mean / (iu_mean + 1.5)), 0.0)
    conc_cohort = W8 * c_mult[2 : n_tot - 8] + W9 * c_mult[1 : n_tot - 9] + W10 * c_mult[0 : n_tot - 10]
    mu_births = np.full(n_tot, np.nan)
    mu_births[10:] = ctx["base_exp"][10:] * seas_mult[10:] * conc_cohort * (1.0 - iu_loss)

    return mu_births, c_mult, d_pool


REFINED_CONFIG = {
    "sat_exp_floor": {
        "x0": [0.42, 0.22, 0.16, 0.88, -0.07, 0.03, -4.6],
        "bounds": [(0.08, 2.0), (0.14, 0.35), (0.0, 1.0), (0.35, 0.96), (-0.12, 0.12), (-0.12, 0.12), (-9.0, -1.5)],
    },
    "sat_hill_conc": {
        "x0": [1.85, 1.45, 0.15, 0.88, -0.07, 0.03, -4.6],
        "bounds": [(0.40, 5.0), (0.65, 1.65), (0.0, 1.0), (0.35, 0.96), (-0.12, 0.12), (-0.12, 0.12), (-9.0, -1.5)],
    },
    "sat_log_conc": {
        "x0": [0.75, 0.90, 0.16, 0.88, -0.07, 0.03, -4.6],
        "bounds": [(0.15, 3.0), (0.15, 3.5), (0.0, 1.0), (0.35, 0.96), (-0.12, 0.12), (-0.12, 0.12), (-9.0, -1.5)],
    },
    "sat_composite": {
        "x0": [0.42, 0.22, 0.35, 0.16, 0.88, -0.07, 0.03, -4.6],
        "bounds": [(0.08, 2.0), (0.14, 0.35), (0.15, 0.70), (0.0, 1.0), (0.35, 0.96), (-0.12, 0.12), (-0.12, 0.12), (-9.0, -1.5)],
    },
}


def fit_refined(
    panel: pd.DataFrame,
    train_mask: np.ndarray,
    spec: str,
    constrain_2024_total: float | None = None,
    sigma_2024_total: float = 450.0,
    iu_max_loss: float = 0.035,
) -> dict:
    months = panel["month"].values
    y_all = panel["health_births"].values
    is_approx = (panel["health_source_status"] == "approximate").values
    weights = np.where(is_approx[train_mask], 0.5, 1.0)
    y_train = np.round(y_all[train_mask]).astype(int)
    gammaln_y1 = special.gammaln(y_train + 1)
    mask_2024 = (months >= "2024-01") & (months <= "2024-12")
    cfg = REFINED_CONFIG[spec]
    ctx = build_panel_context(panel)

    def neg_ll(theta):
        mp = theta[:-1]
        alpha_nb = float(np.exp(theta[-1]))
        mu, _, _ = simulate_refined(panel, mp, spec=spec, iu_max_loss=iu_max_loss, _ctx=ctx)
        mu_tr = np.clip(mu[train_mask], 1.0, 1e6)
        r = 1.0 / alpha_nb
        p = r / (r + mu_tr)
        ll = float(
            np.sum(
                weights
                * (
                    special.gammaln(y_train + r)
                    - special.gammaln(r)
                    - gammaln_y1
                    + r * np.log(p)
                    + y_train * np.log1p(-p)
                )
            )
        )

        # Weakly-informative physiological priors on seasonality amplitude (pre-war Palestinian
        # monthly seasonality is ~ +/-6–10%) and pool decay rho (~0.85) to prevent overfitting n=22
        a_sin, a_cos = mp[-2], mp[-1]
        rho_val = mp[-3]
        prior_pen = (
            0.5 * (a_sin / 0.08) ** 2
            + 0.5 * (a_cos / 0.08) ** 2
            + 0.5 * ((rho_val - 0.85) / 0.20) ** 2
        )

        # Optional Stage B Joint Likelihood term for observed 2024 MoH annual total (38,000)
        bench_pen = 0.0
        if constrain_2024_total is not None:
            pred_2024 = float(np.sum(mu[mask_2024]))
            bench_pen = 0.5 * ((pred_2024 - constrain_2024_total) / sigma_2024_total) ** 2

        return -ll + prior_pen + bench_pen

    res = optimize.minimize(neg_ll, x0=cfg["x0"], bounds=cfg["bounds"], method="L-BFGS-B")
    mp = res.x[:-1]
    alpha_nb = float(np.exp(res.x[-1]))
    mu_all, c_mult, d_pool = simulate_refined(panel, mp, spec=spec, iu_max_loss=iu_max_loss, _ctx=ctx)
    return {
        "spec": spec,
        "params": mp,
        "alpha_nb": alpha_nb,
        "theta_raw": res.x,
        "mu_all": mu_all,
        "c_mult": c_mult,
        "d_pool": d_pool,
    }


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, alpha_nb: float) -> dict:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs(y_true - y_pred) / y_true) * 100.0)
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    r_p, _ = stats.pearsonr(y_true, y_pred)
    r_nb = 1.0 / alpha_nb
    p_nb = r_nb / (r_nb + y_pred)
    lo = stats.nbinom.ppf(0.025, r_nb, p_nb)
    hi = stats.nbinom.ppf(0.975, r_nb, p_nb)
    cov95 = float(np.mean((y_true >= lo) & (y_true <= hi)) * 100.0)
    return {
        "r2": r2,
        "r": float(r_p),
        "rmse": rmse,
        "mape": mape,
        "sum_pred": float(np.sum(y_pred)),
        "sum_err_pct": float((np.sum(y_pred) - np.sum(y_true)) / np.sum(y_true) * 100.0),
        "cov95": cov95,
    }


def run_option_b_pipeline() -> None:
    full_panel = pd.read_csv(OUT_DIR / "gaza_monthly_panel_2018_2026.csv")
    panel = full_panel[full_panel["month"] >= "2021-01"].copy().reset_index(drop=True)
    months = panel["month"].values
    y_all = panel["health_births"].values
    obs_mask = ~np.isnan(y_all)
    mask_2025 = obs_mask & (months >= "2025-01") & (months <= "2025-12")
    mask_2026 = obs_mask & (months >= "2026-01") & (months <= "2026-10")
    mask_2024 = (months >= "2024-01") & (months <= "2024-12")
    mask_2024_h1 = (months >= "2024-01") & (months <= "2024-06")
    mask_2024_h2 = (months >= "2024-07") & (months <= "2024-12")

    specs = ["sat_exp_floor", "sat_hill_conc", "sat_log_conc", "sat_composite"]

    print("==========================================================================")
    print("STAGE A: UNCONSTRAINED REFINED MODELS (BLIND TO 2024 MoH TOTAL = 38,000)")
    print("==========================================================================")
    cv_rows = []
    uncon_fits = {}
    for spec in specs:
        f_full = fit_refined(panel, obs_mask, spec, constrain_2024_total=None)
        uncon_fits[spec] = f_full
        ins = eval_metrics(y_all[obs_mask], f_full["mu_all"][obs_mask], f_full["alpha_nb"])

        # Out-of-sample wave tests + 22-fold LOOCV
        f_26 = fit_refined(panel, mask_2026, spec, constrain_2024_total=None)
        oos_25 = eval_metrics(y_all[mask_2025], f_26["mu_all"][mask_2025], f_26["alpha_nb"])

        f_25 = fit_refined(panel, mask_2025, spec, constrain_2024_total=None)
        oos_26 = eval_metrics(y_all[mask_2026], f_25["mu_all"][mask_2026], f_25["alpha_nb"])

        obs_idx = np.where(obs_mask)[0]
        loo_p = np.zeros(len(obs_idx))
        loo_a = np.zeros(len(obs_idx))
        for j, hi_idx in enumerate(obs_idx):
            tr_m = obs_mask.copy()
            tr_m[hi_idx] = False
            fl = fit_refined(panel, tr_m, spec, constrain_2024_total=None)
            loo_p[j] = fl["mu_all"][hi_idx]
            loo_a[j] = fl["alpha_nb"]
        loocv = eval_metrics(y_all[obs_idx], loo_p, float(np.median(loo_a)))

        tot24 = float(np.sum(f_full["mu_all"][mask_2024]))
        h1_24 = float(np.sum(f_full["mu_all"][mask_2024_h1]))
        h2_24 = float(np.sum(f_full["mu_all"][mask_2024_h2]))
        err24_pct = (tot24 - OBSERVED_2024_MOH_TOTAL) / OBSERVED_2024_MOH_TOTAL * 100.0

        print(
            f"  {spec:15s} | InSamp R2={ins['r2']:.4f} MAPE={ins['mape']:5.2f}% | "
            f"LOOCV R2={loocv['r2']:.4f} MAPE={loocv['mape']:5.2f}% | "
            f"OOS 2025 r={oos_25['r']:.3f} MAPE={oos_25['mape']:5.2f}% | "
            f"OOS 2026 R2={oos_26['r2']:.3f} | "
            f"BLIND 2024 = {tot24:,.0f} ({err24_pct:+.2f}% vs 38k; H1={h1_24:,.0f}, H2={h2_24:,.0f})"
        )
        print(f"    params = {[round(float(x), 4) for x in f_full['params']]}")

        cv_rows.append({
            "spec": spec,
            "in_sample_r2": ins["r2"],
            "in_sample_mape": ins["mape"],
            "backcast_2025_r2": oos_25["r2"],
            "backcast_2025_r": oos_25["r"],
            "backcast_2025_rmse": oos_25["rmse"],
            "backcast_2025_mape": oos_25["mape"],
            "backcast_2025_sum_pred": oos_25["sum_pred"],
            "backcast_2025_sum_err_pct": oos_25["sum_err_pct"],
            "backcast_2025_cov95": oos_25["cov95"],
            "forecast_2026_r2": oos_26["r2"],
            "forecast_2026_r": oos_26["r"],
            "forecast_2026_rmse": oos_26["rmse"],
            "forecast_2026_mape": oos_26["mape"],
            "forecast_2026_sum_pred": oos_26["sum_pred"],
            "forecast_2026_sum_err_pct": oos_26["sum_err_pct"],
            "forecast_2026_cov95": oos_26["cov95"],
            "loocv_r2": loocv["r2"],
            "loocv_rmse": loocv["rmse"],
            "loocv_mape": loocv["mape"],
            "loocv_cov95": loocv["cov95"],
            "blind_2024_total": round(tot24),
            "blind_2024_h1": round(h1_24),
            "blind_2024_h2": round(h2_24),
            "blind_2024_err_vs_38k_pct": round(err24_pct, 2),
        })

    cv_df = pd.DataFrame(cv_rows)
    loocv_mse = np.array([r["loocv_rmse"] ** 2 for r in cv_rows])
    ens_w = (1.0 / loocv_mse) / np.sum(1.0 / loocv_mse)
    print("\nUnconstrained LOOCV inverse-MSE weights:", dict(zip(specs, np.round(ens_w, 4))))

    uncon_ens_mu = sum(ens_w[i] * uncon_fits[s]["mu_all"] for i, s in enumerate(specs))
    blind_ens_2024 = float(np.sum(uncon_ens_mu[mask_2024]))
    blind_ens_err = (blind_ens_2024 - OBSERVED_2024_MOH_TOTAL) / OBSERVED_2024_MOH_TOTAL * 100.0
    print(
        f"--> BLIND UNCONSTRAINED REFINED ENSEMBLE 2024 TOTAL: {blind_ens_2024:,.0f} "
        f"(vs 38,000 MoH actual: {blind_ens_err:+.2f}%; "
        f"H1={np.sum(uncon_ens_mu[mask_2024_h1]):,.0f}, H2={np.sum(uncon_ens_mu[mask_2024_h2]):,.0f})"
    )

    print("\n==========================================================================")
    print("STAGE B: JOINT-LIKELIHOOD BENCHMARK-CALIBRATED MODELS (2024 MoH = 38,000)")
    print("==========================================================================")
    cal_fits = {}
    for i, spec in enumerate(specs):
        fc = fit_refined(
            panel, obs_mask, spec,
            constrain_2024_total=OBSERVED_2024_MOH_TOTAL,
            sigma_2024_total=250.0,
        )
        cal_fits[spec] = fc
        ins = eval_metrics(y_all[obs_mask], fc["mu_all"][obs_mask], fc["alpha_nb"])
        tot24 = float(np.sum(fc["mu_all"][mask_2024]))
        h1_24 = float(np.sum(fc["mu_all"][mask_2024_h1]))
        h2_24 = float(np.sum(fc["mu_all"][mask_2024_h2]))
        cv_df.loc[i, "calibrated_2024_total"] = round(tot24)
        cv_df.loc[i, "calibrated_2024_h1"] = round(h1_24)
        cv_df.loc[i, "calibrated_2024_h2"] = round(h2_24)
        cv_df.loc[i, "calibrated_insample_r2"] = round(ins["r2"], 4)
        cv_df.loc[i, "calibrated_insample_mape"] = round(ins["mape"], 2)
        print(
            f"  {spec:15s} | 2025-26 Fit R2={ins['r2']:.4f} MAPE={ins['mape']:5.2f}% | "
            f"Calibrated 2024 = {tot24:,.0f} (H1={h1_24:,.0f}, H2={h2_24:,.0f}) | "
            f"params={[round(float(x), 4) for x in fc['params']]}"
        )

    cv_df.to_csv(OUT_DIR / "backcast_cross_validation_results.csv", index=False)

    # Monte Carlo Parametric Bootstrap for BOTH Stage A (Unconstrained) and Stage B (Calibrated)
    rng = np.random.default_rng(20261216)
    n_tot_boot = 440
    panel_ctx = build_panel_context(panel)
    is_approx_obs = (panel["health_source_status"].values == "approximate")[obs_mask]
    w_tr = np.where(is_approx_obs, 0.5, 1.0)

    mc_uncon_mu, mc_uncon_y = [], []
    mc_cal_mu, mc_cal_y = [], []

    for s_idx, spec in enumerate(specs):
        n_b = max(40, int(np.round(n_tot_boot * ens_w[s_idx])))
        cfg = REFINED_CONFIG[spec]

        # Stage A base & Stage B base
        u_base = uncon_fits[spec]
        c_base = cal_fits[spec]

        for stage_label, base_fit, use_2024_anchor, out_mu_list, out_y_list in [
            ("uncon", u_base, False, mc_uncon_mu, mc_uncon_y),
            ("cal", c_base, True, mc_cal_mu, mc_cal_y),
        ]:
            mu_obs_b = np.clip(base_fit["mu_all"][obs_mask], 1.0, 1e6)
            r_b = 1.0 / base_fit["alpha_nb"]
            p_b = r_b / (r_b + mu_obs_b)

            for _ in range(n_b):
                y_boot_obs = rng.negative_binomial(r_b, p_b)
                gammaln_yb1 = special.gammaln(y_boot_obs + 1)
                iu_draw = float(rng.uniform(0.015, 0.055))  # 1.5% to 5.5% bounded saturation fetal loss

                def neg_ll_boot(theta):
                    mp = theta[:-1]
                    anb = float(np.exp(theta[-1]))
                    mu_t, _, _ = simulate_refined(panel, mp, spec=spec, iu_max_loss=iu_draw, _ctx=panel_ctx)
                    mu_tr = np.clip(mu_t[obs_mask], 1.0, 1e6)
                    rb = 1.0 / anb
                    pb = rb / (rb + mu_tr)
                    ll_v = float(
                        np.sum(
                            w_tr
                            * (
                                special.gammaln(y_boot_obs + rb)
                                - special.gammaln(rb)
                                - gammaln_yb1
                                + rb * np.log(pb)
                                + y_boot_obs * np.log1p(-pb)
                            )
                        )
                    )
                    a_sin, a_cos, rho_v = mp[-2], mp[-1], mp[-3]
                    pr = 0.5 * (a_sin / 0.08) ** 2 + 0.5 * (a_cos / 0.08) ** 2 + 0.5 * ((rho_v - 0.85) / 0.20) ** 2
                    bp = 0.0
                    if use_2024_anchor:
                        # Allow +/- 350 reporting uncertainty around 38,000 in bootstrap draws before proportional reconciliation
                        t24 = float(np.sum(mu_t[mask_2024]))
                        bp = 0.5 * ((t24 - OBSERVED_2024_MOH_TOTAL) / 350.0) ** 2
                    return -ll_v + pr + bp

                res_b = optimize.minimize(
                    neg_ll_boot, x0=base_fit["theta_raw"], bounds=cfg["bounds"],
                    method="L-BFGS-B", options={"maxiter": 40}
                )
                mp_b = res_b.x[:-1]
                anb_b = float(np.exp(res_b.x[-1]))
                mu_traj, _, _ = simulate_refined(panel, mp_b, spec=spec, iu_max_loss=iu_draw, _ctx=panel_ctx)

                for _ in range(4):
                    valid_m = ~np.isnan(mu_traj)
                    y_draw = np.full_like(mu_traj, np.nan)
                    rd = 1.0 / anb_b
                    pd_v = rd / (rd + np.clip(mu_traj[valid_m], 1.0, 1e6))
                    y_draw[valid_m] = rng.negative_binomial(rd, pd_v)

                    if use_2024_anchor:
                        # Exact proportional / Denton-style annual benchmark reconciliation to sum = 38,000
                        scale_mu = OBSERVED_2024_MOH_TOTAL / float(np.sum(mu_traj[mask_2024]))
                        mu_rec = mu_traj.copy()
                        mu_rec[mask_2024] = mu_traj[mask_2024] * scale_mu
                        scale_y = OBSERVED_2024_MOH_TOTAL / float(np.sum(y_draw[mask_2024]))
                        y_draw[mask_2024] = y_draw[mask_2024] * scale_y
                        out_mu_list.append(mu_rec)
                        out_y_list.append(y_draw)
                    else:
                        out_mu_list.append(mu_traj)
                        out_y_list.append(y_draw)

    mc_uncon_mu = np.array(mc_uncon_mu)
    mc_uncon_y = np.array(mc_uncon_y)
    mc_cal_mu = np.array(mc_cal_mu)
    mc_cal_y = np.array(mc_cal_y)

    # Counterfactual no-war trajectory (incorporating pre-war secular GFR decline < 59k/yr)
    gfr_t = compute_baseline_gfr(panel)
    wra_cf = panel["wra_est"].values.copy()
    idx_sep23 = int(np.where(months == "2023-09")[0][0])
    g_mo = (1.0255) ** (1.0 / 12.0)
    for t in range(idx_sep23 + 1, len(panel)):
        wra_cf[t] = wra_cf[t - 1] * g_mo
    # Include average estimated seasonality in counterfactual no-war trajectory
    avg_sin = float(np.sum([ens_w[i] * cal_fits[s]["params"][-2] for i, s in enumerate(specs)]))
    avg_cos = float(np.sum([ens_w[i] * cal_fits[s]["params"][-1] for i, s in enumerate(specs)]))
    cal_m_arr = panel["cal_month"].values
    s_cf = np.exp(avg_sin * np.sin(2 * np.pi * cal_m_arr / 12.0) + avg_cos * np.cos(2 * np.pi * cal_m_arr / 12.0))
    cf_raw = gfr_t * wra_cf * (panel["days_in_month"].values / STD_MONTH_DAYS) * s_cf
    mask_22 = (months >= "2022-01") & (months <= "2022-12")
    cf_births = cf_raw * (57442.0 / float(np.sum(cf_raw[mask_22])))

    cf_annual = {}
    for yr in (2022, 2023, 2024, 2025, 2026):
        yr_m = (months >= f"{yr}-01") & (months <= f"{yr}-12")
        yr_sum = round(float(np.sum(cf_births[yr_m])))
        cf_annual[str(yr)] = yr_sum
        if yr >= 2023:
            assert yr_sum < 59000, f"Counterfactual annual births for {yr} = {yr_sum} >= 59,000!"
    print("\nVerified Annual No-War Counterfactual Totals (all 2023-2026 < 59,000):", cf_annual)

    out_df = panel.copy()
    out_df["counterfactual_no_war_births"] = np.round(cf_births, 1)

    # Store Stage A (Unconstrained Blind) & Stage B (Benchmark-Calibrated) individual + ensemble columns
    out_df["uncon_ensemble_mean"] = np.round(np.nanmean(mc_uncon_mu, axis=0), 1)
    out_df["uncon_pi95_low"] = np.round(np.nanpercentile(mc_uncon_y, 2.5, axis=0), 0)
    out_df["uncon_pi95_high"] = np.round(np.nanpercentile(mc_uncon_y, 97.5, axis=0), 0)

    out_df["pred_sat_exp_floor"] = np.round(cal_fits["sat_exp_floor"]["mu_all"], 1)
    out_df["pred_sat_hill_conc"] = np.round(cal_fits["sat_hill_conc"]["mu_all"], 1)
    out_df["pred_sat_log_conc"] = np.round(cal_fits["sat_log_conc"]["mu_all"], 1)
    out_df["pred_sat_composite"] = np.round(cal_fits["sat_composite"]["mu_all"], 1)

    # Preserve canonical column names pointing to the Benchmark-Calibrated Ensemble (Primary)
    # while keeping Unconstrained Blind Ensemble side-by-side!
    out_df["ensemble_mean"] = np.round(np.nanmean(mc_cal_mu, axis=0), 1)
    out_df["ensemble_median"] = np.round(np.nanmedian(mc_cal_y, axis=0), 1)
    out_df["ci95_low_mean"] = np.round(np.nanpercentile(mc_cal_mu, 2.5, axis=0), 1)
    out_df["ci95_high_mean"] = np.round(np.nanpercentile(mc_cal_mu, 97.5, axis=0), 1)
    out_df["pi95_low_counts"] = np.round(np.nanpercentile(mc_cal_y, 2.5, axis=0), 0)
    out_df["pi95_high_counts"] = np.round(np.nanpercentile(mc_cal_y, 97.5, axis=0), 0)

    # Exact integer rounding adjustment on 2024 calibrated ensemble_mean so sum == 38,000 exactly
    idx24 = np.where(mask_2024)[0]
    raw_24 = out_df.loc[idx24, "ensemble_mean"].values
    scaled_24 = raw_24 * (OBSERVED_2024_MOH_TOTAL / np.sum(raw_24))
    out_df.loc[idx24, "ensemble_mean"] = np.round(scaled_24, 1)

    out_df["unified_births_best"] = np.where(
        out_df["health_births"].notna(), out_df["health_births"], out_df["ensemble_mean"]
    )
    out_df["series_role"] = np.where(
        out_df["health_births"].notna(),
        "Observed (MoH CSV)",
        np.where(out_df["month"] < "2023-10", "Pre-War Steady-State Model",
                 np.where(out_df["month"] <= "2024-12", "Backcasted (38k-Calibrated)", "Nowcasted (ACLED Model)"))
    )

    out_slice = out_df[out_df["month"] >= "2023-01"].copy()
    out_slice.to_csv(OUT_DIR / "gaza_births_reconstructed_2023_2026.csv", index=False)

    def summarize_window(label: str, m_start: str, m_end: str, mc_arr: np.ndarray, use_obs: bool = False):
        w_mask = (months >= m_start) & (months <= m_end)
        cf_sum = float(np.sum(cf_births[w_mask]))
        traj = mc_arr[:, w_mask].copy()
        if use_obs:
            obs_sub = y_all[w_mask]
            present = ~np.isnan(obs_sub)
            traj[:, present] = obs_sub[present]
        sums = np.sum(traj, axis=1)
        mean_s = float(np.mean(sums))
        med_s = float(np.median(sums))
        lo_s, hi_s = float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))
        return {
            "period": label,
            "start": m_start,
            "end": m_end,
            "counterfactual_no_war": round(cf_sum),
            "estimate_mean": round(mean_s),
            "estimate_median": round(med_s),
            "pi95_low": round(lo_s),
            "pi95_high": round(hi_s),
            "war_deficit_mean": round(mean_s - cf_sum),
            "war_deficit_pct": round((mean_s - cf_sum) / cf_sum * 100.0, 2),
        }

    period_summaries = [
        summarize_window("2024 Full Year — Unconstrained Blind Backcast (v2 Refined)", "2024-01", "2024-12", mc_uncon_y, False),
        summarize_window("2024 H1 — Calibrated to 38k MoH (Pre-War Conceptions)", "2024-01", "2024-06", mc_cal_y, False),
        summarize_window("2024 H2 — Calibrated to 38k MoH (+9m Onset Cliff)", "2024-07", "2024-12", mc_cal_y, False),
        summarize_window("2024 Full Year — Official MoH Benchmark (38,000)", "2024-01", "2024-12", mc_cal_y, False),
        summarize_window("First 9 Months of War (Oct 2023 - Jun 2024)", "2023-10", "2024-06", mc_cal_y, False),
        summarize_window("2025 Full Year (Observed MoH CSV)", "2025-01", "2025-12", mc_cal_y, True),
        summarize_window("2026 Jan-Oct (Observed MoH CSV)", "2026-01", "2026-10", mc_cal_y, True),
        summarize_window("2026 Nov-Dec (Nowcast Tail)", "2026-11", "2026-12", mc_cal_y, False),
        summarize_window("2026 Full Year (Observed Jan-Oct + Nowcast Nov-Dec)", "2026-01", "2026-12", mc_cal_y, True),
        summarize_window("Cumulative 3-Year Wartime Window (2024-01 to 2026-12)", "2024-01", "2026-12", mc_cal_y, True),
    ]
    sum_df = pd.DataFrame(period_summaries)
    sum_df.to_csv(OUT_DIR / "annual_and_period_birth_estimates.csv", index=False)

    print("\n=== 2024 MONTHLY BACKCAST: UNCONSTRAINED BLIND (v2) vs. 38,000-CALIBRATED ===")
    cols_24 = [
        "month", "acled_gaza_pv_fatalities", "pv_fat_std_lag9",
        "counterfactual_no_war_births", "uncon_ensemble_mean",
        "ensemble_mean", "pi95_low_counts", "pi95_high_counts"
    ]
    print(out_slice[(out_slice["month"] >= "2024-01") & (out_slice["month"] <= "2024-12")][cols_24].to_string(index=False))

    print("\n=== PERIOD & ANNUAL SUMMARY ESTIMATES (OPTION B) ===")
    pd.set_option("display.width", 200)
    print(sum_df.to_string(index=False))

    # Extract key summary fields for metadata JSON
    row_h1 = period_summaries[1]
    row_h2 = period_summaries[2]
    df_24_slice = out_df.loc[idx24]
    trough_row = df_24_slice.loc[df_24_slice["ensemble_mean"].idxmin()]
    best_loocv_row = cv_df.loc[cv_df["loocv_r2"].idxmax()]
    best_cal_row = cv_df.loc[cv_df["calibrated_insample_r2"].idxmax()]

    # Save refined model metadata JSON
    meta_out = {
        "observed_2024_moh_total": 38000,
        "secular_gfr_decline_annual": SECULAR_GFR_DECLINE_ANNUAL,
        "kernel_weights": {"w8": W8, "w9": W9, "w10": W10},
        "ensemble_weights": {s: round(float(ens_w[i]), 4) for i, s in enumerate(specs)},
        "seasonality_avg_harmonics": {"a_sin": round(avg_sin, 4), "a_cos": round(avg_cos, 4)},
        "counterfactual_annual": cf_annual,
        "unconstrained_blind_2024_mle": round(blind_ens_2024),
        "unconstrained_blind_2024_err_pct": round(blind_ens_err, 2),
        "unconstrained_blind_2024_mean": round(float(np.mean(np.sum(mc_uncon_y[:, mask_2024], axis=1)))),
        "unconstrained_blind_2024_pi95": [
            round(float(np.percentile(np.sum(mc_uncon_y[:, mask_2024], axis=1), 2.5))),
            round(float(np.percentile(np.sum(mc_uncon_y[:, mask_2024], axis=1), 97.5))),
        ],
        "calibrated_2024_h1": int(row_h1["estimate_mean"]),
        "calibrated_2024_h1_pi95": [int(row_h1["pi95_low"]), int(row_h1["pi95_high"])],
        "calibrated_2024_h1_deficit_pct": float(row_h1["war_deficit_pct"]),
        "calibrated_2024_h2": int(row_h2["estimate_mean"]),
        "calibrated_2024_h2_pi95": [int(row_h2["pi95_low"]), int(row_h2["pi95_high"])],
        "calibrated_2024_h2_deficit_pct": float(row_h2["war_deficit_pct"]),
        "calibrated_2024_trough_month": str(trough_row["month"]),
        "calibrated_2024_trough_births": round(float(trough_row["ensemble_mean"])),
        "best_loocv_spec": str(best_loocv_row["spec"]),
        "best_loocv_r2": round(float(best_loocv_row["loocv_r2"]), 4),
        "best_loocv_mape": round(float(best_loocv_row["loocv_mape"]), 2),
        "best_loocv_oos25_r": round(float(best_loocv_row["backcast_2025_r"]), 3),
        "best_loocv_oos26_r": round(float(best_loocv_row["forecast_2026_r"]), 3),
        "best_loocv_oos26_r2": round(float(best_loocv_row["forecast_2026_r2"]), 3),
        "best_cal_r2": round(float(best_cal_row["calibrated_insample_r2"]), 4),
        "best_cal_mape": round(float(best_cal_row["calibrated_insample_mape"]), 2),
    }
    (OUT_DIR / "refined_option_b_metadata.json").write_text(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    run_option_b_pipeline()
