#!/usr/bin/env python3
"""
Generate publication-grade diagnostic, lag-correlation, and 2024 backcasting figures,
saving to /home/antigravity/gaza_birth_study/figures/ and copying into the
conversation Artifact Directory for markdown embedding.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE_DIR = Path("/home/antigravity/gaza_birth_study")
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/79a3e456-7181-4b5f-8743-8dd00185c1bb"
)

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.55,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_and_stage(fig: plt.Figure, filename: str) -> None:
    out_path = FIG_DIR / filename
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copy2(out_path, ARTIFACT_DIR / filename)
    print(f"Saved {out_path} (and copied to artifact dir)")


def make_figures() -> None:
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

    # -------------------------------------------------------------------------
    # FIGURE 1: ACLED Monthly Fatalities & +9-Month Mirror Tracking of Births
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 8.5), gridspec_kw={"height_ratios": [1, 1.18]})

    sub_acled = rec[rec["month"] <= "2026-11"].copy()
    ax1.bar(
        sub_acled["dt"], sub_acled["acled_gaza_pv_fatalities"],
        width=22, color="#b93829", alpha=0.82, label="ACLED Political Violence Fatalities (Gaza Strip)"
    )
    ax1.plot(
        sub_acled["dt"], sub_acled["acled_gaza_ct_fatalities"],
        color="#6b1a12", lw=1.8, marker="o", ms=3.5, label="ACLED Civilian-Targeting Fatalities Subset"
    )
    ax1.axvspan(pd.Timestamp("2025-01-19"), pd.Timestamp("2025-03-17"), color="#15803d", alpha=0.14, label="Ceasefire Windows")
    ax1.axvspan(pd.Timestamp("2025-10-10"), pd.Timestamp("2026-11-30"), color="#15803d", alpha=0.10)
    ax1.set_title("A. Gaza Strip Monthly Conflict Fatalities (ACLED, Jan 2023 – Nov 2026)", fontsize=12, fontweight="bold", loc="left")
    ax1.set_ylabel("Reported Monthly Fatalities", fontsize=10.5)
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=4))

    obs_25_26 = rec[(rec["month"] >= "2025-01") & (rec["month"] <= "2026-12")].copy()
    ax2.plot(
        obs_25_26["dt"], obs_25_26["health_births_std"],
        color="#1d4e89", lw=2.6, marker="o", ms=5.5, label="MoH Live Births (Standardized to 30.44d Month)"
    )
    moi_sub = obs_25_26.dropna(subset=["interior_births_std"])
    ax2.plot(
        moi_sub["dt"], moi_sub["interior_births_std"],
        color="#0e7490", lw=1.8, ls="--", marker="s", ms=4.5, label="MoI Civil Birth Registrations (Std.)"
    )
    ax2.set_ylabel("Standardized Monthly Live Births", fontsize=10.5, color="#1d4e89")
    ax2.set_ylim(1500, 7500)
    ax2.tick_params(axis="y", labelcolor="#1d4e89")
    ax2.grid(True)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        obs_25_26["dt"], obs_25_26["gest_kernel_fat"],
        color="#b93829", lw=2.2, ls="-.", marker="^", ms=4.5,
        label="Fitted 9–10m ACLED Fatality Kernel (Inverted Axis)"
    )
    ax2_r.set_ylim(-150, 3050)
    ax2_r.invert_yaxis()
    ax2_r.set_ylabel("Lagged ACLED Fatalities 9–10 Mo. Earlier (Inverted)", fontsize=10.5, color="#b93829")
    ax2_r.tick_params(axis="y", labelcolor="#b93829")

    _kr, _kp = stats.pearsonr(obs_25_26["gest_kernel_fat"], obs_25_26["health_births_std"])
    ax2.set_title(
        f"B. 2025–2026 Monthly Birth Counts Mirror ACLED Fatalities 9–10 Months Earlier (Fitted 9–10m Kernel r = {_kr:.2f}, p = {_kp:.1e})",
        fontsize=11.4, fontweight="bold", loc="left"
    )
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    fig.tight_layout()
    save_and_stage(fig, "fig1_aligned_mortality_and_births.png")

    # -------------------------------------------------------------------------
    # FIGURE 2: Cross-Correlation Lag Profile & Dose-Response Curve
    # -------------------------------------------------------------------------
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

    ax2.scatter(
        obs_25_26["gest_kernel_fat"], obs_25_26["health_births_std"],
        c=np.arange(len(obs_25_26)), cmap="YlGnBu", s=65, edgecolor="#16191d", linewidth=0.7, zorder=4
    )
    offsets = {
        "2025-04": (7, -11),
        "2025-11": (7, 4),
        "2026-04": (7, 5),
        "2026-05": (-46, -12),
        "2026-07": (7, 5),
        "2026-10": (9, 3),
        "2026-11": (9, 2),
        "2026-12": (-16, -26),
    }
    for _, r_row in obs_25_26.iterrows():
        m_lbl = r_row["month"]
        if m_lbl in offsets:
            ax2.annotate(
                m_lbl, (r_row["gest_kernel_fat"], r_row["health_births_std"]),
                textcoords="offset points", xytext=offsets[m_lbl], fontsize=8.2, fontweight="bold"
            )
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
    save_and_stage(fig, "fig2_ccf_and_dose_response.png")

    # -------------------------------------------------------------------------
    # FIGURE 3: Option B Reconstructed 2023-2026 Trajectory & Annual Totals
    # -------------------------------------------------------------------------
    blind_mle = int(opt_meta["unconstrained_blind_2024_mle"])
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.9), gridspec_kw={"width_ratios": [2.25, 1]}
    )

    ax1.plot(
        rec["dt"], rec["counterfactual_no_war_births"],
        color="#64748b", ls=":", lw=1.9, label="Seasonal No-War Counterfactual (<59k/yr)"
    )
    ax1.fill_between(
        rec["dt"], rec["pi95_low_counts"], rec["pi95_high_counts"],
        color="#b86b14", alpha=0.20, label="95% Monte Carlo PI (38k-Calibrated)"
    )
    ax1.plot(
        rec["dt"], rec["uncon_ensemble_mean"],
        color="#7c3aed", lw=1.7, ls="--", label=f"Stage A: Unconstrained Blind v2 (2024 = {blind_mle:,} MLE)"
    )
    ax1.plot(
        rec["dt"], rec["ensemble_mean"],
        color="#b86b14", lw=2.2, ls="-", label="Stage B: 38,000 MoH-Calibrated Ensemble"
    )

    b24 = rec[(rec["month"] >= "2024-01") & (rec["month"] <= "2024-12")]
    ax1.plot(
        b24["dt"], b24["ensemble_mean"],
        color="#92400e", lw=2.6, marker="D", ms=5.0, label="2024 Calibrated Monthly Backcast (Sum = 38,000)"
    )

    obs_p = rec[rec["health_births"].notna()]
    ax1.plot(
        obs_p["dt"], obs_p["health_births"],
        color="#1d4e89", lw=2.5, marker="o", ms=5.4, zorder=5, label="Observed 2025–2026 Births (MoH CSV)"
    )

    now_p = rec[(rec["month"] >= "2025-01") & rec["health_births"].isna()]
    if len(now_p):
        ax1.plot(
            now_p["dt"], now_p["ensemble_mean"],
            color="#15803d", lw=2.3, marker="s", ms=5.4, zorder=5, label="2026 Nowcast"
        )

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

    # Panel B: Annual Totals Comparison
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
    save_and_stage(fig, "fig3_reconstructed_2023_2026_backcast.png")


if __name__ == "__main__":
    make_figures()
