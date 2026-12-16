#!/usr/bin/env python3
"""
Phase 1 & 2: Harmonize ACLED Gaza Strip monthly conflict fatalities, baseline
population denominators, and user-supplied 2025-2026 Gaza monthly birth counts.
Note: Uses exclusively ACLED for conflict fatalities, PCBS/UNFPA/HDX-HAPI for
demographic baselines, and the user-provided CSV for 2025-2026 birth counts.
"""
import calendar
from pathlib import Path
import numpy as np
import pandas as pd

from project_paths import ROOT as BASE_DIR, DATA_DIR, OUT_DIR, FIG_DIR, BUILD_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

STD_MONTH_DAYS = 365.25 / 12.0  # 30.4375 days


def load_acled_hapi() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "hdx_hapi_conflict_event_pse.csv", comment="#")
    df["events"] = pd.to_numeric(df["events"], errors="coerce").fillna(0).astype(int)
    df["fatalities"] = pd.to_numeric(df["fatalities"], errors="coerce").fillna(0).astype(int)
    df["month"] = df["reference_period_start"].str.slice(0, 7)
    return df


def cross_check_acled_xlsx(df_hapi: pd.DataFrame) -> None:
    xl = pd.ExcelFile(DATA_DIR / "acled_palestine_political_violence_monthly.xlsx")
    print("ACLED XLSX sheet names:", xl.sheet_names)
    data_sheet = xl.sheet_names[1] if len(xl.sheet_names) > 1 else xl.sheet_names[0]
    xlsx_pv = pd.read_excel(xl, sheet_name=data_sheet)
    print("ACLED XLSX data columns:", list(xlsx_pv.columns))
    print(xlsx_pv.tail(8))

    hapi_pse_pv = (
        df_hapi[df_hapi["event_type"] == "political_violence"]
        .groupby("month")[["events", "fatalities"]]
        .sum()
        .tail(8)
    )
    print("\nHDX HAPI (Gaza + West Bank) Political Violence sum tail:")
    print(hapi_pse_pv)


def build_monthly_panel() -> pd.DataFrame:
    df_hapi = load_acled_hapi()
    print(
        f"HDX HAPI ACLED coverage: {df_hapi['month'].min()} to {df_hapi['month'].max()}, "
        f"rows={len(df_hapi)}"
    )
    cross_check_acled_xlsx(df_hapi)

    # Create full monthly index from 2018-01 to 2026-12
    months = pd.period_range("2018-01", "2026-12", freq="M").astype(str)
    panel = pd.DataFrame({"month": months})
    panel["year"] = panel["month"].str.slice(0, 4).astype(int)
    panel["cal_month"] = panel["month"].str.slice(5, 7).astype(int)
    panel["days_in_month"] = [
        calendar.monthrange(y, m)[1] for y, m in zip(panel["year"], panel["cal_month"])
    ]
    panel["std_factor"] = STD_MONTH_DAYS / panel["days_in_month"]

    # Gaza Strip aggregated monthly ACLED series
    et_map = {"political_violence": "pv", "civilian_targeting": "ct", "demonstration": "demo"}
    gaza = df_hapi[df_hapi["admin1_name"] == "Gaza Strip"]
    gaza_agg = (
        gaza.groupby(["month", "event_type"])[["events", "fatalities"]]
        .sum()
        .unstack(fill_value=0)
    )
    gaza_agg.columns = [f"acled_gaza_{et_map.get(et, et)}_{metric}" for metric, et in gaza_agg.columns]
    gaza_agg = gaza_agg.reset_index()

    # Governorate breakdown for Political Violence fatalities in Gaza
    gaza_gov = (
        gaza[gaza["event_type"] == "political_violence"]
        .groupby(["month", "admin2_name"])["fatalities"]
        .sum()
        .unstack(fill_value=0)
    )
    gov_rename = {
        "North Gaza": "acled_fat_north_gaza",
        "Gaza": "acled_fat_gaza_city",
        "Deir Al-Balah": "acled_fat_deir_al_balah",
        "Khan Younis": "acled_fat_khan_younis",
        "Rafah": "acled_fat_rafah",
    }
    gaza_gov = gaza_gov.rename(columns=gov_rename).reset_index()

    # West Bank monthly ACLED political violence fatalities (control region)
    wb = (
        df_hapi[(df_hapi["admin1_name"] == "West Bank") & (df_hapi["event_type"] == "political_violence")]
        .groupby("month")[["events", "fatalities"]]
        .sum()
        .rename(columns={"events": "acled_wb_pv_events", "fatalities": "acled_wb_pv_fatalities"})
        .reset_index()
    )

    panel = panel.merge(gaza_agg, on="month", how="left")
    panel = panel.merge(gaza_gov, on="month", how="left")
    panel = panel.merge(wb, on="month", how="left")

    acled_cols = [c for c in panel.columns if c.startswith("acled_")]
    panel[acled_cols] = panel[acled_cols].fillna(0).astype(int)

    # Standardized monthly fatality & event rates (per 30.4375-day standard month)
    panel["acled_gaza_pv_fat_std"] = panel["acled_gaza_pv_fatalities"] * panel["std_factor"]
    panel["acled_gaza_ct_fat_std"] = panel["acled_gaza_ct_fatalities"] * panel["std_factor"]
    panel["acled_gaza_pv_ev_std"] = panel["acled_gaza_pv_events"] * panel["std_factor"]

    # Merge user-provided 2025-2026 monthly birth counts CSV
    births = pd.read_csv(DATA_DIR / "gaza-monthly-birth-counts-2025-2026-assumed.csv")
    births["health_births"] = pd.to_numeric(births["health_births"], errors="coerce")
    births["interior_birth_registrations"] = pd.to_numeric(
        births["interior_birth_registrations"], errors="coerce"
    )
    panel = panel.merge(
        births[
            [
                "month",
                "health_births",
                "health_source_status",
                "interior_birth_registrations",
                "assumption",
            ]
        ],
        on="month",
        how="left",
    )
    panel["health_births_std"] = panel["health_births"] * panel["std_factor"]
    panel["interior_births_std"] = panel["interior_birth_registrations"] * panel["std_factor"]

    # Dynamic Women of Reproductive Age (WRA, 15-49) population denominator reconstruction
    # Anchored on HDX HAPI / PCBS 2023 Gaza Strip WRA = 545,428 (out of 2,226,544 total pop = 24.4966%)
    # Pre-war cohort growth ~ +2.6%/yr; wartime adjustments incorporate:
    #   (1) Pre-May 2024 cross-border evacuations/emigration (~100,000 total residents Nov 2023 - Apr 2024,
    #       consistent with PCBS mid-2024 Gaza population revision to 2,129,724 and mid-2025 to 2,114,301)
    #   (2) Direct WRA share (~21%) of monthly ACLED fatalities
    #   (3) Continuing natural cohort aging into/out of 15-49 bracket (+74,216/5 = 14,843 turning 15/yr
    #       minus 41,214/5 = 8,243 turning 50/yr => +550 net WRA cohort aging/month)
    pop_df = pd.read_csv(DATA_DIR / "hdx_hapi_population_pse.csv", comment="#")
    wra_2023 = pop_df[
        (pop_df["admin1_name"] == "Gaza Strip")
        & (pop_df["gender"] == "f")
        & (pop_df["age_range"].isin(["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49"]))
    ]["population"].astype(int).sum()
    print(f"\nVerified 2023 Gaza Strip WRA (15-49) from HDX HAPI / PCBS: {wra_2023:,}")

    # Build monthly WRA series anchored at 2023-07 = 545,428
    idx_2023_07 = panel.index[panel["month"] == "2023-07"][0]
    wra = np.zeros(len(panel), dtype=float)
    wra[idx_2023_07] = float(wra_2023)

    # Backward from 2023-07 using pre-war WRA growth (~2.55%/yr = 0.210%/mo)
    monthly_pre_growth = (1.0255) ** (1 / 12.0)
    for i in range(idx_2023_07 - 1, -1, -1):
        wra[i] = wra[i + 1] / monthly_pre_growth

    # Forward from 2023-07
    # Estimated total Gaza emigration via Rafah prior to May 2024 closure (~100,000 total => ~24,500 WRA)
    rafah_wra_outflow = {
        "2023-11": 2500.0,
        "2023-12": 3500.0,
        "2024-01": 4500.0,
        "2024-02": 5000.0,
        "2024-03": 5000.0,
        "2024-04": 4000.0,
        "2024-05": 500.0,  # Rafah crossing closed May 7, 2024; medical evacuations only thereafter
    }
    for i in range(idx_2023_07 + 1, len(panel)):
        m_str = panel.loc[i, "month"]
        if m_str <= "2023-09":
            wra[i] = wra[i - 1] * monthly_pre_growth
        else:
            cohort_net = 550.0  # Girls turning 15 (~1,130/mo) minus women turning 50 (~580/mo)
            wra_deaths = 0.21 * panel.loc[i, "acled_gaza_pv_fatalities"]
            outflow = rafah_wra_outflow.get(m_str, 60.0)
            wra[i] = wra[i - 1] + cohort_net - wra_deaths - outflow

    panel["wra_est"] = np.round(wra, 1)
    panel["gfr_annualized_per_1000"] = (panel["health_births_std"] * 12.0 / panel["wra_est"]) * 1000.0

    # Add lagged ACLED fatality columns (k = 0..12) for rapid inspection and modeling
    for k in range(0, 13):
        panel[f"pv_fat_std_lag{k}"] = panel["acled_gaza_pv_fat_std"].shift(k)
        panel[f"ct_fat_std_lag{k}"] = panel["acled_gaza_ct_fat_std"].shift(k)
        panel[f"pv_ev_std_lag{k}"] = panel["acled_gaza_pv_ev_std"].shift(k)

    out_path = OUT_DIR / "gaza_monthly_panel_2018_2026.csv"
    panel.to_csv(out_path, index=False)
    print(f"\nSaved harmonized panel to {out_path} ({len(panel)} months).")

    # Print key summary of 2024-2026 aligned table
    cols_show = [
        "month",
        "acled_gaza_pv_fatalities",
        "acled_gaza_pv_fat_std",
        "pv_fat_std_lag9",
        "health_births",
        "health_births_std",
        "interior_birth_registrations",
        "wra_est",
    ]
    print("\n--- Aligned 2023-10 to 2026-12 Panel Snapshot ---")
    pd.set_option("display.max_rows", 50)
    pd.set_option("display.width", 180)
    print(panel[panel["month"] >= "2023-10"][cols_show].to_string(index=False))
    return panel


if __name__ == "__main__":
    required = ["hdx_hapi_conflict_event_pse.csv", "acled_palestine_political_violence_monthly.xlsx", "hdx_hapi_population_pse.csv"]
    missing = [name for name in required if not (DATA_DIR / name).is_file()]
    if missing:
        raise SystemExit("Raw upstream inputs not bundled: " + ", ".join(missing) + ". Use python src/00_prepare_snapshot.py for snapshot replication.")
    build_monthly_panel()
