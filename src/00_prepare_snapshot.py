"""Validate bundled research inputs and stage a copy of the published panel.

This is snapshot replication, not recreation of the upstream ACLED/HDX extract.
No missing birth observations are filled and no source CSV is rewritten.
"""
import calendar
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from project_paths import DATA_DIR, OUT_DIR

PANEL = "gaza_monthly_panel_2018_2026.csv"
BIRTHS = "gaza-monthly-birth-counts-2025-2026-assumed.csv"
ACLED = "acled_gaza_monthly_conflict_2018_2026.csv"
WRA = "gaza_wra_population_baseline_2023.csv"

def require(condition, message):
    if not bool(condition):
        raise ValueError(message)

def validate_months(frame, name):
    require(frame["month"].notna().all(), f"{name}: missing month")
    require(frame["month"].str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all(), f"{name}: invalid month")
    require(frame["month"].is_unique, f"{name}: duplicate month")
    require(frame["month"].is_monotonic_increasing, f"{name}: months out of order")
    months = pd.period_range(frame["month"].iloc[0], frame["month"].iloc[-1], freq="M").astype(str)
    require(list(months) == frame["month"].tolist(), f"{name}: calendar gap")

def check_equal(left, right, name):
    require(np.allclose(left, right, rtol=1e-10, atol=1e-8, equal_nan=True), f"Snapshot mismatch: {name}")

def prepare():
    panel = pd.read_csv(DATA_DIR / PANEL)
    births = pd.read_csv(DATA_DIR / BIRTHS)
    acled = pd.read_csv(DATA_DIR / ACLED)
    for frame, name in [(panel, PANEL), (births, BIRTHS), (acled, ACLED)]:
        validate_months(frame, name)
    require(panel["month"].tolist() == acled["month"].tolist(), "Panel/ACLED month coverage differs")
    factor = 30.4375 / np.array([calendar.monthrange(int(m[:4]), int(m[5:]))[1] for m in panel.month])
    check_equal(panel.std_factor, factor, "standard month factor")
    for col in ("health_births", "interior_birth_registrations"):
        vals = births[col].dropna()
        require((np.isfinite(vals) & (vals >= 0) & (vals % 1 == 0)).all(), f"Invalid {col}")
        expected = panel[["month"]].merge(births[["month", col]], on="month", how="left")[col]
        check_equal(panel[col], expected, col)
    merged = panel[["month", "health_source_status"]].merge(
        births[["month", "health_source_status"]], on="month", how="left", suffixes=("_panel", "_source"))
    require(merged.health_source_status_panel.fillna("").equals(merged.health_source_status_source.fillna("")), "Source status differs")
    for count, url in [("health_births", "health_source_url"), ("interior_birth_registrations", "interior_source_url")]:
        require(births.loc[births[count].notna(), url].fillna("").str.startswith("https://").all(), f"Missing URL for {count}")
    for col in acled.columns:
        if col != "month":
            check_equal(panel[col], acled[col], col)
    for std, raw in [("health_births_std", "health_births"), ("interior_births_std", "interior_birth_registrations"),
                     ("acled_gaza_pv_fat_std", "acled_gaza_pv_fatalities"),
                     ("acled_gaza_ct_fat_std", "acled_gaza_ct_fatalities"),
                     ("acled_gaza_pv_ev_std", "acled_gaza_pv_events")]:
        check_equal(panel[std], panel[raw] * factor, std)
    for prefix, col in [("pv_fat_std", "acled_gaza_pv_fat_std"), ("ct_fat_std", "acled_gaza_ct_fat_std"),
                        ("pv_ev_std", "acled_gaza_pv_ev_std")]:
        for lag in range(13):
            check_equal(panel[f"{prefix}_lag{lag}"], panel[col].shift(lag), f"{prefix}_lag{lag}")
    require((panel.wra_est > 0).all(), "Non-positive modeled WRA")
    observed = births.set_index("month")
    require(observed.loc["2026-08", "health_births"] == 6177, "August 2026 changed")
    require(observed.loc["2026-09", "health_births"] == 6400, "September 2026 changed")
    require(observed.loc["2026-09", "health_source_status"] == "approximate", "September precision changed")
    hashes = {name: hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() for name in (PANEL, BIRTHS, ACLED, WRA)}
    manifest = {"replication_level": "published snapshot", "sha256": hashes,
                "months": len(panel), "health_months": int(births.health_births.notna().sum()),
                "interior_months": int(births.interior_birth_registrations.notna().sum()),
                "health_2025_total": int(births.loc[births.month.str.startswith("2025"), "health_births"].sum()),
                "source_verification": "URLs retained; external source contents not independently verified",
                "warning": "Final conflict month may be partial; never treat it as a complete exposure."}
    shutil.copy2(DATA_DIR / PANEL, OUT_DIR / PANEL)
    (OUT_DIR / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    prepare()
