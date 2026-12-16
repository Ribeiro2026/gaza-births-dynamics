"""Independent, parsimonious sensitivity checks using supplied observations only.

Positive lag k = exposure in t-k. No 2024 annual benchmark enters these fits.
The results are associations, not causal estimates. No missing exposure is zero-filled.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from project_paths import OUT_DIR

LAGS = range(-4, 15)
STD_DAYS = 30.4375

def profile(panel, reported_only=False):
    y = panel.health_births_std.where(panel.health_births_std > 0)
    if reported_only:
        y = y.where(panel.health_source_status.eq("reported"))
    x = panel.acled_gaza_pv_fat_std.copy()
    # Last row is potentially incomplete; do not use it even in placebo leads.
    x.iloc[-1] = np.nan
    lagged = pd.DataFrame({k: x.shift(k) for k in LAGS})
    common = y.notna() & lagged.notna().all(axis=1)
    rows = []
    for k in LAGS:
        yy, xx = y[common], lagged.loc[common, k]
        if len(yy) < 4 or xx.nunique() < 2:
            rows.append((k, len(yy), np.nan, np.nan))
        else:
            r, p = pearsonr(xx, yy)
            rows.append((k, len(yy), r, p))
    out = pd.DataFrame(rows, columns=["lag", "n_common", "r", "p_nominal"])
    valid = out.p_nominal.notna()
    out["p_holm"] = np.nan
    if valid.any():
        out.loc[valid, "p_holm"] = multipletests(out.loc[valid, "p_nominal"], method="holm")[1]
    return out

def features(panel):
    x = panel.acled_gaza_pv_fat_std.copy()
    x.iloc[-1] = np.nan
    a = pd.DataFrame(index=panel.index)
    a["lag9"] = np.log1p(x.shift(9))
    a["kernel"] = np.log1p(.15*x.shift(8) + .60*x.shift(9) + .25*x.shift(10))
    a["sin"] = np.sin(2*np.pi*panel.cal_month/12)
    a["cos"] = np.cos(2*np.pi*panel.cal_month/12)
    for lag in (8, 9, 10):
        a[f"lag{lag}"] = np.log1p(x.shift(lag))
    return a

SPECS = {"lag9": ["lag9"], "kernel": ["kernel"],
         "ridge_distributed_seasonal": ["lag8", "lag9", "lag10", "sin", "cos"]}

def predict(X, y, train, test, cols):
    # Fixed regularization; no tuning on 2024 or held-out observations.
    if not cols:
        return np.full(int(test.sum()), float(y[train].mean()))
    model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    model.fit(X.loc[train, cols], np.log(y[train]))
    return np.exp(model.predict(X.loc[test, cols]))

def run():
    panel = pd.read_csv(OUT_DIR / "gaza_monthly_panel_2018_2026.csv")
    profiles = []
    scores = []
    estimates = []
    influence = []
    X = features(panel)
    y = panel.health_births_std
    complete = X.notna().all(axis=1)
    year = panel.year
    for sample in ("all_supplied", "reported_only"):
        p = profile(panel, sample == "reported_only")
        p["sample"] = sample
        profiles.append(p)
        observed = y.notna() & (y > 0) & complete
        if sample == "reported_only":
            observed &= panel.health_source_status.eq("reported")
        # Leave-one-month-out influence on the simple lag-9 correlation.
        for idx in panel.index[observed]:
            keep = observed & (panel.index != idx)
            r, _ = pearsonr(panel.loc[keep, "pv_fat_std_lag9"], y[keep])
            influence.append({"sample":sample, "excluded_month":panel.loc[idx,"month"], "r_lag9":r})
        for name, cols in {"mean_baseline": [], **SPECS}.items():
            splits = [("train_2025_test_2026", observed & year.eq(2025), observed & year.eq(2026)),
                      ("train_2026_test_2025", observed & year.eq(2026), observed & year.eq(2025))]
            # Rolling-origin prediction, with at least twelve training observations.
            for idx in panel.index[observed][12:]:
                splits.append(("rolling_origin", observed & (panel.index < idx), observed & (panel.index == idx)))
            groups = {}
            for split, train, test in splits:
                if train.sum() < 6 or not test.any():
                    continue
                pred = predict(X, y, train, test, cols) * panel.loc[test,"days_in_month"].to_numpy()/STD_DAYS
                truth = panel.loc[test, "health_births"].to_numpy()
                groups.setdefault(split, []).extend(zip(truth, pred))
            for split, pairs in groups.items():
                a = np.array(pairs)
                err = a[:,1]-a[:,0]
                scores.append(dict(sample=sample, model=name, split=split, n=len(a),
                                   rmse=np.sqrt(np.mean(err**2)), mae=np.mean(np.abs(err)),
                                   bias_pct=100*err.sum()/a[:,0].sum()))
            if name == "mean_baseline":
                continue
            test = year.eq(2024) & complete
            pred = predict(X, y, observed, test, cols) * panel.loc[test,"days_in_month"].to_numpy()/STD_DAYS
            low, high = X.loc[observed, cols].min(), X.loc[observed, cols].max()
            outside = ((X.loc[test, cols] < low) | (X.loc[test, cols] > high))
            for idx, value in zip(panel.index[test], pred):
                unsupported = outside.columns[outside.loc[idx]].tolist()
                estimates.append(dict(month=panel.loc[idx, "month"], sample=sample, model=name,
                                      estimate_births=value, status="model_estimate_unconstrained",
                                      outside_training_range=bool(unsupported),
                                      extrapolated_features=";".join(unsupported)))
    pd.concat(profiles).to_csv(OUT_DIR / "robustness_lag_profile.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT_DIR / "robustness_temporal_validation.csv", index=False)
    pd.DataFrame(estimates).to_csv(OUT_DIR / "robustness_2024_estimates.csv", index=False)
    pd.DataFrame(influence).to_csv(OUT_DIR / "robustness_lag9_influence.csv", index=False)
    notes = {"warning": "Exploratory; nominal Pearson p-values assume independent observations. Holm addresses multiple testing, not serial dependence.",
             "prediction": "Exponentiated fitted log response; no log-normal mean correction. Fixed ridge penalty; no 2024 benchmark, no calibrated allocation. Predictions may extrapolate beyond training support. The outside_training_range flag is a marginal range check, not a guarantee of joint support. Do not use these estimates as verified monthly counts or preferred reconstructions.",
             "validation": "Backward year holdout is not a forecast. Rolling-origin tests only use earlier birth observations; exposure snapshot is retrospective and may include revisions.",
             "uncertainty": "No calibrated prediction intervals claimed for these small-sample sensitivity models."}
    (OUT_DIR / "robustness_notes.json").write_text(json.dumps(notes,indent=2)+"\n")
    print(pd.DataFrame(scores).to_string(index=False))
    print(pd.DataFrame(estimates).groupby(["sample","model"]).estimate_births.sum().to_string())

if __name__ == "__main__":
    run()
