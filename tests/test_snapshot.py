import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_paths import DATA_DIR, OUT_DIR

class SnapshotTests(unittest.TestCase):
    def test_calendar_and_lag(self):
        p = pd.read_csv(DATA_DIR / "gaza_monthly_panel_2018_2026.csv")
        self.assertEqual(p.month.tolist(), pd.period_range("2018-01","2026-12",freq="M").astype(str).tolist())
        np.testing.assert_allclose(p.pv_fat_std_lag9, p.acled_gaza_pv_fat_std.shift(9), equal_nan=True)
        s = p.dropna(subset=["health_births_std","pv_fat_std_lag9"])
        self.assertEqual(len(s),22)
        self.assertAlmostEqual(pearsonr(s.health_births_std,s.pv_fat_std_lag9).statistic,-0.8760558858,places=7)

    def test_provenance(self):
        b = pd.read_csv(DATA_DIR / "gaza-monthly-birth-counts-2025-2026-assumed.csv").set_index("month")
        self.assertEqual(b.loc["2026-08","health_births"],6177)
        self.assertEqual(b.loc["2026-09","health_births"],6400)
        self.assertEqual(b.loc["2026-09","health_source_status"],"approximate")
        self.assertTrue(b.loc["2026-11":"2026-12","health_births"].isna().all())
        self.assertEqual(b.loc["2025-01":"2025-12","health_births"].sum(),50224)

    def test_multiplicity(self):
        p = pd.read_csv(DATA_DIR / "lag_cross_correlation_profile.csv")
        valid = p.p_prewhitened.notna()
        adjusted = multipletests(p.loc[valid,"p_prewhitened"],method="holm")[1]
        self.assertFalse((adjusted < .05).any())

    def test_robustness_outputs_if_generated(self):
        path = OUT_DIR / "robustness_2024_estimates.csv"
        if not path.exists():
            self.skipTest("Run python run_replication.py first")
        r = pd.read_csv(path)
        self.assertEqual(len(r),72)
        self.assertTrue(r.status.eq("model_estimate_unconstrained").all())
        self.assertTrue((r.estimate_births>0).all())
        self.assertIn("outside_training_range", r.columns)
        self.assertTrue(r.outside_training_range.any())
        self.assertEqual(r.groupby(["sample","model"]).month.nunique().tolist(),[12]*6)

if __name__ == "__main__":
    unittest.main()
