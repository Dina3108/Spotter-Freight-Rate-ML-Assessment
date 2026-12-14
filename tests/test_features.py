from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import build_city_coords, build_daily_market, build_features, fit_train_stats


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.train_df = pd.DataFrame({
            "load_id": ["TR-1", "TR-2", "TR-3", "TR-4"],
            "pickup": ["Dallas", "Austin", "Dallas", "Austin"],
            "delivery": ["Austin", "Dallas", "Tulsa", "Tulsa"],
            "pickup_lat": [32.78, 30.27, 32.78, 30.27],
            "pickup_lon": [-96.80, -97.74, -96.80, -97.74],
            "delivery_lat": [30.27, 32.78, 36.15, 36.15],
            "delivery_lon": [-97.74, -96.80, -95.99, -95.99],
            "distance": [200.0, 210.0, 260.0, 460.0],
            "equipment": ["Dry Van", "Reefer", "Flatbed", "Dry Van"],
            "weight": [30000.0, -25000.0, np.nan, 35000.0],
            "date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
            "market_index": [1.02, np.nan, 0.98, 1.05],
            "quote_signal": [2.10, 1.95, 2.25, 2.01],
            "posted_rate": [480.0, 560.0, 620.0, 950.0],
        })
        self.val_df = pd.DataFrame({
            "load_id": ["TE-1"],
            "pickup": ["Chicago"],
            "delivery": ["Dallas"],
            "pickup_lat": [41.88],
            "pickup_lon": [-87.63],
            "delivery_lat": [32.78],
            "delivery_lon": [-96.80],
            "distance": [920.0],
            "equipment": ["Reefer"],
            "weight": [-31000.0],
            "date": ["2025-11-05"],
            "market_index": [np.nan],
            "quote_signal": [2.05],
        })

    def test_missing_and_negative_values_handled(self):
        coords = build_city_coords([self.train_df, self.val_df])
        mkt = build_daily_market([self.train_df, self.val_df])
        stats = fit_train_stats(self.train_df)
        feats = build_features(self.train_df, coords, mkt, stats)

        self.assertFalse(feats.isna().any().any())
        self.assertTrue(np.isfinite(feats.to_numpy()).all())
        self.assertAlmostEqual(float(feats.loc[1, "w_k"]), 25.0)
        self.assertEqual(float(feats.loc[1, "w_neg"]), 1.0)
        self.assertEqual(float(feats.loc[2, "w_missing"]), 1.0)
        self.assertNotIn("quote_signal", feats.columns)

    def test_unseen_city_produces_finite_features(self):
        coords = build_city_coords([self.train_df])
        mkt = build_daily_market([self.train_df])
        stats = fit_train_stats(self.train_df)
        feats = build_features(self.val_df, coords, mkt, stats)

        self.assertEqual(feats.shape[0], 1)
        self.assertFalse(feats.isna().any().any())
        self.assertTrue(np.isfinite(feats.to_numpy()).all())
        self.assertAlmostEqual(float(feats.loc[0, "w_k"]), 31.0)


if __name__ == "__main__":
    unittest.main()
