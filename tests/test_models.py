from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models import HybridRateModel, NumpyHistGBDT, RobustRidgeRegressor


class TestModels(unittest.TestCase):
    def _make_synthetic(self, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, 1.0, size=(300, 8))
        y = 2.2 + 0.25 * x[:, 0] - 0.15 * x[:, 1] + 0.10 * np.maximum(x[:, 2], 0.0) + rng.normal(0.0, 0.05, size=300)
        y[0] = 12.0
        y[1] = 0.2
        return x, y

    def test_ridge_and_gbdt_shapes_and_finiteness(self):
        x, y = self._make_synthetic(1)
        ridge = RobustRidgeRegressor(alpha=5.0, huber_delta=0.2, n_iters=10).fit(x, y)
        gbdt = NumpyHistGBDT(n_estimators=20, max_depth=3, min_samples_leaf=15, max_bins=32, seed=42).fit(x, y)

        p_r = ridge.predict(x)
        p_g = gbdt.predict(x)
        self.assertEqual(p_r.shape, (300,))
        self.assertEqual(p_g.shape, (300,))
        self.assertTrue(np.isfinite(p_r).all())
        self.assertTrue(np.isfinite(p_g).all())
        self.assertAlmostEqual(float(gbdt.feature_importances_.sum()), 1.0, places=5)

    def test_hybrid_reproducibility_and_positivity(self):
        x, y = self._make_synthetic(2)
        cfg = {"n_estimators": 25, "max_depth": 3, "min_samples_leaf": 15, "max_bins": 32, "seed": 99}
        m1 = HybridRateModel(ridge_alpha=5.0, gbdt_params=cfg).fit(x, x, y)
        m2 = HybridRateModel(ridge_alpha=5.0, gbdt_params=cfg).fit(x, x, y)

        p1 = m1.predict(x, x)
        p2 = m2.predict(x, x)
        self.assertTrue(np.allclose(p1, p2))
        self.assertTrue((p1 > 0).all())
        self.assertTrue(np.isfinite(p1).all())


if __name__ == "__main__":
    unittest.main()
