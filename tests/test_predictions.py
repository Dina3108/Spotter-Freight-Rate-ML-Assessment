from pathlib import Path
import unittest
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


class TestPredictions(unittest.TestCase):
    def test_validation_predictions_contract(self):
        pred_path = ROOT / "validation_predictions.csv"
        tmpl_path = ROOT / "data" / "validation_predictions_template.csv"
        val_path = ROOT / "data" / "validation.csv"
        self.assertTrue(pred_path.is_file())
        self.assertTrue(tmpl_path.is_file())
        self.assertTrue(val_path.is_file())

        preds = pd.read_csv(pred_path)
        tmpl = pd.read_csv(tmpl_path)
        validation = pd.read_csv(val_path)

        self.assertEqual(list(preds.columns), ["load_id", "predicted_rate"])
        self.assertEqual(len(preds), 12000)
        self.assertEqual(list(preds["load_id"]), list(tmpl["load_id"]))
        self.assertEqual(set(preds["load_id"]), set(validation["load_id"]))
        self.assertEqual(len(preds), validation["load_id"].nunique())
        self.assertFalse(preds["predicted_rate"].isna().any())
        vals = preds["predicted_rate"].to_numpy(dtype=np.float64)
        self.assertTrue(np.isfinite(vals).all())
        self.assertTrue((vals > 0).all())

    def test_december_predictions_contract(self):
        dec_path = ROOT / "data" / "december_chart_inputs.csv"
        self.assertTrue(dec_path.is_file())
        dec = pd.read_csv(dec_path)

        expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
        self.assertEqual(list(dec.columns), expected_cols)
        self.assertEqual(len(dec), 31)
        self.assertFalse(dec["predicted_rate"].isna().any())
        vals = dec["predicted_rate"].to_numpy(dtype=np.float64)
        self.assertTrue(np.isfinite(vals).all())
        self.assertTrue((vals > 0).all())
        self.assertTrue((dec["pickup"] == "Lexington").all())
        self.assertTrue((dec["delivery"] == "Fort Wayne").all())
        self.assertTrue((dec["distance"] == 360).all())
        self.assertTrue((dec["equipment"] == "Dry Van").all())
        self.assertTrue((dec["weight"] == 32000).all())


if __name__ == "__main__":
    unittest.main()
