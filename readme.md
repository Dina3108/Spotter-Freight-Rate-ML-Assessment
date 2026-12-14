# Freight Rate Prediction Challenge

End-to-end freight rate prediction pipeline implemented using only `numpy`, `pandas`, and `matplotlib` (`requirements.txt`).

## Project Structure

- `data/`
  - `train_test.csv` — Labeled development data (Jan 1 – Oct 31, 2025; 48,000 loads)
  - `validation.csv` — Unlabeled validation loads (Nov 1 – Dec 31, 2025; 12,000 loads)
  - `validation_predictions_template.csv` — Output template (`load_id,predicted_rate`)
  - `december_chart_inputs.csv` — Fixed December 2025 lane inputs (`Lexington` to `Fort Wayne`, 360 mi, Dry Van, 32,000 lb)
- `src/`
  - `features.py` — Data cleaning, coordinate lookup, daily `market_index` imputation, and spatial/temporal feature engineering
  - `models.py` — Pure-NumPy `RobustRidgeRegressor` (Huber IRLS), `NumpyHistGBDT` (histogram gradient boosted trees), and `HybridRateModel`
  - `validate.py` — Temporal expanding-window CV, baseline comparisons, feature ablation, and geographical/segment cold-start analysis
  - `pipeline.py` — Trains the final model, generates `validation_predictions.csv`, fills `data/december_chart_inputs.csv`, and saves diagnostic charts
  - `build_report.py` — Builds `Freight_Rate_Assessment_Report.pdf`
- `tests/`
  - `test_features.py` — Tests missing/negative handling, `quote_signal` exclusion, and unseen-city feature finiteness
  - `test_models.py` — Tests output shapes, positivity, finiteness, and deterministic reproducibility
  - `test_predictions.py` — Verifies `validation_predictions.csv` and `data/december_chart_inputs.csv` contracts against the templates
- `score.py` — Provided validation and December chart script
- `Freight_Rate_Assessment_Report.pdf` — Technical report covering validation strategy, baselines, ablation, geo/segment analysis, diagnostics, and `candidate_december.png`

## Setup & Run

```bash
python -m pip install -r requirements.txt
python src/pipeline.py
python src/build_report.py
python -m unittest discover -s tests -v
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

To run only the temporal CV, ablation, and cold-start stress test:

```bash
python src/validate.py
```

## Key Methodology Highlights

- **Temporal Validation:** Strict forward-in-time evaluation (expanding monthly folds and a 2-month Sep–Oct holdout) matching the Nov–Dec prediction horizon.
- **Unseen-City Generalization:** 8 cities in `validation.csv` never appear in `train_test.csv`. The model uses continuous coordinates, haversine distance, circuity, bearing, quadratic lat/lon terms, radial center distance, and US regional RBFs instead of city-ID memorization.
- **Data Cleaning:**
  - Excluded `quote_signal` after discovering regime inversions across training months (`+0.95` to `-0.98`) and pure-noise collapse in Aug and Nov–Dec.
  - Corrected negative `weight` values via `abs(weight)` with missing/sign indicators and training-median imputation.
  - Imputed missing `market_index` using same-date median.
  - Filtered extreme training label outliers (`~1.4%`) using a pilot Huber model while keeping full evaluation tracking.
- **Hybrid Model:** Predicts `posted_rate / distance` using a Huber IRLS `RobustRidge` base (capturing trend, annual harmonics, quarter-end surges, distance curves, and spatial surface) plus a pure-NumPy `HistGBDT` on residuals.

## ML Model Algorithm

The solution uses **`HybridRateModel`** (implemented from scratch in `numpy` inside `src/models.py`) predicting rate-per-mile (`posted_rate / distance`) and multiplying back by `distance`:

1. **Outlier Filtering (Pilot Pass):** Fits an initial Huber IRLS Ridge regressor and retains training samples whose target ratio falls within `[0.70, 1.40]` of the pilot prediction (~98.6% of rows), preventing corrupted rate labels from skewing fits.
2. **Stage 1 — `RobustRidgeRegressor` (Huber IRLS + L2 Regularization):**
   - Solves weighted normal equations iteratively (`alpha=15.0`, `huber_delta=0.18`, `15` IRLS steps) over standardized features.
   - Captures smooth extrapolation signals: linear time drift (`days_elapsed`), annual Fourier harmonics, end-of-quarter surges, inverse/log distance curves, equipment interactions, and continuous spatial surfaces (quadratic lat/lon + 8 US regional RBFs).
3. **Stage 2 — `NumpyHistGBDT` (Histogram Gradient Boosted Decision Trees on Residuals):**
   - Quantizes features into `64` quantile bins (`uint8`) and builds depth-4 regression trees (`140` trees, `learning_rate=0.05`, `min_samples_leaf=45`, `l2_reg=25.0`, `col_subsample=0.75`, `row_subsample=0.85`, Huber-clipped gradients with `huber_delta=0.18`) using vectorized `np.bincount` histograms.
   - Models nonlinear feature interactions on the Stage 1 residuals without `days_elapsed`, preserving clean temporal extrapolation while boosting accuracy.
4. **Final Prediction:** `predicted_rate = max(ridge_pred + gbdt_residual_pred, 0.5) * distance`.

### Holdout Benchmark (Sep–Oct 2025)

| Model | MAE (All) | RMSE (All) | MAE (Clean) | RMSE (Clean) | MAPE (Clean) | R^2 (Clean) |
| --- | --- | --- | --- | --- | --- | --- |
| `MedianRPM` | $256.95 | $684.25 | $203.69 | $295.92 | 9.27% | 0.9537 |
| `SimpleLinear` | $185.12 | $671.77 | $130.21 | $217.04 | 5.37% | 0.9751 |
| `RobustRidgeRegressor` | $104.09 | $632.33 | $48.20 | $69.47 | 2.08% | 0.9974 |
| `NumpyHistGBDT` | $127.92 | $639.40 | $72.39 | $104.29 | 3.00% | 0.9942 |
| `HybridRateModel` | **$93.83** | **$630.19** | **$37.77** | **$54.89** | **1.62%** | **0.9984** |

