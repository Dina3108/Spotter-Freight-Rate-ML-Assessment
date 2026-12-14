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

- **Temporal Validation (Strict Zero Leakage):** Forward-in-time evaluation (expanding monthly folds `Jul`, `Aug`, `Sep`, `Oct` and a 2-month `Sep–Oct` holdout) matching the `Nov–Dec` prediction horizon. Inside CV, coordinate lookups, daily `market_index` fallbacks, and training outlier masks fit strictly on prior training data; secondary clean evaluation uses a model-independent domain rule (`rpm` within `[1.15, 4.10] $/mi`), while all-observation metrics are reported as primary.
- **Unseen-City & Segment Generalization:** `8` cities in `validation.csv` never appear in `train_test.csv`. The model uses continuous coordinates, haversine distance, circuity, bearing, quadratic lat/lon terms, radial center distance, and US regional RBFs. Across 5 cold-start seeds (`7, 21, 42, 100, 2026`, `28` distinct held-out cities), unseen-city clean MAE averages `$40.71 ± $1.48` (worst `$42.60`, vs. `$39.23` seen).
- **Data Cleaning:**
  - Excluded `quote_signal` after discovering regime inversions across training months (`-0.99` to `+1.00`) and pure-noise collapse in Aug and Nov–Dec.
  - Corrected negative `weight` values via `abs(weight)` with missing/sign indicators and training-median imputation.
  - Imputed missing `market_index` using training daily medians in CV, and observed daily medians at final inference (`market_index` is an observed exogenous input in `validation.csv` used to populate `december_chart_inputs.csv`).
  - Filtered extreme training label outliers (`~1.41%`) using a pilot Huber model on training folds only.
- **Hybrid Model:** Predicts `posted_rate / distance` using a Huber IRLS `RobustRidge` base plus a pure-NumPy `HistGBDT` on residuals. While `HistGBDT` edges ahead on shorter single-month `Jul`/`Aug` folds, `HybridRateModel` achieves the lowest error on the 2-month `Sep–Oct` holdout (`$38.39` clean / `$93.94` all).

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
| `RobustRidgeRegressor` | $104.14 | $632.39 | $48.76 | $86.41 | 2.08% | 0.9961 |
| `NumpyHistGBDT` | $127.79 | $639.41 | $72.76 | $115.67 | 3.00% | 0.9929 |
| `HybridRateModel` | **$93.94** | **$630.25** | **$38.39** | **$75.36** | **1.63%** | **0.9970** |

