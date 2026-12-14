# Freight Rate Prediction Challenge

End-to-end freight rate prediction pipeline implemented using only `numpy`, `pandas`, and `matplotlib` (`requirements.txt`).

## Project Structure

- `.github/workflows/ci.yml` — Automated CI on Python `3.14` running unit tests, fresh model training (`pipeline.py --skip-cv`), report build (`build_report.py`), and `score.py` on every push and pull request
- `data/`
  - `train_test.csv` — Labeled development data (Jan 1 – Oct 31, 2025; 48,000 loads)
  - `validation.csv` — Unlabeled validation loads (Nov 1 – Dec 31, 2025; 12,000 loads)
  - `validation_predictions_template.csv` — Output template (`load_id,predicted_rate`)
  - `december_chart_inputs.csv` — Fixed December 2025 lane inputs (`Lexington` to `Fort Wayne`, 360 mi, Dry Van, 32,000 lb)
- `src/`
  - `features.py` — Input validation, coordinate fallback, daily `market_index` imputation, and spatial/temporal feature engineering
  - `models.py` — Pure-NumPy `RobustRidgeRegressor` (Huber IRLS), `NumpyHistGBDT` (histogram gradient boosted trees), and `HybridRateModel`
  - `validate.py` — Temporal expanding-window CV, rolling model selection, baseline comparisons, outlier sensitivity, feature ablation, and multi-seed cold-start analysis
  - `pipeline.py` — Trains the final model, exports `validation_predictions.csv`, fills `data/december_chart_inputs.csv`, saves diagnostic charts, and writes `reports/run_manifest.json`
  - `build_report.py` — Builds the canonical `Freight_Rate_Assessment_Report.pdf` at repository root
- `tests/`
  - `test_features.py` — Tests missing/negative weights, missing coordinates/columns, invalid distances, unknown equipment, malformed dates, and missing `market_index`
  - `test_models.py` — Tests output shapes, positivity, finiteness, and deterministic reproducibility
  - `test_predictions.py` — Verifies `validation_predictions.csv` and `data/december_chart_inputs.csv` contracts against both `validation.csv` and templates
- `reports/` — Saved CV metrics, ablation results, outlier sensitivity table, run manifest, and diagnostic plots
- `score.py` — Provided validation and December chart script
- `Freight_Rate_Assessment_Report.pdf` — Canonical technical report covering validation/split approach, baselines, ablation, geo/segment analysis, outlier sensitivity, diagnostics, and `candidate_december.png`

## Setup & Run

```bash
python -m pip install -r requirements.txt
python src/pipeline.py
python src/build_report.py
python -m unittest discover -s tests -v
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

To run only the temporal CV, rolling selection, outlier sensitivity, ablation, and multi-seed cold-start suite:

```bash
python src/validate.py
```

## Key Methodology Highlights

- **Strict Temporal Separation:** Forward-in-time evaluation (`Jul`, `Aug`, `Sep`, `Oct` expanding folds and a 2-month `Sep–Oct` holdout) mirrors the `Nov–Dec` forecast horizon. All fitted preprocessing (weight/market medians, training outlier rules) and models fit strictly on prior training data.
- **Primary All-Observation Metrics & Clean Domain Rule:** All-observation metrics (`MAE (All)`, `RMSE (All)`, `R2 (All)`) are reported as primary. Secondary clean evaluation uses a model-independent domain rule (`1.15 <= rpm <= 4.10 $/mi`), justified because 1st–99th percentile freight rates span `$1.67–$3.18/mi` while corrupted label anomalies fall at `$0.33–$0.99/mi` and `$5.00–$14.13/mi`.
- **Unseen-City & Segment Generalization:** `8` cities in `validation.csv` never appear in `train_test.csv`. The model uses continuous coordinates (with target-free coordinate lookup and fallback to US centroid if absent), haversine distance, circuity, bearing, quadratic lat/lon terms, radial center distance, and 8 US regional RBFs. Across 5 cold-start seeds (`7, 21, 42, 100, 2026`; `28` distinct held-out cities, minimum `124` validation loads per held-out city), unseen-city clean MAE averages `$40.71 ± $1.48` (worst `$42.60`, vs. `$39.23` seen; all-row unseen MAE averages `$97.27 ± $10.06`).
- **Data Cleaning & Justifications:**
  - Excluded `quote_signal` after observing monthly correlation sign flips (`-0.99` to `+1.00`) and pure-noise collapse in Aug and Nov–Dec.
  - Corrected negative `weight` values via `abs(weight)` plus a `w_neg` indicator flag: negative weights span `[-47,500, -5,000]` lb—an exact mirror of valid `[5,000, 47,500]` lb payloads, indicating a sign-entry artifact rather than backhaul/credit semantics (and reducing residual variance vs. raw negative weights).
  - Imputed missing `market_index` using training daily medians inside CV; at inference, `market_index` is an observed exogenous date-level input in `validation.csv` (used to supply daily December `market_index` for `december_chart_inputs.csv`).
  - Evaluated pilot residual ratio distribution (`min=0.18`, `p1=0.95`, `p25=0.99`, `p50=1.00`, `p75=1.01`, `p99=1.06`, `max=5.25`) and compared 6 distinct strategies in `reports/outlier_sensitivity.csv`: `No filtering (L2)` (`0` excluded, `MAE All $104.70`), `Huber-only` (`0` excluded, `$94.23`), `Conservative [0.35, 2.80]` (`407` excluded, `$94.06`), `Pilot [0.70, 1.40]` (`533` excluded, `$94.03`), `Tight [0.95, 1.05]` (`1,114` excluded, `$93.71`), and `Winsorized [0.70, 1.40]` (`0` excluded, `$94.53`).

## ML Model Algorithm & Rolling Selection

`HybridRateModel` (implemented from scratch in `numpy` inside `src/models.py`) predicts rate-per-mile (`posted_rate / distance`) and multiplies back by `distance`:

1. **Outlier Filtering (Pilot Pass):** Retains training samples within `[0.70, 1.40]` of a Huber IRLS pilot fit (~`1.41%` extreme training labels excluded).
2. **Stage 1 — `RobustRidgeRegressor` (Huber IRLS + L2):** Solves weighted normal equations (`alpha=15.0`, `huber_delta=0.18`, `15` IRLS steps) capturing smooth trend, annual harmonics, quarter-end surges, distance curves, and spatial RBFs.
3. **Stage 2 — `NumpyHistGBDT` (Histogram GBDT on Residuals):** Quantizes features into `64` quantile bins (`uint8`) and fits `140` depth-4 Huber-clipped trees (`learning_rate=0.05`, `min_samples_leaf=45`, `l2_reg=25.0`, `col_subsample=0.75`, `row_subsample=0.85`) using `np.bincount`.
4. **Rolling Model Selection:** Across the 4 expanding monthly folds (`Jul`–`Oct`), `HistGBDT` wins `Jul` (`$100.72` MAE all) and `Aug` (`$93.61`), giving it the lower 4-fold average (`$109.52` vs. `$125.25`) on shorter 6–7 month training windows, whereas **`HybridRateModel` wins both recent folds `Sep` (`$90.02`) and `Oct` (`$120.24`) plus the 2-month `Sep–Oct` holdout (`$93.94`)** once >= 8 months of history are available—motivating `HybridRateModel` for the 10-month `Jan–Oct -> Nov–Dec` forecast without tuning hyperparameters on `Sep–Oct`.

### Holdout Benchmark (Sep–Oct 2025, `n = 9,523` all / `9,380` clean)

| Model | MAE (All) | RMSE (All) | R^2 (All) | MAE (Clean) | RMSE (Clean) | MAPE (Clean) |
| --- | --- | --- | --- | --- | --- | --- |
| `MedianRPM` | $256.95 | $684.25 | 0.7990 | $204.10 | $298.86 | 9.27% |
| `SimpleLinear` | $184.92 | $671.65 | 0.8063 | $130.51 | $222.48 | 5.37% |
| `RobustRidgeRegressor` | $104.14 | $632.39 | 0.8283 | $48.76 | $86.41 | 2.08% |
| `NumpyHistGBDT` | $127.79 | $639.41 | 0.8244 | $72.76 | $115.67 | 3.00% |
| `HybridRateModel` | **$93.94** | **$630.25** | **0.8294** | **$38.39** | **$75.36** | **1.63%** |

## Reproducibility

- **Supported environment & pinned dependencies (`requirements.txt`):** Python `3.14` (matching both `reports/run_manifest.json` generated on `3.14.7` and GitHub Actions CI `python-version: "3.14"`), `matplotlib==3.11.2`, `numpy==2.5.4`, `pandas==2.3.3`.
- **Fixed random seeds:** `DEFAULT_GBDT_CFG["seed"] = 42`, cold-start multi-seed suite `[7, 21, 42, 100, 2026]`, permutation importance `seed = 42`.
- **Run manifest:** `python src/pipeline.py` generates `reports/run_manifest.json` recording Python/library versions, seeds, hyperparameters, and SHA-256 hashes of all input/output CSVs.
