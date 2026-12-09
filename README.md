# Freight Rate Prediction — Spatial-Temporal Hybrid ML Pipeline

An end-to-end, leak-free machine learning pipeline for forecasting truckload freight spot rates (`posted_rate`) across unseen future months and unseen origin/destination cities.

> **Headline Results (Walk-Forward Out-of-Time CV, 5 Horizons Jul–Oct 2025):**
> - **Clean RMSE:** `$55.13` *(down **70.7%** from `$188.32` naive baseline)*
> - **Clean MAE / MAPE:** `$38.00` / `1.64%` (`R² = 0.9984`)
> - **Unseen-City Generalization (8-Fold `GroupKFold`):** `$56.43` Clean RMSE / `$38.69` MAE / `1.67%` MAPE

---

## 1. Problem Statement & Data Quality Audit

The dataset spans **48,000 labeled development loads** (`Jan–Oct 2025`) and **12,000 unseen validation loads** (`Nov–Dec 2025`), plus a fixed-lane December forecast (`31` days). Exploratory analysis uncovered six production-style traps that break standard out-of-the-box regression models:

| Challenge Discovered | Observed Scope | Engineering Fix (`src/features.py`) |
|---|---|---|
| **Regime-shifting `quote_signal`** | `+0.48` corr w/ rate-per-mile in 5 mos, `-0.47` in 4 mos, `~0.00` noise in Aug & Nov–Dec | **Dropped completely** to prevent temporal leakage & spurious correlation |
| **8 unseen validation cities** | `Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego` | Replaced city names with continuous **lat/lon, haversine, circuity, deltas, & bearing** |
| **Corrupted target outliers** | `674` rows (`1.40%`) outside `$1.12–$3.70/mi` (`0.33` to `14.13 $/mi`) | Filtered outliers during training (`get_clean_training_mask`); reported clean & all-row CV |
| **Sign-flipped negative weights** | `292` train (`0.61%`) & `145` val (`1.21%`) negative weights (`-5k` to `-47.5k` lb) | Repaired via `abs(weight)` + binary `weight_negative` indicator |
| **Missing `weight` & `market_index`** | `weight` NaNs (`300`/`165`), `market_index` NaNs (`374`/`249`) & omitted in Dec inputs | Training median for `weight`; same-day batch mean / training DOW fallback for `market_index` |
| **Trend & quarter-end drift** | `~+6.8%/yr` upward drift + `+3–4%` Q1/Q2/Q3-end surges; trees cannot extrapolate | Separated static spatial pricing (**Stage 1**) from parametric temporal extrapolation (**Stage 2**) |

---

## 2. Visual Results & Analysis

### A. Detecting Feature Leakage & Concept Drift (`quote_signal`)
![quote_signal monthly correlation drift](artifacts/quote_signal_drift.png)

`quote_signal` flips sign across training months (`+0.48` vs `-0.47`) and collapses to pure uncorrelated noise (`~0.00`) in August and Nov–Dec validation—making a random train/test split falsely optimistic (`$130.91` RMSE) while failing out-of-time (`$188.32` RMSE).

### B. Walk-Forward Out-of-Time CV Benchmark
![Walk-forward out-of-time CV model comparison](artifacts/cv_model_comparison.png)

Across 5 expanding temporal folds (`Jul`, `Aug`, `Sep`, `Oct`, and 2-month `Sep–Oct`), removing `quote_signal`, modeling `rate_per_mile` spatially, and separating temporal extrapolation slashes Clean RMSE from `$188.32` to **`$55.13`** (`$38.00` MAE).

| Model Variant | Mean Clean RMSE | Mean Clean MAE | Clean MAPE | Clean R² | All-Row RMSE |
|---|---:|---:|---:|---:|---:|
| Naive HGBR (w/ `quote_signal`) | `$188.32` | `$111.45` | `4.68%` | `0.9780` | `$649.43` |
| Single HGBR (no `quote_signal`) | `$106.63` | `$79.75` | `3.37%` | `0.9933` | `$637.86` |
| Stage 1 Spatial RPM Only | `$70.88` | `$48.71` | `2.05%` | `0.9972` | `$628.33` |
| **Two-Stage Hybrid (Final)** | **`$55.13`** | **`$38.00`** | **`1.64%`** | **`0.9984`** | **`$625.52`** |

### C. Why Hybrid Decomposition Works (Temporal Multiplier)
![Daily temporal drift, weekly cycles, and quarter-end surges](artifacts/temporal_decomposition.png)

Stage 2 (`Ridge` on `log(posted_rate / base_rate)` over `t_days`, `mi_clean`, and a 25-day `qend_ramp`) tracks the observed daily freight multiplier almost 1-to-1 across Jan–Oct 2025, capturing linear inflation, weekly `market_index` oscillations, and Q1/Q2/Q3 quarter-end surges.

### D. December 2025 Fixed-Lane Forecast (`score.py` Output)
![December 2025 fixed-lane predicted load rate](scorer_results/candidate_december.png)

Holding the lane constant (`Lexington → Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb) and varying only `date`, predictions range smoothly from **`$824.90` to `$879.99`**, capturing realistic Thursday peaks, Sunday troughs, and the late-December Q4/year-end freight surge.

---

## 3. Architecture & Validation Design

1. **Stage 1 — Spatial & Load Base Rate (`src/model.py`):** A 3-seed `HistGradientBoostingRegressor` ensemble trained on `47,326` clean loads predicts `rate_per_mile` from `distance`, `log_distance`, `inv_distance` (captures fixed drop/pickup fee ÷ miles), `sqrt_distance`, equipment, cleaned weight, and route geometry (`lat/lon`, `haversine_miles`, `circuity_ratio`, `delta_lat/lon`, `bearing_sin/cos`).
2. **Stage 2 — Parametric Temporal Multiplier:** A standardized `Ridge(alpha=5.0)` fits `log(posted_rate / base_rate)` against linear time `t_days` (`+0.0161`), macro `mi_clean` (`+0.0224`), and 25-day quarter-end ramp `qend_ramp` (`+0.0103`), extrapolating smoothly into Nov–Dec 2025 without overfitting tree leaves.
3. **Validation Strategy (`src/validation.py`):** Combines 5 expanding walk-forward temporal horizons (`Sep–Oct` matches the 2-month `Nov–Dec` forecast window) with an 8-fold `GroupKFold` grouped by `pickup` city (`$56.43` Clean RMSE).

---

## 4. Conclusion & Key Takeaways

- **Validation design decides production success:** Random K-fold CV hides temporal leakage (`quote_signal`) and trend extrapolation failures; walk-forward temporal CV + spatial `GroupKFold` exposes both before deployment.
- **Right inductive bias beats raw model complexity:** Tree models excel at non-linear spatial/lane pricing (`Stage 1`) but fail on monotonic time extrapolation; pairing them with a regularized linear multiplier (`Stage 2`) delivers both high accuracy (`1.64%` MAPE) and stable future forecasting (`Dec` curve).
- **Geography over memorized IDs:** Replacing categorical city names with continuous coordinates and route geometry enables zero-shot generalization to unseen origin/destination markets.

---

## 5. Project Structure & Quickstart

```text
├── data/                              # train_test.csv, validation.csv, template & dec inputs
├── src/
│   ├── features.py                    # Leak-free FeatureStats, data cleaning, spatial/time features
│   ├── model.py                       # FreightRateHybridModel (Stage 1 HGBR + Stage 2 Ridge)
│   ├── validation.py                  # Walk-forward CV, GroupKFold, diagnostic plots
│   ├── predict.py                     # End-to-end training, CV, & CSV prediction CLI
│   └── build_report.py                # Automated DOCX technical report generator
├── tests/test_pipeline.py             # Unit & official scorer integration tests
├── artifacts/                         # CV metrics JSON/CSVs & diagnostic PNGs
├── report/Freight_Rate_ML_Report.docx # Full assessment technical report
├── scorer_results/                    # Official score.py output chart
├── score.py                           # Official validation & December chart generator
├── requirements.txt
└── validation_predictions.csv         # Final 12,000 validation predictions
```

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run validation suite, train final model, and generate predictions
python -m src.predict --root-dir .

# 3. Validate outputs and regenerate scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 4. Run automated unit & integration tests
python -m unittest discover -s tests -v
```
