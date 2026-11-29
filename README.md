# Freight Rate Prediction Challenge

See `freight-rate-ml-assessment-1-.pdf` for the full assessment instructions.

## Overview

This repository implements a **Two-Stage Spatial-Temporal Hybrid Model** for freight rate (`posted_rate`) prediction:

1. **Data Quality & Leakage Mitigation (`src/features.py`)**
   - Repairs sign-flipped negative `weight` values via `abs(weight)` with missingness/sign indicators and training-median imputation.
   - Imputes missing `market_index` values using same-day macro mean, falling back to a training-derived day-of-week profile for inputs without `market_index` (e.g., `data/december_chart_inputs.csv`).
   - Filters `674` (~1.40%) corrupted target outliers in `train_test.csv` (`rpm < 1.12` or `rpm > 3.70`).
   - Drops `quote_signal` completely after discovering it flips sign across months (`+0.48` in Jan/Feb/Mar/Jun/Sep, `-0.47` in Apr/May/Jul/Oct) and collapses to uncorrelated noise (`corr ≈ 0.00`) in Aug and Nov–Dec validation.
   - Replaces raw city names with continuous geographic geometry (`pickup_lat/lon`, `delivery_lat/lon`, `haversine_miles`, `circuity_ratio`, route deltas, and bearing) so the model generalizes seamlessly to the **8 unseen cities** in `validation.csv`.

2. **Two-Stage Hybrid Architecture (`src/model.py`)**
   - **Stage 1 (Spatial & Load Base Rate):** 3-seed `HistGradientBoostingRegressor` ensemble predicting `rate_per_mile` from distance transforms (`distance`, `log_distance`, `inv_distance`, `sqrt_distance`), equipment, cleaned weight, and route geometry.
   - **Stage 2 (Temporal & Macro Multiplier):** Regularized `Ridge` regression on `log(posted_rate / base_rate)` over linear time trend (`t_days`), macro `market_index`, and quarter-end ramp (`qend_ramp`), enabling smooth out-of-time extrapolation into Nov–Dec 2025.

3. **Validation Results (`src/validation.py`)**
   - **Walk-Forward Out-of-Time CV (5 horizons, Jul–Oct 2025):**
     - Naive HGBR (with `quote_signal`): `188.32` Clean RMSE / `111.45` Clean MAE
     - Single HGBR (no `quote_signal`): `106.63` Clean RMSE / `79.75` Clean MAE
     - Stage 1 Spatial RPM Only: `70.88` Clean RMSE / `48.71` Clean MAE
     - **Two-Stage Hybrid (Final): `55.13` Clean RMSE / `38.00` Clean MAE / `1.64%` MAPE / `0.9984` R²**
   - **8-Fold Unseen-City `GroupKFold`:** `56.43` Clean RMSE / `38.69` Clean MAE / `1.67%` MAPE

## Project Structure

```text
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── model.py
│   ├── validation.py
│   └── predict.py
├── tests/
│   └── test_pipeline.py
├── artifacts/                     # CV metrics JSON/CSVs and diagnostic charts
├── report/                        # Assessment DOCX report
├── scorer_results/
│   └── candidate_december.png
├── score.py
├── requirements.txt
└── validation_predictions.csv
```

## Setup & Usage

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run training, validation suite, and prediction generation:

```bash
python -m src.predict --root-dir .
```

Run the official scorer validation and generate `scorer_results/candidate_december.png`:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Run automated tests:

```bash
python -m unittest discover -s tests -v
```
