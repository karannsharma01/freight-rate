"""Unit and integration tests for the freight rate prediction pipeline."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import score
from src.features import build_features, fit_feature_stats
from src.model import FreightRateHybridModel


def _make_synthetic_train(n_rows: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=n_rows, freq="D")
    cities = [
        ("Lexington", 36.99, -85.00),
        ("Fort Wayne", 41.32, -85.36),
        ("Atlanta", 34.85, -86.29),
        ("Dallas", 31.83, -94.38),
    ]
    p_idx = rng.integers(0, len(cities), size=n_rows)
    d_idx = (p_idx + rng.integers(1, len(cities), size=n_rows)) % len(cities)
    distance = rng.uniform(200.0, 1200.0, size=n_rows)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], size=n_rows)
    weight = rng.uniform(15000.0, 42000.0, size=n_rows)
    market_index = 0.95 + 0.08 * np.sin(2 * np.pi * np.arange(n_rows) / 7.0)
    t_days = np.arange(n_rows, dtype=float)
    base_rpm = np.where(equipment == "Reefer", 2.35, np.where(equipment == "Flatbed", 2.25, 2.05))
    posted_rate = distance * base_rpm * (1.0 + 0.0002 * t_days) * (1.0 + 0.12 * (market_index - 1.0))

    df = pd.DataFrame(
        {
            "load_id": [f"TR-{i:06d}" for i in range(1, n_rows + 1)],
            "pickup": [cities[i][0] for i in p_idx],
            "delivery": [cities[i][0] for i in d_idx],
            "pickup_lat": [cities[i][1] for i in p_idx],
            "pickup_lon": [cities[i][2] for i in p_idx],
            "delivery_lat": [cities[i][1] for i in d_idx],
            "delivery_lon": [cities[i][2] for i in d_idx],
            "distance": distance,
            "equipment": equipment,
            "weight": weight,
            "date": dates.strftime("%Y-%m-%d"),
            "market_index": market_index,
            "quote_signal": rng.uniform(1.5, 2.5, size=n_rows),
            "posted_rate": posted_rate,
        }
    )
    # Inject synthetic negative weight, missing weight, missing market_index, and 2 outliers
    df.loc[0, "weight"] = -df.loc[0, "weight"]
    df.loc[1, "weight"] = np.nan
    df.loc[2, "market_index"] = np.nan
    df.loc[3, "posted_rate"] *= 5.0
    df.loc[4, "posted_rate"] *= 0.2
    return df


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train_df = _make_synthetic_train()
        self.stats = fit_feature_stats(self.train_df)

    def test_negative_weight_repair_and_imputation(self) -> None:
        sample = pd.DataFrame(
            [
                {
                    "pickup": "Lexington",
                    "delivery": "Fort Wayne",
                    "pickup_lat": 36.99,
                    "pickup_lon": -85.00,
                    "delivery_lat": 41.32,
                    "delivery_lon": -85.36,
                    "distance": 360.0,
                    "equipment": "Dry Van",
                    "weight": -32000.0,
                    "date": "2025-11-10",
                    "market_index": 0.95,
                },
                {
                    "pickup": "Lexington",
                    "delivery": "Fort Wayne",
                    "pickup_lat": 36.99,
                    "pickup_lon": -85.00,
                    "delivery_lat": 41.32,
                    "delivery_lon": -85.36,
                    "distance": 360.0,
                    "equipment": "Dry Van",
                    "weight": np.nan,
                    "date": "2025-11-10",
                    "market_index": np.nan,
                },
            ]
        )
        feats = build_features(sample, self.stats)
        self.assertAlmostEqual(feats.loc[0, "abs_weight"], 32000.0)
        self.assertEqual(feats.loc[0, "weight_negative"], 1.0)
        self.assertEqual(feats.loc[1, "weight_missing"], 1.0)
        self.assertAlmostEqual(feats.loc[1, "abs_weight"], self.stats.weight_median)
        # Missing market_index on same date borrows same-day mean (0.95)
        self.assertAlmostEqual(feats.loc[1, "mi_clean"], 0.95)

    def test_quote_signal_invariance_and_unseen_cities(self) -> None:
        model = FreightRateHybridModel(seeds=(42,), max_iter=80, min_samples_leaf=5).fit(self.train_df)
        unseen = pd.DataFrame(
            [
                {
                    "pickup": "UnseenOriginCity",
                    "delivery": "UnseenDestCity",
                    "pickup_lat": 40.51,
                    "pickup_lon": -86.87,
                    "delivery_lat": 25.50,
                    "delivery_lon": -97.23,
                    "distance": 1150.0,
                    "equipment": "Reefer",
                    "weight": 34000.0,
                    "date": "2025-11-15",
                    "market_index": 0.98,
                    "quote_signal": 0.01,
                },
                {
                    "pickup": "UnseenOriginCity",
                    "delivery": "UnseenDestCity",
                    "pickup_lat": 40.51,
                    "pickup_lon": -86.87,
                    "delivery_lat": 25.50,
                    "delivery_lon": -97.23,
                    "distance": 1150.0,
                    "equipment": "Reefer",
                    "weight": 34000.0,
                    "date": "2025-11-15",
                    "market_index": 0.98,
                    "quote_signal": 999.0,
                },
            ]
        )
        preds = model.predict(unseen)
        self.assertEqual(len(preds), 2)
        self.assertTrue(np.all(np.isfinite(preds)) and np.all(preds > 0))
        self.assertAlmostEqual(preds[0], preds[1], places=6)

    def test_minimal_december_schema_support(self) -> None:
        model = FreightRateHybridModel(seeds=(42,), max_iter=80, min_samples_leaf=5).fit(self.train_df)
        dec_sample = pd.DataFrame(
            [
                {
                    "pickup": "Lexington",
                    "delivery": "Fort Wayne",
                    "distance": 360.0,
                    "equipment": "Dry Van",
                    "weight": 32000.0,
                    "date": "2025-12-01",
                },
                {
                    "pickup": "Lexington",
                    "delivery": "Fort Wayne",
                    "distance": 360.0,
                    "equipment": "Dry Van",
                    "weight": 32000.0,
                    "date": "2025-12-31",
                },
            ]
        )
        preds = model.predict(dec_sample)
        self.assertTrue(np.all(preds > 0))
        self.assertGreater(preds[1], preds[0])

    def test_generated_outputs_pass_official_scorer(self) -> None:
        val_pred = ROOT_DIR / "validation_predictions.csv"
        dec_pred = ROOT_DIR / "data" / "december_chart_inputs.csv"
        if not val_pred.is_file() or not dec_pred.is_file():
            self.skipTest("Prediction outputs have not been generated yet.")
        score.validate_predictions(pd.read_csv(val_pred))
        dec_validated = score.validate_december(pd.read_csv(dec_pred))
        self.assertEqual(len(dec_validated), 31)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT_DIR / "score.py"),
                "--predictions",
                str(val_pred),
                "--december-predictions",
                str(dec_pred),
            ],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertTrue((ROOT_DIR / "scorer_results" / "candidate_december.png").is_file())


if __name__ == "__main__":
    unittest.main()
