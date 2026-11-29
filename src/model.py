"""Two-stage spatial-temporal decomposition model and comparison baselines."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.features import (
    SPATIAL_LOAD_FEATURES,
    TEMPORAL_MACRO_FEATURES,
    FeatureStats,
    build_features,
    fit_feature_stats,
    get_clean_training_mask,
)


class FreightRateHybridModel:
    """Two-stage multiplicative freight rate predictor.

    Stage 1 learns time-invariant rate-per-mile as a non-linear function of distance,
    equipment, weight, and geographic lane geometry using clean (outlier-filtered) loads.
    Stage 2 models the multiplicative log-residual with regularized linear regression over
    time trend, macro market_index, and quarter-end ramp so temporal drift extrapolates
    smoothly into unseen future months (Nov-Dec 2025).
    """

    def __init__(
        self,
        seeds: Tuple[int, ...] = (42, 101, 2025),
        max_iter: int = 450,
        learning_rate: float = 0.045,
        max_leaf_nodes: int = 63,
        min_samples_leaf: int = 25,
        l2_regularization: float = 1.0,
        ridge_alpha: float = 5.0,
    ) -> None:
        self.seeds = seeds
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.ridge_alpha = ridge_alpha

        self.feature_stats_: FeatureStats | None = None
        self.stage1_models_: List[HistGradientBoostingRegressor] = []
        self.stage2_scaler_: StandardScaler | None = None
        self.stage2_model_: Ridge | None = None

    def fit(self, train_df: pd.DataFrame) -> "FreightRateHybridModel":
        """Fit feature statistics, Stage 1 spatial RPM ensemble, and Stage 2 temporal Ridge."""
        self.feature_stats_ = fit_feature_stats(train_df)
        clean_mask = get_clean_training_mask(train_df)
        clean_df = train_df.loc[clean_mask].reset_index(drop=True)
        feat_df = build_features(clean_df, self.feature_stats_)

        X1 = feat_df[SPATIAL_LOAD_FEATURES].to_numpy(dtype=float)
        y_rpm = (clean_df["posted_rate"] / clean_df["distance"]).to_numpy(dtype=float)

        self.stage1_models_ = []
        stage1_preds = np.zeros(len(clean_df), dtype=float)
        for seed in self.seeds:
            model = HistGradientBoostingRegressor(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                random_state=seed,
            )
            model.fit(X1, y_rpm)
            self.stage1_models_.append(model)
            stage1_preds += model.predict(X1)
        stage1_preds /= len(self.stage1_models_)

        base_rate = stage1_preds * clean_df["distance"].to_numpy(dtype=float)
        log_residual = np.log(clean_df["posted_rate"].to_numpy(dtype=float) / np.maximum(base_rate, 1.0))

        self.stage2_scaler_ = StandardScaler()
        X2 = self.stage2_scaler_.fit_transform(feat_df[TEMPORAL_MACRO_FEATURES].to_numpy(dtype=float))
        self.stage2_model_ = Ridge(alpha=self.ridge_alpha)
        self.stage2_model_.fit(X2, log_residual)
        return self

    def predict_components(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return base rate, temporal multiplier, and final predicted rate arrays."""
        if self.feature_stats_ is None or not self.stage1_models_ or self.stage2_model_ is None or self.stage2_scaler_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")

        feat_df = build_features(df, self.feature_stats_)
        X1 = feat_df[SPATIAL_LOAD_FEATURES].to_numpy(dtype=float)
        rpm_pred = np.mean([m.predict(X1) for m in self.stage1_models_], axis=0)
        base_rate = rpm_pred * df["distance"].to_numpy(dtype=float)

        X2 = self.stage2_scaler_.transform(feat_df[TEMPORAL_MACRO_FEATURES].to_numpy(dtype=float))
        multiplier = np.exp(self.stage2_model_.predict(X2))
        predicted_rate = np.maximum(base_rate * multiplier, 1.0)
        return {
            "base_rate": base_rate,
            "temporal_multiplier": multiplier,
            "predicted_rate": predicted_rate,
        }

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict posted freight rate ($) for each load row."""
        return self.predict_components(df)["predicted_rate"]

    def stage2_summary(self) -> Dict[str, float]:
        """Return standardized Stage 2 log-multiplier coefficients for reporting."""
        if self.stage2_model_ is None:
            raise RuntimeError("Model must be fitted first.")
        summary = {"intercept": float(self.stage2_model_.intercept_)}
        for name, coef in zip(TEMPORAL_MACRO_FEATURES, self.stage2_model_.coef_):
            summary[name] = float(coef)
        return summary


class NaiveAllFeaturesBaseline:
    """Unfiltered single HGBR including quote_signal and raw temporal features (for ablation)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.stats_: FeatureStats | None = None
        self.model_: HistGradientBoostingRegressor | None = None

    def fit(self, train_df: pd.DataFrame) -> "NaiveAllFeaturesBaseline":
        self.stats_ = fit_feature_stats(train_df)
        feat_df = build_features(train_df, self.stats_)
        cols = SPATIAL_LOAD_FEATURES + ["t_days", "mi_clean", "quote_signal"]
        feat_df["quote_signal"] = pd.to_numeric(train_df["quote_signal"], errors="coerce").to_numpy()
        self.model_ = HistGradientBoostingRegressor(max_iter=300, random_state=self.random_state)
        self.model_.fit(feat_df[cols].to_numpy(dtype=float), train_df["posted_rate"].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.stats_ is not None and self.model_ is not None
        feat_df = build_features(df, self.stats_)
        cols = SPATIAL_LOAD_FEATURES + ["t_days", "mi_clean", "quote_signal"]
        feat_df["quote_signal"] = pd.to_numeric(df["quote_signal"], errors="coerce").to_numpy()
        return np.maximum(self.model_.predict(feat_df[cols].to_numpy(dtype=float)), 1.0)


class SingleHGBRBaseline:
    """Outlier-filtered single HGBR without quote_signal (shows tree market_index overfitting)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.stats_: FeatureStats | None = None
        self.model_: HistGradientBoostingRegressor | None = None

    def fit(self, train_df: pd.DataFrame) -> "SingleHGBRBaseline":
        self.stats_ = fit_feature_stats(train_df)
        clean_df = train_df.loc[get_clean_training_mask(train_df)].reset_index(drop=True)
        feat_df = build_features(clean_df, self.stats_)
        cols = SPATIAL_LOAD_FEATURES + ["mi_clean"]
        self.model_ = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=63, random_state=self.random_state
        )
        self.model_.fit(feat_df[cols].to_numpy(dtype=float), clean_df["posted_rate"].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.stats_ is not None and self.model_ is not None
        feat_df = build_features(df, self.stats_)
        cols = SPATIAL_LOAD_FEATURES + ["mi_clean"]
        return np.maximum(self.model_.predict(feat_df[cols].to_numpy(dtype=float)), 1.0)
