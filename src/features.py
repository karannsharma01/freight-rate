"""Data cleaning, city coordinate lookup, and feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


EARTH_RADIUS_MILES = 3958.8
EQUIPMENT_TYPES = ("Dry Van", "Flatbed", "Reefer")
EQUIPMENT_CODE_MAP = {name: float(idx) for idx, name in enumerate(EQUIPMENT_TYPES)}

# Clean rate-per-mile bounds determined from the clear bimodal gap in train_test.csv
# separating valid loads (~1.01-3.57 $/mi) from corrupted target outliers (<1.09 or >4.05 $/mi).
CLEAN_RPM_MIN = 1.12
CLEAN_RPM_MAX = 3.70

# Quarter-end ramp window in days (tuned via walk-forward temporal CV).
QUARTER_END_RAMP_DAYS = 25.0

SPATIAL_LOAD_FEATURES = [
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "abs_weight",
    "weight_missing",
    "weight_negative",
    "eq_code",
    "eq_Dry Van",
    "eq_Flatbed",
    "eq_Reefer",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine_miles",
    "circuity_ratio",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "bearing_sin",
    "bearing_cos",
]

TEMPORAL_MACRO_FEATURES = [
    "t_days",
    "mi_clean",
    "qend_ramp",
]


@dataclass
class FeatureStats:
    """Training-derived statistics for leak-free preprocessing at inference time."""

    reference_date: pd.Timestamp
    weight_median: float
    recent_mi_level: float
    mi_dow_offsets: Dict[int, float]
    city_coords: Dict[str, Tuple[float, float]]


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    lat1_r, lon1_r, lat2_r, lon2_r = np.radians([lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_city_coords(df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """Build a lookup map from city name to (latitude, longitude)."""
    coords: Dict[str, Tuple[float, float]] = {}
    if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
        for city, lat, lon in (
            df[["pickup", "pickup_lat", "pickup_lon"]]
            .dropna()
            .drop_duplicates(subset=["pickup"])
            .itertuples(index=False, name=None)
        ):
            coords[str(city)] = (float(lat), float(lon))
    if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
        for city, lat, lon in (
            df[["delivery", "delivery_lat", "delivery_lon"]]
            .dropna()
            .drop_duplicates(subset=["delivery"])
            .itertuples(index=False, name=None)
        ):
            coords.setdefault(str(city), (float(lat), float(lon)))
    return coords


def fit_feature_stats(train_df: pd.DataFrame) -> FeatureStats:
    """Compute imputation and coordinate lookup statistics solely from training data."""
    dates = pd.to_datetime(train_df["date"])
    reference_date = dates.min()
    weight_median = float(train_df["weight"].abs().median())

    # Use the final 30 days of training to anchor the macro market_index level when
    # forecasting dates without observed market_index (e.g. december_chart_inputs.csv).
    max_date = dates.max()
    recent_mask = dates >= (max_date - pd.Timedelta(days=30))
    recent_mi = train_df.loc[recent_mask, "market_index"]
    recent_mi_level = float(recent_mi.mean()) if recent_mi.notna().any() else float(train_df["market_index"].mean())

    tmp = pd.DataFrame({"dow": dates.dt.dayofweek, "mi": train_df["market_index"]})
    overall_mean = float(tmp["mi"].mean())
    dow_means = tmp.groupby("dow")["mi"].mean()
    mi_dow_offsets = {int(dow): float(val - overall_mean) for dow, val in dow_means.items()}

    return FeatureStats(
        reference_date=reference_date,
        weight_median=weight_median,
        recent_mi_level=recent_mi_level,
        mi_dow_offsets=mi_dow_offsets,
        city_coords=extract_city_coords(train_df),
    )


def get_clean_training_mask(df: pd.DataFrame) -> pd.Series:
    """Identify non-outlier rows in labeled data via clean rate-per-mile bounds."""
    rpm = df["posted_rate"] / df["distance"]
    return (rpm >= CLEAN_RPM_MIN) & (rpm <= CLEAN_RPM_MAX)


def _fill_coordinates(df: pd.DataFrame, city_coords: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    """Populate missing lat/lon columns from the training city coordinate table."""
    out = df.copy()
    for role in ("pickup", "delivery"):
        lat_col, lon_col = f"{role}_lat", f"{role}_lon"
        if lat_col not in out.columns:
            out[lat_col] = out[role].map(lambda c: city_coords[str(c)][0] if str(c) in city_coords else np.nan)
        if lon_col not in out.columns:
            out[lon_col] = out[role].map(lambda c: city_coords[str(c)][1] if str(c) in city_coords else np.nan)
        if out[lat_col].isna().any() or out[lon_col].isna().any():
            missing_cities = sorted(set(out.loc[out[lat_col].isna(), role].astype(str)))
            raise ValueError(f"Missing coordinates for {role} cities: {missing_cities}")
    return out


def _impute_market_index(df: pd.DataFrame, stats: FeatureStats) -> pd.Series:
    """Impute missing market_index using same-day batch mean, then training DOW pattern."""
    dates = pd.to_datetime(df["date"])
    dow_expected = stats.recent_mi_level + dates.dt.dayofweek.map(stats.mi_dow_offsets).fillna(0.0)
    if "market_index" not in df.columns:
        return dow_expected.astype(float)

    mi = pd.to_numeric(df["market_index"], errors="coerce")
    daily_means = mi.groupby(dates).transform("mean")
    return mi.fillna(daily_means).fillna(dow_expected).astype(float)


def build_features(df: pd.DataFrame, stats: FeatureStats) -> pd.DataFrame:
    """Clean raw load records and engineer spatial, load, and temporal features.

    Note: `quote_signal` is intentionally excluded because it exhibits severe regime shifts
    (positive leakage in Jan/Feb/Mar/Jun/Sep, inverted correlation in Apr/May/Jul/Oct,
    and pure uncorrelated noise in Aug and Nov-Dec validation).
    """
    out = _fill_coordinates(df, stats.city_coords)
    dates = pd.to_datetime(out["date"])

    # Clean weights: repair sign-flipped values and impute missing weights with train median.
    raw_weight = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_missing"] = raw_weight.isna().astype(float)
    out["weight_negative"] = (raw_weight < 0).astype(float)
    out["abs_weight"] = raw_weight.abs().fillna(stats.weight_median)

    # Spatial and route geometry features (allows generalization to unseen cities).
    hav = haversine_miles(
        out["pickup_lat"].to_numpy(dtype=float),
        out["pickup_lon"].to_numpy(dtype=float),
        out["delivery_lat"].to_numpy(dtype=float),
        out["delivery_lon"].to_numpy(dtype=float),
    )
    out["haversine_miles"] = hav
    out["circuity_ratio"] = out["distance"] / np.maximum(hav, 1.0)
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]
    out["abs_delta_lat"] = out["delta_lat"].abs()
    out["abs_delta_lon"] = out["delta_lon"].abs()
    bearing = np.arctan2(np.radians(out["delta_lon"]), np.radians(out["delta_lat"]))
    out["bearing_sin"] = np.sin(bearing)
    out["bearing_cos"] = np.cos(bearing)

    # Non-linear distance transforms to capture fixed base charge + marginal linehaul rate.
    out["log_distance"] = np.log(out["distance"])
    out["inv_distance"] = 1.0 / out["distance"]
    out["sqrt_distance"] = np.sqrt(out["distance"])

    # Equipment encoding
    for eq in EQUIPMENT_TYPES:
        out[f"eq_{eq}"] = (out["equipment"] == eq).astype(float)
    out["eq_code"] = out["equipment"].map(EQUIPMENT_CODE_MAP).fillna(-1.0).astype(float)

    # Temporal & macro features for Stage 2 multiplicative adjustment.
    out["t_days"] = (dates - stats.reference_date).dt.days.astype(float)
    out["mi_clean"] = _impute_market_index(out, stats)
    quarter_end = dates + pd.offsets.QuarterEnd(0)
    days_to_qend = (quarter_end - dates).dt.days.astype(float)
    out["qend_ramp"] = np.maximum(0.0, 1.0 - days_to_qend / QUARTER_END_RAMP_DAYS)

    return out
