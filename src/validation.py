"""Walk-forward temporal validation, unseen-city GroupKFold, and diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold

from src.features import (
    SPATIAL_LOAD_FEATURES,
    build_features,
    fit_feature_stats,
    get_clean_training_mask,
)
from src.model import (
    FreightRateHybridModel,
    NaiveAllFeaturesBaseline,
    SingleHGBRBaseline,
)


TEMPORAL_FOLDS: List[Tuple[str, str, str]] = [
    ("2025-07-01", "2025-08-01", "Jul (1m)"),
    ("2025-08-01", "2025-09-01", "Aug (1m)"),
    ("2025-09-01", "2025-10-01", "Sep (1m)"),
    ("2025-10-01", "2025-11-01", "Oct (1m)"),
    ("2025-09-01", "2025-11-01", "Sep-Oct (2m)"),
]


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, clean_mask: np.ndarray) -> Dict[str, float]:
    """Compute both clean-subset and full-row regression metrics."""
    return {
        "clean_rmse": float(root_mean_squared_error(y_true[clean_mask], y_pred[clean_mask])),
        "clean_mae": float(mean_absolute_error(y_true[clean_mask], y_pred[clean_mask])),
        "clean_mape_pct": float(mean_absolute_percentage_error(y_true[clean_mask], y_pred[clean_mask]) * 100.0),
        "clean_r2": float(r2_score(y_true[clean_mask], y_pred[clean_mask])),
        "all_rmse": float(root_mean_squared_error(y_true, y_pred)),
        "all_mae": float(mean_absolute_error(y_true, y_pred)),
    }


def run_walk_forward_cv(train_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate baseline and hybrid models across expanding out-of-time windows."""
    df = train_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    rows: List[Dict[str, Any]] = []

    for tr_end, te_end, fold_name in TEMPORAL_FOLDS:
        tr_sub = df[df["date"] < tr_end].reset_index(drop=True)
        te_sub = df[(df["date"] >= tr_end) & (df["date"] < te_end)].reset_index(drop=True)
        y_te = te_sub["posted_rate"].to_numpy(dtype=float)
        te_clean = get_clean_training_mask(te_sub).to_numpy()

        # 1. Naive baseline (all features including quote_signal, no outlier filtering)
        naive = NaiveAllFeaturesBaseline().fit(tr_sub)
        m_naive = _compute_metrics(y_te, naive.predict(te_sub), te_clean)
        rows.append({"model": "Naive HGBR (w/ quote_signal)", "fold": fold_name, **m_naive})

        # 2. Single HGBR without quote_signal (still vulnerable to market_index level shift)
        single = SingleHGBRBaseline().fit(tr_sub)
        m_single = _compute_metrics(y_te, single.predict(te_sub), te_clean)
        rows.append({"model": "Single HGBR (no quote_signal)", "fold": fold_name, **m_single})

        # 3. Spatial-only Stage 1 RPM model (no temporal trend / quarter-end adjustment)
        hybrid = FreightRateHybridModel().fit(tr_sub)
        comps = hybrid.predict_components(te_sub)
        m_spatial = _compute_metrics(y_te, comps["base_rate"], te_clean)
        rows.append({"model": "Stage 1 Spatial RPM Only", "fold": fold_name, **m_spatial})

        # 4. Full Two-Stage Hybrid model
        m_hybrid = _compute_metrics(y_te, comps["predicted_rate"], te_clean)
        rows.append({"model": "Two-Stage Hybrid (Final)", "fold": fold_name, **m_hybrid})

    return pd.DataFrame(rows)


def run_unseen_city_cv(train_df: pd.DataFrame, n_splits: int = 8) -> Dict[str, float]:
    """Evaluate spatial generalization on held-out pickup cities using GroupKFold."""
    clean_df = train_df.loc[get_clean_training_mask(train_df)].reset_index(drop=True)
    gkf = GroupKFold(n_splits=n_splits)
    rmses, maes, mapes = [], [], []

    for tr_idx, te_idx in gkf.split(clean_df, groups=clean_df["pickup"]):
        tr_fold = clean_df.iloc[tr_idx].reset_index(drop=True)
        te_fold = clean_df.iloc[te_idx].reset_index(drop=True)
        model = FreightRateHybridModel(seeds=(42,)).fit(tr_fold)
        preds = model.predict(te_fold)
        y_true = te_fold["posted_rate"].to_numpy(dtype=float)
        rmses.append(root_mean_squared_error(y_true, preds))
        maes.append(mean_absolute_error(y_true, preds))
        mapes.append(mean_absolute_percentage_error(y_true, preds) * 100.0)

    return {
        "n_splits": n_splits,
        "unseen_city_clean_rmse": float(np.mean(rmses)),
        "unseen_city_clean_mae": float(np.mean(maes)),
        "unseen_city_clean_mape_pct": float(np.mean(mapes)),
    }


def run_random_split_trap_demo(train_df: pd.DataFrame) -> Dict[str, float]:
    """Quantify how a random 5-fold split overestimates Naive baseline vs temporal split."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, te_idx = next(kf.split(train_df))
    tr_fold = train_df.iloc[tr_idx].reset_index(drop=True)
    te_fold = train_df.iloc[te_idx].reset_index(drop=True)
    te_clean = get_clean_training_mask(te_fold).to_numpy()
    y_te = te_fold["posted_rate"].to_numpy(dtype=float)

    naive = NaiveAllFeaturesBaseline().fit(tr_fold)
    m_naive = _compute_metrics(y_te, naive.predict(te_fold), te_clean)
    hybrid = FreightRateHybridModel(seeds=(42,)).fit(tr_fold)
    m_hybrid = _compute_metrics(y_te, hybrid.predict(te_fold), te_clean)
    return {
        "random_split_naive_clean_rmse": m_naive["clean_rmse"],
        "random_split_hybrid_clean_rmse": m_hybrid["clean_rmse"],
    }


def save_diagnostic_plots(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    artifacts_dir: Path,
) -> None:
    """Create validation comparison, quote_signal drift, and temporal decomposition plots."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Walk-forward CV comparison chart
    summary = (
        cv_df.groupby("model", sort=False)[["clean_rmse", "clean_mae"]]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=180)
    x = np.arange(len(summary))
    width = 0.36
    bars1 = ax.bar(x - width / 2, summary["clean_rmse"], width, label="Mean Clean RMSE ($)", color="#064A56")
    bars2 = ax.bar(x + width / 2, summary["clean_mae"], width, label="Mean Clean MAE ($)", color="#4E9A9E")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"], rotation=12, ha="right", fontsize=9.5)
    ax.set_ylabel("Error ($)")
    ax.set_title("Walk-Forward Out-of-Time CV (5 Horizons, Jul–Oct 2025)", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(artifacts_dir / "cv_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. quote_signal monthly correlation drift chart
    tr = train_df.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    tr["ym"] = tr["date"].dt.to_period("M").astype(str)
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    va = val_df.copy()
    va["date"] = pd.to_datetime(va["date"])
    va["ym"] = va["date"].dt.to_period("M").astype(str)

    months, corr_rpm, corr_dist = [], [], []
    for ym, g in tr.groupby("ym"):
        months.append(ym)
        corr_rpm.append(float(g["quote_signal"].corr(g["rpm"])))
        corr_dist.append(float(g["quote_signal"].corr(g["distance"])))
    for ym, g in va.groupby("ym"):
        months.append(ym + " (Val)")
        corr_rpm.append(0.0)
        corr_dist.append(float(g["quote_signal"].corr(g["distance"])))

    fig, ax = plt.subplots(figsize=(10.0, 4.2), dpi=180)
    xm = np.arange(len(months))
    colors = ["#064A56" if c > 0.1 else ("#C0392B" if c < -0.1 else "#95A5A6") for c in corr_rpm]
    ax.bar(xm[:10] - 0.18, corr_rpm[:10], 0.35, color=colors[:10], label="corr(quote_signal, rate/mile)")
    ax.bar(xm + 0.18, corr_dist, 0.35, color="#7F8C8D", alpha=0.75, label="corr(quote_signal, distance)")
    ax.axhline(0.0, color="#2C3E50", linewidth=0.9)
    ax.set_xticks(xm)
    ax.set_xticklabels(months, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Pearson Correlation")
    ax.set_ylim(-0.85, 0.85)
    ax.set_title("Why quote_signal Must Be Dropped: Regime Flip & Collapse in Validation", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "quote_signal_drift.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Stage 2 temporal multiplier vs observed daily ratio
    clean_df = train_df.loc[get_clean_training_mask(train_df)].reset_index(drop=True)
    full_model = FreightRateHybridModel(seeds=(42,)).fit(train_df)
    comps = full_model.predict_components(clean_df)
    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(clean_df["date"]),
            "obs_ratio": clean_df["posted_rate"].to_numpy() / comps["base_rate"],
            "pred_mult": comps["temporal_multiplier"],
        }
    )
    daily_agg = daily_df.groupby("date").mean().reset_index()

    fig, ax = plt.subplots(figsize=(10.2, 4.2), dpi=180)
    ax.plot(daily_agg["date"], daily_agg["obs_ratio"], color="#7F8C8D", linewidth=1.2, alpha=0.85, label="Observed Daily Mean (posted_rate / base_rate)")
    ax.plot(daily_agg["date"], daily_agg["pred_mult"], color="#064A56", linewidth=2.0, label="Stage 2 Predicted Temporal Multiplier")
    ax.set_ylabel("Multiplier vs Base Spatial Rate")
    ax.set_title("Daily Temporal Drift, Weekly Macro Cycles & Quarter-End Surges (Jan–Oct 2025)", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(artifacts_dir / "temporal_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def run_all_validations(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    artifacts_dir: Path,
) -> Dict[str, Any]:
    """Run all validation suites, save JSON/CSV summaries and diagnostic plots."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cv_df = run_walk_forward_cv(train_df)
    cv_df.to_csv(artifacts_dir / "cv_fold_metrics.csv", index=False)

    summary_table = (
        cv_df.groupby("model", sort=False)[["clean_rmse", "clean_mae", "clean_mape_pct", "clean_r2", "all_rmse", "all_mae"]]
        .mean()
        .reset_index()
    )
    summary_table.to_csv(artifacts_dir / "cv_summary.csv", index=False)

    unseen_city = run_unseen_city_cv(train_df)
    random_trap = run_random_split_trap_demo(train_df)
    save_diagnostic_plots(train_df, val_df, cv_df, artifacts_dir)

    report_metrics: Dict[str, Any] = {
        "temporal_cv_summary": summary_table.to_dict(orient="records"),
        "temporal_cv_folds": cv_df.to_dict(orient="records"),
        "unseen_city_cv": unseen_city,
        "random_split_trap_demo": random_trap,
    }
    with open(artifacts_dir / "validation_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(report_metrics, fh, indent=2)

    return report_metrics
