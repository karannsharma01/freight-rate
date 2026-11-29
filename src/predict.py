"""End-to-end training, validation, and prediction CLI for Freight Rate Challenge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.features import get_clean_training_mask
from src.model import FreightRateHybridModel
from src.validation import run_all_validations


def resolve_data_paths(root_dir: Path) -> Dict[str, Path]:
    """Resolve input file paths from data/ (preferred) or root hyphenated filenames."""
    data_dir = root_dir / "data"
    candidates = {
        "train": (data_dir / "train_test.csv", root_dir / "train-test.csv"),
        "val": (data_dir / "validation.csv", root_dir / "validation.csv"),
        "template": (
            data_dir / "validation_predictions_template.csv",
            root_dir / "validation-predictions-template.csv",
        ),
        "december": (data_dir / "december_chart_inputs.csv", root_dir / "december-chart-inputs.csv"),
    }
    resolved: Dict[str, Path] = {}
    for key, (primary, fallback) in candidates.items():
        if primary.is_file():
            resolved[key] = primary
        elif fallback.is_file():
            resolved[key] = fallback
        else:
            raise FileNotFoundError(f"Could not locate {key} CSV at {primary} or {fallback}")
    return resolved


def run_pipeline(root_dir: Path, skip_validation: bool = False) -> Dict[str, object]:
    """Execute validation, final model training, and prediction file generation."""
    paths = resolve_data_paths(root_dir)
    artifacts_dir = root_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(paths["train"])
    val_df = pd.read_csv(paths["val"])
    template_df = pd.read_csv(paths["template"])
    dec_df = pd.read_csv(paths["december"])

    val_metrics = None
    if not skip_validation:
        val_metrics = run_all_validations(train_df, val_df, artifacts_dir)

    model = FreightRateHybridModel().fit(train_df)

    # Generate validation_predictions.csv aligned strictly to template load_id order.
    val_preds = model.predict(val_df)
    pred_lookup = dict(zip(val_df["load_id"].astype(str), np.round(val_preds, 2)))
    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_lookup)
    if out_val["predicted_rate"].isna().any():
        raise ValueError("Missing predicted_rate for one or more template load_id values.")

    val_out_path = root_dir / "validation_predictions.csv"
    out_val.to_csv(val_out_path, index=False)

    # Generate December chart predictions (only date changes; Lexington -> Fort Wayne).
    dec_preds = model.predict(dec_df)
    out_dec = dec_df.copy()
    out_dec["predicted_rate"] = np.round(dec_preds, 2)
    out_dec.to_csv(paths["december"], index=False)

    # Keep root hyphenated file synchronized if it exists.
    root_dec = root_dir / "december-chart-inputs.csv"
    if root_dec.is_file() and root_dec.resolve() != paths["december"].resolve():
        out_dec.to_csv(root_dec, index=False)

    clean_mask = get_clean_training_mask(train_df)
    summary = {
        "train_rows": int(len(train_df)),
        "clean_train_rows": int(clean_mask.sum()),
        "outlier_rows_filtered": int((~clean_mask).sum()),
        "validation_rows": int(len(out_val)),
        "validation_pred_min": float(out_val["predicted_rate"].min()),
        "validation_pred_median": float(out_val["predicted_rate"].median()),
        "validation_pred_max": float(out_val["predicted_rate"].max()),
        "december_pred_min": float(out_dec["predicted_rate"].min()),
        "december_pred_max": float(out_dec["predicted_rate"].max()),
        "stage2_coefficients_standardized": model.stage2_summary(),
        "validation_metrics_available": val_metrics is not None,
    }
    with open(artifacts_dir / "model_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Freight Rate Hybrid Model and generate predictions.")
    parser.add_argument("--root-dir", type=Path, default=Path("."), help="Project root directory.")
    parser.add_argument("--skip-validation", action="store_true", help="Skip CV benchmark suite.")
    args = parser.parse_args()

    summary = run_pipeline(args.root_dir.resolve(), skip_validation=args.skip_validation)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
