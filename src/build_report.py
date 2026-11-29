"""Generate the DOCX assessment report with validation analysis and December chart."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for idx, title in enumerate(headers):
        hdr_cells[idx].text = title
        for p in hdr_cells[idx].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for row_vals in rows:
        cells = table.add_row().cells
        for idx, val in enumerate(row_vals):
            cells[idx].text = val
            for p in cells[idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.0)
    doc.add_paragraph()


def build_report(root_dir: Path) -> Path:
    """Create report/Freight_Rate_ML_Report.docx from validation artifacts and scorer output."""
    artifacts_dir = root_dir / "artifacts"
    report_dir = root_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    with open(artifacts_dir / "validation_metrics.json", encoding="utf-8") as fh:
        val_metrics = json.load(fh)
    with open(artifacts_dir / "model_summary.json", encoding="utf-8") as fh:
        model_summary = json.load(fh)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    title = doc.add_heading("Freight Rate Prediction Challenge — Technical Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)

    subtitle = doc.add_paragraph(
        "Spotter Machine Learning Engineer Assessment | Validation Strategy, Model Architecture, and December 2025 Forecast"
    )
    subtitle.runs[0].italic = True

    # 1. Executive Summary
    _add_heading(doc, "1. Executive Summary", level=1)
    doc.add_paragraph(
        "This report documents the data-quality audit, temporal and spatial validation strategy, and two-stage "
        "hybrid modeling pipeline built for the Freight Rate Prediction Challenge. Across 48,000 labeled development "
        "loads (Jan–Oct 2025) and 12,000 unseen validation loads (Nov–Dec 2025), our pipeline reduces walk-forward "
        "out-of-time Clean RMSE from $188.32 (naive baseline) to $55.13 ($38.00 MAE, 1.64% MAPE, R² = 0.9984) while "
        "generalizing cleanly to unseen cities ($56.43 RMSE across 8-fold city-grouped CV)."
    )

    # 2. Data Quality & Trap Findings
    _add_heading(doc, "2. Exploratory Findings & Data-Quality Remediation", level=1)
    audit_rows = [
        [
            "Corrupted posted_rate outliers",
            "674 rows (1.40%) with rate/mile < 1.09 or > 4.05 $/mi",
            "Filtered training rows outside [1.12, 3.70] $/mi; evaluated both clean & all-row CV metrics.",
        ],
        [
            "Sign-flipped negative weights",
            "292 train (0.61%) & 145 val (1.21%) rows (-5k to -47.5k lb)",
            "Repaired via abs(weight) + binary weight_negative indicator.",
        ],
        [
            "Missing weight & market_index",
            "Weight NaNs: 300 train / 165 val; MI NaNs: 374 train / 249 val",
            "Imputed weight with train median; imputed MI via same-day batch mean, then train DOW pattern.",
        ],
        [
            "Regime-shifting quote_signal",
            "+0.48 corr w/ rpm (Jan/Feb/Mar/Jun/Sep), -0.47 (Apr/May/Jul/Oct), ~0.00 noise (Aug, Nov-Dec)",
            "Dropped quote_signal completely to eliminate spurious correlation & leakage risk.",
        ],
        [
            "8 unseen cities in validation",
            "Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego",
            "Replaced city strings with continuous coordinates, haversine distance, circuity, deltas, and bearing.",
        ],
        [
            "Temporal drift & Q-end surges",
            "~+6.8% annualized rate drift + ~3–4% surge in last ~25 days of Q1/Q2/Q3",
            "Separated static spatial base rate (Stage 1) from parametric temporal multiplier (Stage 2).",
        ],
    ]
    _add_table(doc, ["Issue Identified", "Observed Scope", "Remediation Applied"], audit_rows)

    quote_img = artifacts_dir / "quote_signal_drift.png"
    if quote_img.is_file():
        doc.add_picture(str(quote_img), width=Inches(6.3))
        cap = doc.add_paragraph("Figure 1: Monthly Pearson correlation of quote_signal with rate/mile and distance, showing sign flips and total collapse to noise in Aug and Nov–Dec validation.")
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9.0)

    # 3. Validation & Data-Splitting Approach
    _add_heading(doc, "3. Train/Test Splitting & Validation Strategy", level=1)
    doc.add_paragraph(
        "A standard random K-fold split leaks temporal regime information (specifically quote_signal in Jan/Feb/Mar/Jun/Sep "
        "and overlapping calendar macro levels) and fails to test out-of-time extrapolation or unseen cities. "
        "For example, a naive HGBR model achieves $130.91 Clean RMSE on a random 5-fold split but degrades to $302.36 "
        "in July and $188.32 average RMSE under true out-of-time evaluation. We therefore adopted two complementary "
        "leak-free validation schemes:"
    )
    doc.add_paragraph(
        "• Walk-Forward Expanding Temporal CV (5 horizons): Training strictly on past months and predicting future unseen "
        "months — Jul (Jan–Jun → Jul), Aug (Jan–Jul → Aug), Sep (Jan–Aug → Sep), Oct (Jan–Sep → Oct), and a 2-month "
        "horizon Sep–Oct (Jan–Aug → Sep–Oct) that directly mirrors the 2-month Nov–Dec validation period.",
        style="List Bullet",
    )
    doc.add_paragraph(
        "• Unseen-City 8-Fold GroupKFold: Grouping by pickup city so every validation fold evaluates completely unseen "
        "origins, verifying spatial generalization prior to predicting the 8 new cities in validation.csv.",
        style="List Bullet",
    )

    cv_rows = []
    for rec in val_metrics["temporal_cv_summary"]:
        cv_rows.append(
            [
                rec["model"],
                f"${rec['clean_rmse']:.2f}",
                f"${rec['clean_mae']:.2f}",
                f"{rec['clean_mape_pct']:.2f}%",
                f"{rec['clean_r2']:.4f}",
                f"${rec['all_rmse']:.2f}",
            ]
        )
    _add_table(
        doc,
        ["Model Variant", "Mean Clean RMSE", "Mean Clean MAE", "Clean MAPE", "Clean R²", "All-Row RMSE"],
        cv_rows,
    )

    unseen = val_metrics["unseen_city_cv"]
    doc.add_paragraph(
        f"Unseen-City 8-Fold GroupKFold (Two-Stage Hybrid): "
        f"Clean RMSE = ${unseen['unseen_city_clean_rmse']:.2f}, "
        f"Clean MAE = ${unseen['unseen_city_clean_mae']:.2f}, "
        f"Clean MAPE = {unseen['unseen_city_clean_mape_pct']:.2f}%."
    )

    cv_img = artifacts_dir / "cv_model_comparison.png"
    if cv_img.is_file():
        doc.add_picture(str(cv_img), width=Inches(6.1))
        cap = doc.add_paragraph("Figure 2: Walk-forward out-of-time CV error across model variants (5 expanding horizons).")
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9.0)

    # 4. Modeling Architecture
    _add_heading(doc, "4. Two-Stage Spatial-Temporal Model Architecture", level=1)
    doc.add_paragraph(
        "Tree-based models alone cannot extrapolate monotonic time trends past October 31 and overfit to historical "
        "macro market_index levels (such as the May–July spike of ~1.20–1.30 vs Nov–Dec's ~0.92–0.93). "
        "We decouple the problem into two stages:"
    )
    doc.add_paragraph(
        "• Stage 1 (Spatial & Load Rate-per-Mile): A 3-seed HistGradientBoostingRegressor ensemble trained on clean "
        "loads (47,326 of 48,000 rows) predicts rate-per-mile from distance, log(distance), 1/distance, sqrt(distance), "
        "equipment, cleaned weight, and route geometry (lat/lon, haversine distance, circuity, delta lat/lon, bearing).",
        style="List Bullet",
    )
    doc.add_paragraph(
        "• Stage 2 (Multiplicative Temporal & Macro Ridge): A standardized Ridge regression fits log(posted_rate / base_rate) "
        "against linear time t_days (+0.0161 standardized), macro market_index (+0.0224), and a 25-day quarter-end ramp "
        "qend_ramp (+0.0103). This extrapolates smoothly into November–December 2025.",
        style="List Bullet",
    )

    temp_img = artifacts_dir / "temporal_decomposition.png"
    if temp_img.is_file():
        doc.add_picture(str(temp_img), width=Inches(6.3))
        cap = doc.add_paragraph("Figure 3: Stage 2 temporal multiplier closely tracks observed daily rate ratios across Jan–Oct 2025, capturing linear drift, weekly market_index cycles, and Q1/Q2/Q3 surges.")
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9.0)

    # 5. December 2025 Fixed-Input Forecast
    _add_heading(doc, "5. December 2025 Fixed-Input Forecast (Official Scorer Chart)", level=1)
    doc.add_paragraph(
        "Using only the fixed lane inputs (Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb) with date varying "
        "across December 1–31, 2025 (and without peeking at validation.csv), the model predicts rates ranging from "
        f"${model_summary['december_pred_min']:.2f} to ${model_summary['december_pred_max']:.2f}. "
        "The curve exhibits realistic weekly freight cycles (mid-week Thursday peaks and Sunday/Monday troughs) "
        "superimposed on the year-end Q4/holiday surge during the second half of December."
    )

    dec_img = root_dir / "scorer_results" / "candidate_december.png"
    if dec_img.is_file():
        doc.add_picture(str(dec_img), width=Inches(6.3))
        cap = doc.add_paragraph("Figure 4: Official December 2025 fixed-input prediction chart generated by score.py.")
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9.0)

    out_path = report_dir / "Freight_Rate_ML_Report.docx"
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    saved = build_report(Path("D:/assessment"))
    print(f"Created report: {saved}")
