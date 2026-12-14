from pathlib import Path
import json
import textwrap
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams["text.parse_math"] = False


def _new_page():
    fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
    fig.patch.set_facecolor("white")
    return fig


def _add_header(fig, title, subtitle):
    fig.text(0.06, 0.948, title, fontsize=15.0, fontweight="bold", color="#064A56")
    fig.text(0.06, 0.925, subtitle, fontsize=9.1, color="#455A60")
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.914, 0.914], color="#D0DCE0", linewidth=1.0, transform=fig.transFigure))


def _style_table(ax, cell_text, col_labels, col_widths, font_size=7.8, row_scale=1.38):
    ax.axis("off")
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, row_scale)
    for (row, _), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#064A56")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#F6F9FA" if row % 2 else "white")
    return tbl


def build_pdf(base_dir):
    root = Path(base_dir)
    reports_dir = root / "reports"
    summary = json.loads((reports_dir / "run_summary.json").read_text(encoding="utf-8"))
    cv_df = pd.read_csv(reports_dir / "temporal_cv_metrics.csv")
    abl_df = pd.read_csv(reports_dir / "ablation_metrics.csv")
    out_df = pd.read_csv(reports_dir / "outlier_sensitivity.csv")

    pdf_path = root / "Freight_Rate_Assessment_Report.pdf"
    dup_pdf = reports_dir / "Freight_Rate_Assessment_Report.pdf"
    if dup_pdf.exists():
        dup_pdf.unlink()

    with PdfPages(pdf_path) as pdf:
        fig1 = _new_page()
        _add_header(
            fig1,
            "Spotter Freight Rate Prediction — Assessment Report",
            "Train/Test Validation & Split Approach | Fixed December 2025 Forecast Chart",
        )

        fig1.text(0.06, 0.888, "1. Approach to Validate Train/Test Data and Split", fontsize=11.4, fontweight="bold", color="#064A56")
        bullets = [
            "• Strict temporal separation of preprocessing & training: train_test.csv spans Jan 1 – Oct 31, 2025 (48,000 loads) and validation.csv spans Nov 1 – Dec 31, 2025 (12,000 loads). All fitted preprocessing (medians, outlier thresholds) and models train strictly on prior dates.",
            "• Primary All-Observation evaluation & secondary domain clean slice: All-load metrics (MAE, RMSE, R2) are primary. Secondary clean metrics use an independent RPM band [1.15, 4.10] $/mi (1st–99th pct clean freight is $1.67–$3.18/mi; corrupted anomalies sit at $0.33–$0.99 and $5.00–$14.13/mi).",
            "• Selection rule & artifact provenance: Final model selection minimizes mean MAE (All) across >=8-month-history folds (Sep, Oct, Sep–Oct Holdout), selecting Hybrid ($101.40 vs. Ridge $111.92 and HistGBDT $123.84). Full CV tables come from offline python src/pipeline.py; CI (--skip-cv) runs fresh 48k training, predictions, and diagnostics.",
        ]
        y = 0.866
        for b in bullets:
            wrapped = textwrap.fill(b, width=98, subsequent_indent="  ")
            n_lines = wrapped.count("\n") + 1
            fig1.text(0.07, y, wrapped, fontsize=8.2, color="#223136", va="top")
            y -= 0.0148 * n_lines + 0.006

        hyb_folds = cv_df[cv_df["model"] == "Hybrid"].copy()
        fold_purposes = {
            "Jul": "Short-term (1 mo)",
            "Aug": "Noise-regime stability",
            "Sep": "Generalization + Q3 end",
            "Oct": "Recent market check",
            "Sep-Oct Holdout": "2-month horizon",
        }
        fold_rows = []
        for _, r in hyb_folds.iterrows():
            fold_rows.append([
                r["fold"],
                fold_purposes.get(r["fold"], ""),
                f"{int(r['n_obs_all']):,}",
                f"${r['mae_all']:.2f}",
                f"${r['rmse_all']:.2f}",
                f"{r['r2_all']:.4f}",
                f"${r['mae_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
            ])
        val_s = summary["validation_summary"]
        fold_rows.append([
            "Nov–Dec (Unlabeled)",
            "Final test forecast",
            f"{val_s['rows']:,}",
            f"Med ${val_s['median']:.2f}",
            "—",
            "—",
            "—",
            "—",
        ])
        ax_f = fig1.add_axes([0.06, 0.472, 0.88, 0.175])
        _style_table(
            ax_f,
            fold_rows,
            ["Hybrid Fold", "Purpose", "n (All)", "MAE (All)", "RMSE (All)", "R2 (All)", "MAE (Clean)", "MAPE (Clean)"],
            [0.155, 0.18, 0.09, 0.115, 0.115, 0.10, 0.12, 0.125],
            font_size=7.3,
            row_scale=1.42,
        )

        fig1.text(0.06, 0.432, "2. Fixed December 2025 Prediction Chart (score.py)", fontsize=11.4, fontweight="bold", color="#064A56")
        ax_dec = fig1.add_axes([0.05, 0.092, 0.90, 0.315])
        ax_dec.imshow(mpimg.imread(root / "scorer_results" / "candidate_december.png"))
        ax_dec.axis("off")

        dec_s = summary["december_summary"]
        fig1.text(
            0.06,
            0.065,
            f"Generated by score.py from data/december_chart_inputs.csv (31 daily predictions: min ${dec_s['min']:.2f}, "
            f"median ${dec_s['median']:.2f}, max ${dec_s['max']:.2f}).",
            fontsize=8.3,
            color="#455A60",
            va="top",
        )
        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = _new_page()
        _add_header(
            fig2,
            "Baselines, Feature Ablation, Geo Analysis & Outlier Sensitivity",
            "Experimental evidence backing feature engineering, multi-seed cold-start stability, and outlier thresholds",
        )

        fig2.text(0.06, 0.892, "3. Baseline & Rolling Selection Comparison (Sep–Oct Holdout, n = 9,523 all / 9,380 clean)", fontsize=10.3, fontweight="bold", color="#064A56")
        base_rows = []
        for _, r in cv_df[cv_df["fold"] == "Sep-Oct Holdout"].iterrows():
            base_rows.append([
                r["model"],
                f"${r['mae_all']:.2f}",
                f"${r['rmse_all']:.2f}",
                f"{r['r2_all']:.4f}",
                f"${r['mae_clean']:.2f}",
                f"${r['rmse_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
            ])
        ax_b = fig2.add_axes([0.06, 0.752, 0.88, 0.130])
        _style_table(
            ax_b,
            base_rows,
            ["Model", "MAE (All)", "RMSE (All)", "R2 (All)", "MAE (Clean)", "RMSE (Clean)", "MAPE (Clean)"],
            [0.16, 0.13, 0.14, 0.12, 0.15, 0.15, 0.15],
            font_size=7.6,
            row_scale=1.32,
        )

        fig2.text(0.06, 0.725, "4. Feature Ablation Study (Sep–Oct Holdout)", fontsize=10.3, fontweight="bold", color="#064A56")
        abl_rows = []
        for _, r in abl_df.iterrows():
            abl_rows.append([
                r["experiment"],
                str(int(r["n_features"])),
                f"${r['mae_all']:.2f}",
                f"${r['mae_clean']:.2f}",
                f"${r['rmse_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
                f"{r['r2_clean']:.4f}",
            ])
        ax_a = fig2.add_axes([0.06, 0.585, 0.88, 0.130])
        _style_table(
            ax_a,
            abl_rows,
            ["Experiment", "Features", "MAE (All)", "MAE (Clean)", "RMSE (Clean)", "MAPE (Clean)", "R2 (Clean)"],
            [0.39, 0.09, 0.10, 0.10, 0.11, 0.11, 0.10],
            font_size=7.4,
            row_scale=1.32,
        )

        fig2.text(0.06, 0.558, "5. Outlier Sensitivity (Pilot [0.70, 1.40] Retained; Tight [0.95, 1.05] Drops 581 Valid Loads)", fontsize=8.3, fontweight="bold", color="#064A56")
        out_rows = []
        for _, r in out_df.iterrows():
            out_rows.append([
                r["threshold"],
                f"{int(r['n_excluded']):,} ({r['pct_retained']:.2f}%)",
                f"${r['mae_all']:.2f}",
                f"${r['rmse_all']:.2f}",
                f"${r['mae_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
                f"{r['r2_clean']:.4f}",
            ])
        ax_o = fig2.add_axes([0.06, 0.415, 0.88, 0.134])
        _style_table(
            ax_o,
            out_rows,
            ["Strategy", "Excl (Retained %)", "MAE (All)", "RMSE (All)", "MAE (Clean)", "MAPE (Clean)", "R2 (Clean)"],
            [0.24, 0.18, 0.115, 0.115, 0.115, 0.12, 0.115],
            font_size=6.9,
            row_scale=1.22,
        )

        cs = summary["cold_start"]
        ms = cs["multi_seed"]
        fig2.text(
            0.06,
            0.390,
            f"6. Geo & Segment Analysis (5 Seeds, 28 Cities, Min Obs {ms['min_city_val_obs']} | Unseen MAE: ${ms['mean_unseen_mae_clean']:.2f} ± ${ms['std_unseen_mae_clean']:.2f})",
            fontsize=9.1,
            fontweight="bold",
            color="#064A56",
        )
        seg_defs = [
            ("Seen Origin & Dest (seed 7)", "seen_clean"),
            ("Origin Only Unseen (seed 7)", "origin_only_unseen"),
            ("Dest Only Unseen (seed 7)", "dest_only_unseen"),
            ("Both Origin & Dest Unseen (seed 7)", "both_unseen"),
            ("Short Haul (<= 500 mi)", "short_haul_le_500"),
            ("Mid Haul (500–1500 mi)", "mid_haul_500_1500"),
            ("Long Haul (> 1500 mi)", "long_haul_gt_1500"),
        ]
        seg_rows = []
        for label, key in seg_defs:
            m = cs[key]
            seg_rows.append([label, f"{m['n_obs']:,}", f"${m['mae']:.2f}", f"${m['rmse']:.2f}", f"{m['mape']:.2f}%", f"{m['r2']:.4f}"])
        ax_s = fig2.add_axes([0.06, 0.215, 0.88, 0.165])
        _style_table(
            ax_s,
            seg_rows,
            ["Evaluation Segment", "n (Clean)", "MAE", "RMSE", "MAPE", "R2"],
            [0.36, 0.12, 0.12, 0.13, 0.13, 0.14],
            font_size=7.4,
            row_scale=1.24,
        )

        fig2.text(0.06, 0.192, "7. Data-Quality Audit & Business Justifications", fontsize=10.2, fontweight="bold", color="#064A56")
        dq = summary["data_quality"]
        dq_rows = [
            ["Negative weights", f"Train: {dq['neg_weight_train']} ({dq['neg_weight_train_pct']:.2f}%) | Val: {dq['neg_weight_val']} ({dq['neg_weight_val_pct']:.2f}%)", "abs(weight) + w_neg flag (mirrors [5k, 47.5k] lb sign flip)"],
            ["Missing weights / mkt", f"Wt miss: {dq['miss_weight_train']}/{dq['miss_weight_val']} | Mkt miss: {dq['miss_mkt_train']}/{dq['miss_mkt_val']}", "Train median + flags; daily med mkt (CV train-only)"],
            ["quote_signal trap", f"Monthly corr range: {dq['quote_signal_corr_min']:+.2f} to {dq['quote_signal_corr_max']:+.2f}; flat in Nov–Dec", "Excluded from model inputs"],
            ["Label outliers / cities", f"Train pilot: {dq['label_outliers_train']} ({dq['label_outliers_train_pct']:.2f}%) | {dq['train_cities']}->{dq['val_cities']} cities", "Train-only filter; target-free geo coord fallback"],
        ]
        ax_dq = fig2.add_axes([0.06, 0.045, 0.88, 0.138])
        _style_table(
            ax_dq,
            dq_rows,
            ["Data Issue", "Observed Scope", "Treatment & Justification"],
            [0.21, 0.40, 0.39],
            font_size=7.1,
            row_scale=1.32,
        )
        pdf.savefig(fig2)
        plt.close(fig2)

        fig3 = _new_page()
        _add_header(
            fig3,
            "Prediction Diagnostics & Complete-Hybrid Feature Importance",
            "Calibration, residual distribution, residual vs. prediction, and permutation importance (Sep–Oct)",
        )
        ax_diag = fig3.add_axes([0.05, 0.18, 0.90, 0.69])
        ax_diag.imshow(mpimg.imread(reports_dir / "holdout_diagnostics.png"))
        ax_diag.axis("off")

        note = textwrap.fill(
            "Diagnostics confirm tight diagonal calibration (Actual vs. Predicted, R2 = 0.8294 all / 0.9970 clean), a zero-centered residual "
            "distribution, and symmetric error variance proportional to rate level (Residual vs. Predicted). Complete-model permutation "
            "importance measures clean MAE increase ($) across the full Ridge + HistGBDT pipeline when each feature group is shuffled.",
            width=100,
        )
        fig3.text(0.06, 0.135, note, fontsize=8.8, color="#223136", va="top")
        pdf.savefig(fig3)
        plt.close(fig3)

    print(f"Created canonical PDF report: {pdf_path}")


if __name__ == "__main__":
    build_pdf(Path(__file__).resolve().parent.parent)
