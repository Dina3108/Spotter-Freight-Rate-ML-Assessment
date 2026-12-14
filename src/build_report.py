from pathlib import Path
import json
import shutil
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


def _style_table(ax, cell_text, col_labels, col_widths, font_size=7.9, row_scale=1.42):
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
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((reports_dir / "run_summary.json").read_text(encoding="utf-8"))
    cv_df = pd.read_csv(reports_dir / "temporal_cv_metrics.csv")
    abl_df = pd.read_csv(reports_dir / "ablation_metrics.csv")

    pdf_path = reports_dir / "Freight_Rate_Assessment_Report.pdf"
    root_pdf = root / "Freight_Rate_Assessment_Report.pdf"

    with PdfPages(pdf_path) as pdf:
        fig1 = _new_page()
        _add_header(
            fig1,
            "Spotter Freight Rate Prediction — Assessment Report",
            "Train/Test Validation & Split Approach | Fixed December 2025 Forecast Chart",
        )

        fig1.text(0.06, 0.888, "1. Approach to Validate Train/Test Data and Split", fontsize=11.5, fontweight="bold", color="#064A56")
        bullets = [
            "• Forward-in-time split (no random k-fold): train_test.csv spans Jan 1 – Oct 31, 2025 (48,000 loads) and validation.csv spans Nov 1 – Dec 31, 2025 (12,000 loads). Temporal splitting avoids future-regime leakage and exposes quote_signal instability.",
            "• Expanding-window CV + 2-month holdout: Evaluated on Jul, Aug, Sep, Oct expanding folds and a primary Sep–Oct holdout (Jan–Aug train, Sep–Oct test) matching the 2-month Nov–Dec forecast horizon.",
            "• Cold-start unseen-city & segment validation: 8 cities are held out completely from Jan–Aug training and evaluated separately for origin-unseen, destination-unseen, both-unseen, and haul-length segments.",
        ]
        y = 0.865
        for b in bullets:
            wrapped = textwrap.fill(b, width=98, subsequent_indent="  ")
            n_lines = wrapped.count("\n") + 1
            fig1.text(0.07, y, wrapped, fontsize=8.5, color="#223136", va="top")
            y -= 0.0155 * n_lines + 0.008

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
                f"{int(r['n_obs_clean']):,} / {int(r['n_obs_all']):,}",
                f"${r['mae_clean']:.2f}",
                f"${r['rmse_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
                f"{r['r2_clean']:.4f}",
                f"${r['mae_all']:.2f}",
            ])
        val_s = summary["validation_summary"]
        fold_rows.append([
            "Nov–Dec (Unlabeled)",
            "Final test forecast",
            f"{val_s['rows']:,}",
            "—",
            "—",
            "—",
            "—",
            f"Med ${val_s['median']:.2f}",
        ])
        ax_f = fig1.add_axes([0.06, 0.485, 0.88, 0.175])
        _style_table(
            ax_f,
            fold_rows,
            ["Hybrid Fold", "Purpose", "n (Clean / All)", "MAE (Clean)", "RMSE (Clean)", "MAPE (Clean)", "R2 (Clean)", "MAE (All)"],
            [0.15, 0.175, 0.14, 0.105, 0.115, 0.115, 0.10, 0.10],
            font_size=7.3,
            row_scale=1.42,
        )

        fig1.text(0.06, 0.440, "2. Fixed December 2025 Prediction Chart (score.py)", fontsize=11.5, fontweight="bold", color="#064A56")
        ax_dec = fig1.add_axes([0.05, 0.10, 0.90, 0.315])
        ax_dec.imshow(mpimg.imread(root / "scorer_results" / "candidate_december.png"))
        ax_dec.axis("off")

        dec_s = summary["december_summary"]
        fig1.text(
            0.06,
            0.072,
            f"Generated by score.py from data/december_chart_inputs.csv (31 daily predictions: min ${dec_s['min']:.2f}, "
            f"median ${dec_s['median']:.2f}, max ${dec_s['max']:.2f}).",
            fontsize=8.4,
            color="#455A60",
            va="top",
        )
        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = _new_page()
        _add_header(
            fig2,
            "Baselines, Feature Ablation, Geo Analysis & Data-Quality Audit",
            "Experimental evidence backing feature engineering, spatial generalization, and cleaning choices",
        )

        fig2.text(0.06, 0.888, "3. Baseline & Model Comparison (Sep–Oct Holdout, n = 9,379 clean / 9,523 all)", fontsize=10.8, fontweight="bold", color="#064A56")
        base_rows = []
        for _, r in cv_df[cv_df["fold"] == "Sep-Oct Holdout"].iterrows():
            base_rows.append([
                r["model"],
                f"${r['mae_all']:.2f}",
                f"${r['rmse_all']:.2f}",
                f"${r['mae_clean']:.2f}",
                f"${r['rmse_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
                f"{r['r2_clean']:.4f}",
            ])
        ax_b = fig2.add_axes([0.06, 0.720, 0.88, 0.155])
        _style_table(
            ax_b,
            base_rows,
            ["Model", "MAE (All)", "RMSE (All)", "MAE (Clean)", "RMSE (Clean)", "MAPE (Clean)", "R2 (Clean)"],
            [0.16, 0.13, 0.13, 0.14, 0.14, 0.15, 0.15],
            font_size=7.9,
            row_scale=1.40,
        )

        fig2.text(0.06, 0.690, "4. Feature Ablation Study (Sep–Oct Holdout)", fontsize=10.8, fontweight="bold", color="#064A56")
        abl_rows = []
        for _, r in abl_df.iterrows():
            abl_rows.append([
                r["experiment"],
                str(int(r["n_features"])),
                f"${r['mae_clean']:.2f}",
                f"${r['rmse_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
                f"{r['r2_clean']:.4f}",
            ])
        ax_a = fig2.add_axes([0.06, 0.525, 0.88, 0.155])
        _style_table(
            ax_a,
            abl_rows,
            ["Experiment", "Features", "MAE (Clean)", "RMSE (Clean)", "MAPE (Clean)", "R2 (Clean)"],
            [0.44, 0.10, 0.12, 0.12, 0.11, 0.11],
            font_size=7.8,
            row_scale=1.40,
        )

        fig2.text(0.06, 0.495, "5. Geographical Cold-Start & Haul-Length Segment Error Analysis (Sep–Oct)", fontsize=10.8, fontweight="bold", color="#064A56")
        cs = summary["cold_start"]
        seg_defs = [
            ("Seen Origin & Dest", "seen_clean"),
            ("Origin Only Unseen", "origin_only_unseen"),
            ("Dest Only Unseen", "dest_only_unseen"),
            ("Both Origin & Dest Unseen", "both_unseen"),
            ("Short Haul (<= 500 mi)", "short_haul_le_500"),
            ("Mid Haul (500–1500 mi)", "mid_haul_500_1500"),
            ("Long Haul (> 1500 mi)", "long_haul_gt_1500"),
        ]
        seg_rows = []
        for label, key in seg_defs:
            m = cs[key]
            seg_rows.append([label, f"{m['n_obs']:,}", f"${m['mae']:.2f}", f"${m['rmse']:.2f}", f"{m['mape']:.2f}%", f"{m['r2']:.4f}"])
        ax_s = fig2.add_axes([0.06, 0.285, 0.88, 0.198])
        _style_table(
            ax_s,
            seg_rows,
            ["Evaluation Segment", "n (Clean)", "MAE", "RMSE", "MAPE", "R2"],
            [0.34, 0.12, 0.13, 0.13, 0.14, 0.14],
            font_size=7.8,
            row_scale=1.35,
        )

        fig2.text(0.06, 0.255, "6. Data-Quality Audit & Applied Treatments", fontsize=10.8, fontweight="bold", color="#064A56")
        dq = summary["data_quality"]
        dq_rows = [
            ["Negative weights", f"Train: {dq['neg_weight_train']} ({dq['neg_weight_train_pct']:.2f}%) | Val: {dq['neg_weight_val']} ({dq['neg_weight_val_pct']:.2f}%)", "abs(weight) + sign indicator"],
            ["Missing weights", f"Train: {dq['miss_weight_train']} ({dq['miss_weight_train_pct']:.2f}%) | Val: {dq['miss_weight_val']} ({dq['miss_weight_val_pct']:.2f}%)", "Train median + missing indicator"],
            ["Missing market_index", f"Train: {dq['miss_mkt_train']} ({dq['miss_mkt_train_pct']:.2f}%) | Val: {dq['miss_mkt_val']} ({dq['miss_mkt_val_pct']:.2f}%)", "Same-date median (100% imputed)"],
            ["quote_signal instability", f"Monthly corr range: {dq['quote_signal_corr_min']:+.2f} to {dq['quote_signal_corr_max']:+.2f}; flat in Nov–Dec", "Excluded from model inputs"],
            ["Label outliers", f"Train: {dq['label_outliers_train']} ({dq['label_outliers_train_pct']:.2f}%) outside [0.70x, 1.40x]", "Filtered on train folds only"],
            ["Unseen cities", f"{dq['train_cities']} train vs. {dq['val_cities']} val ({len(dq['unseen_cities'])} unseen)", "Continuous lat/lon + 8 US RBFs"],
        ]
        ax_dq = fig2.add_axes([0.06, 0.055, 0.88, 0.188])
        _style_table(
            ax_dq,
            dq_rows,
            ["Data Issue", "Observed Scope", "Treatment"],
            [0.24, 0.44, 0.32],
            font_size=7.6,
            row_scale=1.36,
        )
        pdf.savefig(fig2)
        plt.close(fig2)

        fig3 = _new_page()
        _add_header(
            fig3,
            "Prediction Diagnostics & Feature Importance (Sep–Oct Holdout)",
            "Checking calibration, error distribution, heteroscedasticity, and Stage-2 GBDT split gains",
        )
        ax_diag = fig3.add_axes([0.05, 0.18, 0.90, 0.69])
        ax_diag.imshow(mpimg.imread(reports_dir / "holdout_diagnostics.png"))
        ax_diag.axis("off")

        note = textwrap.fill(
            "Diagnostics confirm tight diagonal calibration (Actual vs. Predicted, R2 = 0.9984), a zero-centered residual histogram, "
            "symmetric error spread across predicted rate levels (Residual vs. Predicted, scale proportional to distance), and strong "
            "residual split importance from distance/equipment interactions, market_index, weight, and calendar/quarter-end terms.",
            width=100,
        )
        fig3.text(0.06, 0.135, note, fontsize=8.8, color="#223136", va="top")
        pdf.savefig(fig3)
        plt.close(fig3)

    print(f"Created PDF report: {pdf_path}")
    try:
        shutil.copy2(pdf_path, root_pdf)
        print(f"Updated root PDF report: {root_pdf}")
    except PermissionError:
        print(f"Note: {root_pdf} is open in another app; latest report saved at {pdf_path}")


if __name__ == "__main__":
    build_pdf(Path(__file__).resolve().parent.parent)
