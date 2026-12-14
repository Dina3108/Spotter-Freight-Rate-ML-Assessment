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


def build_pdf(base_dir):
    root = Path(base_dir)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((reports_dir / "run_summary.json").read_text(encoding="utf-8"))
    cv_df = pd.read_csv(reports_dir / "temporal_cv_metrics.csv")

    pdf_path = reports_dir / "Freight_Rate_Assessment_Report.pdf"
    root_pdf = root / "Freight_Rate_Assessment_Report.pdf"

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
        fig.patch.set_facecolor("white")

        fig.text(0.06, 0.948, "Spotter Freight Rate Prediction — Assessment Report", fontsize=15.5, fontweight="bold", color="#064A56")
        fig.text(0.06, 0.925, "Train/Test Validation & Split Approach | Fixed December 2025 Forecast Chart", fontsize=9.3, color="#455A60")
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.914, 0.914], color="#D0DCE0", linewidth=1.0, transform=fig.transFigure))

        fig.text(0.06, 0.885, "1. Approach to Validate Train/Test Data and Split", fontsize=11.8, fontweight="bold", color="#064A56")

        bullets = [
            "• Forward-in-time split (no random k-fold): train_test.csv spans Jan 1 – Oct 31, 2025 (48,000 loads) while validation.csv spans Nov 1 – Dec 31, 2025 (12,000 loads). Random splitting leaks future market regimes and hides temporal signal drift, so all validation strictly respects time order.",
            "• 2-month future holdout + expanding-window CV: Models are benchmarked on expanding monthly folds (Jul, Aug, Sep, Oct) and a primary Sep–Oct holdout (Jan–Aug train, Sep–Oct test) that matches the exact 2-month forecast horizon of Nov–Dec.",
            "• Cold-start unseen-city validation: validation.csv introduces 8 cities absent from training. We run a cold-start stress test removing 8 cities from Jan–Aug training and evaluating Sep–Oct separately on seen vs. unseen-city lanes to verify geographic generalization.",
            "• Leak-free cleaning & outlier handling: Training-only statistics (median weight, pilot Huber outlier filter removing ~1.4% corrupted labels) are fit exclusively inside each training fold, while validation metrics are tracked on both all loads and clean loads.",
        ]

        y = 0.860
        for b in bullets:
            wrapped = textwrap.fill(b, width=98, subsequent_indent="  ")
            n_lines = wrapped.count("\n") + 1
            fig.text(0.07, y, wrapped, fontsize=8.8, color="#223136", va="top")
            y -= 0.016 * n_lines + 0.010

        holdout_rows = cv_df[cv_df["fold"] == "Sep-Oct Holdout"][
            ["model", "mae_all", "rmse_all", "mae_clean", "rmse_clean", "mape_clean", "r2_clean"]
        ]
        ax_tbl = fig.add_axes([0.06, 0.485, 0.88, 0.115])
        ax_tbl.axis("off")
        cell_text = []
        for _, r in holdout_rows.iterrows():
            cell_text.append([
                r["model"],
                f"${r['mae_all']:.2f}",
                f"${r['rmse_all']:.2f}",
                f"${r['mae_clean']:.2f}",
                f"${r['rmse_clean']:.2f}",
                f"{r['mape_clean']:.2f}%",
                f"{r['r2_clean']:.4f}",
            ])
        tbl = ax_tbl.table(
            cellText=cell_text,
            colLabels=["Model (Sep–Oct)", "MAE (All)", "RMSE (All)", "MAE (Clean)", "RMSE (Clean)", "MAPE (Clean)", "R2 (Clean)"],
            colWidths=[0.16, 0.13, 0.13, 0.14, 0.14, 0.15, 0.15],
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.3)
        tbl.scale(1.0, 1.5)
        for (row, _), cell in tbl.get_celld().items():
            if row == 0:
                cell.set_facecolor("#064A56")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#F6F9FA" if row % 2 else "white")

        cs = summary["cold_start"]
        cs_line = textwrap.fill(
            f"Cold-Start Stress Test (8 unseen cities in Sep–Oct): Seen-city clean MAE = ${cs['seen_clean']['mae']:.2f} "
            f"(MAPE {cs['seen_clean']['mape']:.2f}%) | Unseen-city clean MAE = ${cs['unseen_clean']['mae']:.2f} "
            f"(MAPE {cs['unseen_clean']['mape']:.2f}%).",
            width=98,
        )
        fig.text(0.06, 0.460, cs_line, fontsize=8.5, fontweight="bold", color="#064A56", va="top")

        fig.text(0.06, 0.405, "2. Fixed December 2025 Prediction Chart (score.py)", fontsize=11.8, fontweight="bold", color="#064A56")
        ax_dec = fig.add_axes([0.05, 0.085, 0.90, 0.30])
        ax_dec.imshow(mpimg.imread(root / "scorer_results" / "candidate_december.png"))
        ax_dec.axis("off")

        dec_s = summary["december_summary"]
        fig.text(
            0.06,
            0.062,
            f"Generated by score.py from data/december_chart_inputs.csv (31 daily predictions: min ${dec_s['min']:.2f}, "
            f"median ${dec_s['median']:.2f}, max ${dec_s['max']:.2f}).",
            fontsize=8.5,
            color="#455A60",
            va="top",
        )

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Created PDF report: {pdf_path}")
    try:
        shutil.copy2(pdf_path, root_pdf)
        print(f"Updated root PDF report: {root_pdf}")
    except PermissionError:
        print(f"Note: {root_pdf} is open in another app; latest report saved at {pdf_path}")


if __name__ == "__main__":
    build_pdf(Path(__file__).resolve().parent.parent)
