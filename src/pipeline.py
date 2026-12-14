import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import build_city_coords, build_daily_market, build_features, fit_train_stats, load_datasets
from models import HybridRateModel
from validate import (
    DEFAULT_GBDT_CFG,
    _independent_clean_eval_mask,
    compute_data_quality_summary,
    compute_hybrid_permutation_importance,
    compute_metrics,
    run_cold_start_stress_test,
    run_feature_ablation,
    run_outlier_sensitivity,
    run_temporal_benchmark,
    select_model_by_rolling_cv,
)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_validation_charts(train_df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    tr_sub = df[df["date_dt"] < "2025-09-01"].copy()
    va_sub = df[df["date_dt"] >= "2025-09-01"].copy()

    coords = build_city_coords([tr_sub])
    mkt = build_daily_market([tr_sub])
    tr_stats = fit_train_stats(tr_sub)

    x_tr_r = build_features(tr_sub, coords, mkt, tr_stats, include_trend=True)
    x_tr_t = build_features(tr_sub, coords, mkt, tr_stats, include_trend=False)
    x_va_r = build_features(va_sub, coords, mkt, tr_stats, include_trend=True)
    x_va_t = build_features(va_sub, coords, mkt, tr_stats, include_trend=False)

    holdout_model = HybridRateModel(ridge_alpha=15.0, gbdt_params=DEFAULT_GBDT_CFG)
    holdout_model.fit(x_tr_r, x_tr_t, tr_sub["rpm"].to_numpy())
    dist_va = va_sub["distance"].to_numpy()
    pred_va = holdout_model.predict(x_va_r, x_va_t) * dist_va

    inlier = _independent_clean_eval_mask(va_sub["rpm"].to_numpy())
    y_va = va_sub["posted_rate"].to_numpy()
    res = y_va[inlier] - pred_va[inlier]

    perm_df = compute_hybrid_permutation_importance(holdout_model, x_va_r, x_va_t, y_va, dist_va, inlier)
    perm_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=180)

    axes[0, 0].scatter(y_va[inlier], pred_va[inlier], s=6, alpha=0.25, color="#064A56")
    lims = [0, max(float(y_va[inlier].max()), float(pred_va[inlier].max())) * 1.03]
    axes[0, 0].plot(lims, lims, "--", color="#B83A2D", linewidth=1.4)
    axes[0, 0].set_title("Sep-Oct Holdout: Actual vs. Predicted Rate", loc="left", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xlabel("Actual Posted Rate ($)")
    axes[0, 0].set_ylabel("Predicted Rate ($)")
    axes[0, 0].grid(alpha=0.25)

    res_plot = res[np.abs(res) <= 450.0]
    axes[0, 1].hist(res_plot, bins=60, color="#1F7A8C", edgecolor="white", linewidth=0.4)
    axes[0, 1].axvline(0.0, color="#B83A2D", linestyle="--", linewidth=1.3)
    axes[0, 1].set_title("Sep-Oct Holdout: Residual Distribution", loc="left", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xlabel("Residual (Actual - Predicted, $)")
    axes[0, 1].set_ylabel("Load Count")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].scatter(pred_va[inlier], res, s=6, alpha=0.22, color="#2A9D8F")
    axes[1, 0].axhline(0.0, color="#B83A2D", linestyle="--", linewidth=1.3)
    axes[1, 0].set_ylim(-450.0, 450.0)
    axes[1, 0].set_title("Sep-Oct Holdout: Residual vs. Predicted Rate", loc="left", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xlabel("Predicted Rate ($)")
    axes[1, 0].set_ylabel("Residual (Actual - Predicted, $)")
    axes[1, 0].grid(alpha=0.25)

    p_plot = perm_df.iloc[::-1]
    axes[1, 1].barh(p_plot["feature_group"], p_plot["mae_increase"], color="#064A56", height=0.62)
    axes[1, 1].set_title("Complete Hybrid Model: Permutation Importance", loc="left", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("Clean MAE Increase When Permuted ($)")
    axes[1, 1].grid(axis="x", alpha=0.25)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "holdout_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    daily_va = va_sub.assign(pred=pred_va, clean=inlier)
    daily_va = daily_va[daily_va["clean"]].groupby("date_dt")[["posted_rate", "pred"]].mean()

    fig, ax = plt.subplots(figsize=(11.0, 4.0), dpi=180)
    ax.plot(daily_va.index, daily_va["posted_rate"], label="Actual Daily Mean", color="#1D3557", linewidth=2.0)
    ax.plot(daily_va.index, daily_va["pred"], label="Predicted Daily Mean", color="#E76F51", linewidth=2.0, linestyle="--")
    ax.set_title("Sep-Oct Holdout: Daily Mean Rate Tracking (Including Q3 End Surge)", loc="left", fontsize=11.0, fontweight="bold")
    ax.set_ylabel("Mean Rate ($)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "daily_tracking.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "all": compute_metrics(y_va, pred_va),
        "clean": compute_metrics(y_va[inlier], pred_va[inlier]),
        "permutation_importance": perm_df.to_dict(orient="records"),
    }


def run_pipeline(base_dir, skip_cv=False):
    root = Path(base_dir)
    train_df, val_df, template_df, dec_df = load_datasets(root)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = reports_dir / "run_summary.json"
    if skip_cv and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cv_artifact_source"] = "preserved_committed_full_cv"
    else:
        summary = {"cv_artifact_source": "fresh_full_cv_run"}
    summary["data_quality"] = compute_data_quality_summary(train_df, val_df)

    if not skip_cv:
        cv_df = run_temporal_benchmark(train_df, include_trend=True)
        cv_df.to_csv(reports_dir / "temporal_cv_metrics.csv", index=False)

        rolling_sel = select_model_by_rolling_cv(cv_df)
        summary["rolling_model_selection"] = rolling_sel

        out_df, ratio_qs = run_outlier_sensitivity(train_df)
        out_df.to_csv(reports_dir / "outlier_sensitivity.csv", index=False)
        summary["outlier_sensitivity"] = out_df.to_dict(orient="records")
        summary["pilot_ratio_quantiles"] = ratio_qs

        abl_df = run_feature_ablation(train_df)
        abl_df.to_csv(reports_dir / "ablation_metrics.csv", index=False)

        cs = run_cold_start_stress_test(train_df, include_trend=True)
        summary["cold_start"] = cs
        summary["holdout_cv"] = cv_df[cv_df["fold"] == "Sep-Oct Holdout"].to_dict(orient="records")
        summary["ablation"] = abl_df.to_dict(orient="records")

    diag_res = save_validation_charts(train_df, reports_dir)
    summary["sep_oct_diagnostics"] = diag_res

    train_coords = build_city_coords([train_df])
    train_mkt = build_daily_market([train_df])
    stats = fit_train_stats(train_df)

    x_train_r = build_features(train_df, train_coords, train_mkt, stats, include_trend=True)
    x_train_t = build_features(train_df, train_coords, train_mkt, stats, include_trend=False)
    y_train_rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy()

    model = HybridRateModel(ridge_alpha=15.0, gbdt_params=DEFAULT_GBDT_CFG)
    model.fit(x_train_r, x_train_t, y_train_rpm)

    inference_coords = build_city_coords([train_df, val_df])
    inference_mkt = build_daily_market([train_df, val_df])

    x_val_r = build_features(val_df, inference_coords, inference_mkt, stats, include_trend=True)
    x_val_t = build_features(val_df, inference_coords, inference_mkt, stats, include_trend=False)
    val_pred_rate = model.predict(x_val_r, x_val_t) * val_df["distance"].to_numpy()

    val_pred_map = pd.Series(val_pred_rate, index=val_df["load_id"].astype(str))
    sub = template_df[["load_id"]].copy()
    sub["predicted_rate"] = sub["load_id"].astype(str).map(val_pred_map).round(2)
    sub.to_csv(root / "validation_predictions.csv", index=False)

    x_dec_r = build_features(dec_df, train_coords, inference_mkt, stats, include_trend=True)
    x_dec_t = build_features(dec_df, train_coords, inference_mkt, stats, include_trend=False)
    dec_pred_rate = model.predict(x_dec_r, x_dec_t) * dec_df["distance"].to_numpy()

    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = np.round(dec_pred_rate, 2)
    dec_out.to_csv(root / "data" / "december_chart_inputs.csv", index=False)

    summary["validation_summary"] = {
        "rows": int(len(sub)),
        "min": float(sub["predicted_rate"].min()),
        "median": float(sub["predicted_rate"].median()),
        "max": float(sub["predicted_rate"].max()),
    }
    summary["december_summary"] = {
        "rows": int(len(dec_out)),
        "min": float(dec_out["predicted_rate"].min()),
        "median": float(dec_out["predicted_rate"].median()),
        "max": float(dec_out["predicted_rate"].max()),
    }

    (reports_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_mode": "skip_cv_fresh_train_and_inference" if skip_cv else "full_cv_train_and_inference",
        "python_version": sys.version.split()[0],
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": plt.matplotlib.__version__,
        },
        "random_seeds": {
            "gbdt_seed": DEFAULT_GBDT_CFG["seed"],
            "cold_start_seeds": [7, 21, 42, 100, 2026],
            "permutation_importance_seed": 42,
        },
        "model_config": {
            "model_class": "HybridRateModel",
            "ridge_alpha": 15.0,
            "ridge_huber_delta": 0.18,
            "ridge_n_iters": 15,
            "outlier_bounds": [0.70, 1.40],
            "eval_clean_rpm_bounds": [1.15, 4.10],
            "gbdt_params": DEFAULT_GBDT_CFG,
        },
        "dataset_sha256": {
            "data/train_test.csv": _sha256_file(root / "data" / "train_test.csv"),
            "data/validation.csv": _sha256_file(root / "data" / "validation.csv"),
            "data/validation_predictions_template.csv": _sha256_file(root / "data" / "validation_predictions_template.csv"),
            "data/december_chart_inputs.csv": _sha256_file(root / "data" / "december_chart_inputs.csv"),
            "validation_predictions.csv": _sha256_file(root / "validation_predictions.csv"),
        },
    }
    (reports_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.base_dir, skip_cv=args.skip_cv)


if __name__ == "__main__":
    main()
