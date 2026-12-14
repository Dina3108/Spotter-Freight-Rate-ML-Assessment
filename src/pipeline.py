import argparse
from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import build_city_coords, build_daily_market, build_features, fit_train_stats, load_datasets
from models import HybridRateModel, RobustRidgeRegressor
from validate import compute_metrics, run_cold_start_stress_test, run_temporal_benchmark


GBDT_CONFIG = {
    "n_estimators": 140,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_samples_leaf": 45,
    "l2_reg": 25.0,
    "max_bins": 64,
    "huber_delta": 0.18,
    "col_subsample": 0.75,
    "row_subsample": 0.85,
    "seed": 42,
}


def save_validation_charts(train_df, model, coords, mkt, stats, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    tr_sub = df[df["date_dt"] < "2025-09-01"].copy()
    va_sub = df[df["date_dt"] >= "2025-09-01"].copy()

    tr_stats = fit_train_stats(tr_sub)
    x_tr_r = build_features(tr_sub, coords, mkt, tr_stats, include_trend=True)
    x_tr_t = build_features(tr_sub, coords, mkt, tr_stats, include_trend=False)
    x_va_r = build_features(va_sub, coords, mkt, tr_stats, include_trend=True)
    x_va_t = build_features(va_sub, coords, mkt, tr_stats, include_trend=False)

    holdout_model = HybridRateModel(ridge_alpha=15.0, gbdt_params=GBDT_CONFIG)
    holdout_model.fit(x_tr_r, x_tr_t, tr_sub["rpm"].to_numpy())
    pred_va = holdout_model.predict(x_va_r, x_va_t) * va_sub["distance"].to_numpy()

    pilot = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=10)
    pilot.fit(x_va_r, va_sub["rpm"].to_numpy())
    ratio = va_sub["rpm"].to_numpy() / np.maximum(pilot.predict(x_va_r), 0.1)
    inlier = (ratio >= 0.70) & (ratio <= 1.40)

    y_va = va_sub["posted_rate"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180)
    axes[0].scatter(y_va[inlier], pred_va[inlier], s=6, alpha=0.25, color="#064A56")
    lims = [0, max(float(y_va[inlier].max()), float(pred_va[inlier].max())) * 1.03]
    axes[0].plot(lims, lims, "--", color="#B83A2D", linewidth=1.4)
    axes[0].set_title("Sep-Oct Holdout: Predicted vs Actual Rate", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Actual Posted Rate ($)")
    axes[0].set_ylabel("Predicted Rate ($)")
    axes[0].grid(alpha=0.25)

    res = pred_va[inlier] - y_va[inlier]
    axes[1].hist(res, bins=60, color="#1F7A8C", edgecolor="white", linewidth=0.4)
    axes[1].axvline(0.0, color="#B83A2D", linestyle="--", linewidth=1.3)
    axes[1].set_title("Sep-Oct Holdout: Residual Distribution", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Prediction Error ($)")
    axes[1].set_ylabel("Load Count")
    axes[1].grid(alpha=0.25)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "holdout_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    daily_va = va_sub.assign(pred=pred_va, clean=inlier)
    daily_va = daily_va[daily_va["clean"]].groupby("date_dt")[["posted_rate", "pred"]].mean()

    fig, ax = plt.subplots(figsize=(11.0, 4.2), dpi=180)
    ax.plot(daily_va.index, daily_va["posted_rate"], label="Actual Daily Mean", color="#1D3557", linewidth=2.0)
    ax.plot(daily_va.index, daily_va["pred"], label="Predicted Daily Mean", color="#E76F51", linewidth=2.0, linestyle="--")
    ax.set_title("Sep-Oct Holdout: Daily Mean Rate Tracking (Including Q3 End Surge)", loc="left", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Mean Rate ($)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "daily_tracking.png", bbox_inches="tight")
    plt.close(fig)

    metrics = compute_metrics(y_va[inlier], pred_va[inlier])
    return metrics


def run_pipeline(base_dir, skip_cv=False):
    root = Path(base_dir)
    train_df, val_df, template_df, dec_df = load_datasets(root)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    if not skip_cv:
        cv_df = run_temporal_benchmark(train_df, include_trend=True)
        cv_df.to_csv(reports_dir / "temporal_cv_metrics.csv", index=False)
        cs = run_cold_start_stress_test(train_df, include_trend=True)
        summary["cold_start"] = cs
        summary["holdout_cv"] = cv_df[cv_df["fold"] == "Sep-Oct Holdout"].to_dict(orient="records")

    coords = build_city_coords([train_df, val_df])
    mkt = build_daily_market([train_df, val_df])
    stats = fit_train_stats(train_df)

    x_train_r = build_features(train_df, coords, mkt, stats, include_trend=True)
    x_train_t = build_features(train_df, coords, mkt, stats, include_trend=False)
    y_train_rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy()

    model = HybridRateModel(ridge_alpha=15.0, gbdt_params=GBDT_CONFIG)
    model.fit(x_train_r, x_train_t, y_train_rpm)

    diag_metrics = save_validation_charts(train_df, model, coords, mkt, stats, reports_dir)
    summary["sep_oct_clean_diagnostics"] = diag_metrics

    x_val_r = build_features(val_df, coords, mkt, stats, include_trend=True)
    x_val_t = build_features(val_df, coords, mkt, stats, include_trend=False)
    val_pred_rate = model.predict(x_val_r, x_val_t) * val_df["distance"].to_numpy()

    val_pred_map = pd.Series(val_pred_rate, index=val_df["load_id"].astype(str))
    sub = template_df[["load_id"]].copy()
    sub["predicted_rate"] = sub["load_id"].astype(str).map(val_pred_map).round(2)
    sub.to_csv(root / "validation_predictions.csv", index=False)

    x_dec_r = build_features(dec_df, coords, mkt, stats, include_trend=True)
    x_dec_t = build_features(dec_df, coords, mkt, stats, include_trend=False)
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
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.base_dir, skip_cv=args.skip_cv)


if __name__ == "__main__":
    main()
