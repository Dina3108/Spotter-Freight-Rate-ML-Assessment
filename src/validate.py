from pathlib import Path
import numpy as np
import pandas as pd

from features import build_city_coords, build_daily_market, build_features, fit_train_stats, load_datasets
from models import HybridRateModel, NumpyHistGBDT, RobustRidgeRegressor


def compute_metrics(y_true, y_pred):
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def _inlier_mask_from_pilot(x, y_rpm):
    pilot = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=10)
    pilot.fit(x, y_rpm)
    ratio = y_rpm / np.maximum(pilot.predict(x), 0.1)
    return (ratio >= 0.70) & (ratio <= 1.40)


def run_temporal_benchmark(train_df, include_trend=True):
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    folds = [
        ("2025-07-01", "2025-08-01", "Jul"),
        ("2025-08-01", "2025-09-01", "Aug"),
        ("2025-09-01", "2025-10-01", "Sep"),
        ("2025-10-01", "2025-11-01", "Oct"),
        ("2025-09-01", "2025-11-01", "Sep-Oct Holdout"),
    ]

    gbdt_cfg = {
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

    records = []
    for start, end, label in folds:
        tr_sub = df[df["date_dt"] < start].copy()
        va_sub = df[(df["date_dt"] >= start) & (df["date_dt"] < end)].copy()

        coords = build_city_coords([tr_sub, va_sub])
        mkt = build_daily_market([tr_sub, va_sub])
        stats = fit_train_stats(tr_sub)

        x_tr_r = build_features(tr_sub, coords, mkt, stats, include_trend=include_trend)
        x_va_r = build_features(va_sub, coords, mkt, stats, include_trend=include_trend)

        x_tr_t = build_features(tr_sub, coords, mkt, stats, include_trend=False)
        x_va_t = build_features(va_sub, coords, mkt, stats, include_trend=False)

        y_tr_rpm = tr_sub["rpm"].to_numpy()
        y_va_rate = va_sub["posted_rate"].to_numpy()
        d_va = va_sub["distance"].to_numpy()

        inlier_tr = _inlier_mask_from_pilot(x_tr_r, y_tr_rpm)
        inlier_va = _inlier_mask_from_pilot(x_va_r, va_sub["rpm"].to_numpy())

        ridge = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=15)
        ridge.fit(x_tr_r[inlier_tr], y_tr_rpm[inlier_tr])
        pred_ridge = np.maximum(ridge.predict(x_va_r), 0.5) * d_va

        gbdt = NumpyHistGBDT(**gbdt_cfg)
        gbdt.fit(x_tr_t[inlier_tr], y_tr_rpm[inlier_tr])
        pred_gbdt = np.maximum(gbdt.predict(x_va_t), 0.5) * d_va

        hybrid = HybridRateModel(ridge_alpha=15.0, gbdt_params=gbdt_cfg)
        hybrid.fit(x_tr_r, x_tr_t, y_tr_rpm)
        pred_hybrid = hybrid.predict(x_va_r, x_va_t) * d_va

        for model_name, pred in [("Ridge", pred_ridge), ("HistGBDT", pred_gbdt), ("Hybrid", pred_hybrid)]:
            m_all = compute_metrics(y_va_rate, pred)
            m_clean = compute_metrics(y_va_rate[inlier_va], pred[inlier_va])
            records.append(
                {
                    "fold": label,
                    "trend": include_trend,
                    "model": model_name,
                    "mae_all": m_all["mae"],
                    "rmse_all": m_all["rmse"],
                    "r2_all": m_all["r2"],
                    "mae_clean": m_clean["mae"],
                    "rmse_clean": m_clean["rmse"],
                    "mape_clean": m_clean["mape"],
                    "r2_clean": m_clean["r2"],
                }
            )
    return pd.DataFrame(records)


def run_cold_start_stress_test(train_df, include_trend=True):
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    rng = np.random.default_rng(7)
    all_cities = sorted(df["pickup"].unique())
    unseen_cities = set(rng.choice(all_cities, size=8, replace=False))

    tr_sub = df[
        (df["date_dt"] < "2025-09-01")
        & (~df["pickup"].isin(unseen_cities))
        & (~df["delivery"].isin(unseen_cities))
    ].copy()
    va_sub = df[df["date_dt"] >= "2025-09-01"].copy()
    va_unseen = va_sub["pickup"].isin(unseen_cities) | va_sub["delivery"].isin(unseen_cities)

    coords = build_city_coords([tr_sub, va_sub])
    mkt = build_daily_market([tr_sub, va_sub])
    stats = fit_train_stats(tr_sub)

    x_tr_r = build_features(tr_sub, coords, mkt, stats, include_trend=include_trend)
    x_va_r = build_features(va_sub, coords, mkt, stats, include_trend=include_trend)
    x_tr_t = build_features(tr_sub, coords, mkt, stats, include_trend=False)
    x_va_t = build_features(va_sub, coords, mkt, stats, include_trend=False)

    gbdt_cfg = {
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

    hybrid = HybridRateModel(ridge_alpha=15.0, gbdt_params=gbdt_cfg)
    hybrid.fit(x_tr_r, x_tr_t, tr_sub["rpm"].to_numpy())
    pred_rate = hybrid.predict(x_va_r, x_va_t) * va_sub["distance"].to_numpy()

    inlier_va = _inlier_mask_from_pilot(x_va_r, va_sub["rpm"].to_numpy())
    y_rate = va_sub["posted_rate"].to_numpy()
    seen_mask = (~va_unseen.to_numpy()) & inlier_va
    unseen_mask = va_unseen.to_numpy() & inlier_va

    return {
        "unseen_cities": sorted(unseen_cities),
        "seen_clean": compute_metrics(y_rate[seen_mask], pred_rate[seen_mask]),
        "unseen_clean": compute_metrics(y_rate[unseen_mask], pred_rate[unseen_mask]),
    }


def main():
    base_dir = Path(__file__).resolve().parent.parent
    train_df, _, _, _ = load_datasets(base_dir)

    print("=== Temporal CV (include_trend=True) ===")
    res_t = run_temporal_benchmark(train_df, include_trend=True)
    print(res_t.to_string(index=False))

    print("\n=== Temporal CV (include_trend=False) ===")
    res_nt = run_temporal_benchmark(train_df, include_trend=False)
    print(res_nt.to_string(index=False))

    print("\n=== Cold-Start Unseen Cities Stress Test (Sep-Oct) ===")
    cs = run_cold_start_stress_test(train_df, include_trend=True)
    print("Held-out cities:", cs["unseen_cities"])
    print("Seen lanes (clean):", cs["seen_clean"])
    print("Unseen-city lanes (clean):", cs["unseen_clean"])


if __name__ == "__main__":
    main()
