from pathlib import Path
import numpy as np
import pandas as pd

from features import build_city_coords, build_daily_market, build_features, fit_train_stats, load_datasets
from models import HybridRateModel, NumpyHistGBDT, RobustRidgeRegressor


BASE_COLS = ["dist", "is_reefer", "is_flatbed", "w_k", "mkt"]
TEMPORAL_COLS = [
    "dow_sin", "dow_cos", "is_weekend", "doy_sin1", "doy_cos1",
    "doy_sin2", "doy_cos2", "dom_frac", "eom_ramp", "q_end_ramp",
    "q_end_late", "days_elapsed",
]
SPATIAL_COLS = [
    "hav", "circuity", "plat_c", "plon_c", "dlat_c", "dlon_c",
    "plat_sq", "plon_sq", "plat_plon", "dlat_sq", "dlon_sq", "dlat_dlon",
    "p_rad", "d_rad", "delta_lat", "delta_lon", "abs_dlat", "abs_dlon",
    "bear_sin", "bear_cos",
] + [f"p_rbf_{i}" for i in range(8)] + [f"d_rbf_{i}" for i in range(8)]


DEFAULT_GBDT_CFG = {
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


def compute_metrics(y_true, y_pred):
    n_obs = int(len(y_true))
    if n_obs == 0:
        return {"n_obs": 0, "mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan}
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"n_obs": n_obs, "mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def _train_inlier_mask(x, y_rpm, bounds=(0.70, 1.40)):
    if bounds is None or bounds[0] is None:
        return np.ones(len(y_rpm), dtype=bool)
    pilot = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=10)
    pilot.fit(x, y_rpm)
    ratio = y_rpm / np.maximum(pilot.predict(x), 0.1)
    return (ratio >= bounds[0]) & (ratio <= bounds[1])


def _independent_clean_eval_mask(rpm_series):
    rpm = np.asarray(rpm_series, dtype=np.float64)
    return (rpm >= 1.15) & (rpm <= 4.10)


def compute_data_quality_summary(train_df, val_df):
    tr_rpm = train_df["posted_rate"] / train_df["distance"]
    tr_dt = pd.to_datetime(train_df["date"])
    clean_tr = train_df[tr_rpm.between(1.15, 4.10)].copy()
    clean_tr["rpm"] = clean_tr["posted_rate"] / clean_tr["distance"]
    clean_tr["m"] = tr_dt.loc[clean_tr.index].dt.month
    m_corrs = [float(clean_tr[clean_tr["m"] == m]["quote_signal"].corr(clean_tr[clean_tr["m"] == m]["rpm"])) for m in range(1, 11)]

    coords = build_city_coords([train_df])
    mkt = build_daily_market([train_df])
    stats = fit_train_stats(train_df)
    x_tr = build_features(train_df, coords, mkt, stats, include_trend=True)
    inliers = _train_inlier_mask(x_tr, tr_rpm.to_numpy())
    n_outliers = int((~inliers).sum())

    unseen_cities = sorted(set(val_df["pickup"]).union(set(val_df["delivery"])) - set(train_df["pickup"]).union(set(train_df["delivery"])))
    tr_cities = len(set(train_df["pickup"]).union(set(train_df["delivery"])))
    va_cities = len(set(val_df["pickup"]).union(set(val_df["delivery"])))

    return {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "neg_weight_train": int((train_df["weight"] <= 0).sum()),
        "neg_weight_train_pct": float((train_df["weight"] <= 0).mean() * 100.0),
        "neg_weight_val": int((val_df["weight"] <= 0).sum()),
        "neg_weight_val_pct": float((val_df["weight"] <= 0).mean() * 100.0),
        "miss_weight_train": int(train_df["weight"].isna().sum()),
        "miss_weight_train_pct": float(train_df["weight"].isna().mean() * 100.0),
        "miss_weight_val": int(val_df["weight"].isna().sum()),
        "miss_weight_val_pct": float(val_df["weight"].isna().mean() * 100.0),
        "miss_mkt_train": int(train_df["market_index"].isna().sum()),
        "miss_mkt_train_pct": float(train_df["market_index"].isna().mean() * 100.0),
        "miss_mkt_val": int(val_df["market_index"].isna().sum()),
        "miss_mkt_val_pct": float(val_df["market_index"].isna().mean() * 100.0),
        "quote_signal_corr_min": float(min(m_corrs)),
        "quote_signal_corr_max": float(max(m_corrs)),
        "label_outliers_train": n_outliers,
        "label_outliers_train_pct": float(n_outliers / len(train_df) * 100.0),
        "train_cities": tr_cities,
        "val_cities": va_cities,
        "unseen_cities": unseen_cities,
    }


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

    records = []
    for start, end, label in folds:
        tr_sub = df[df["date_dt"] < start].copy()
        va_sub = df[(df["date_dt"] >= start) & (df["date_dt"] < end)].copy()

        coords = build_city_coords([tr_sub])
        mkt = build_daily_market([tr_sub])
        stats = fit_train_stats(tr_sub)

        x_tr_r = build_features(tr_sub, coords, mkt, stats, include_trend=include_trend)
        x_va_r = build_features(va_sub, coords, mkt, stats, include_trend=include_trend)

        x_tr_t = build_features(tr_sub, coords, mkt, stats, include_trend=False)
        x_va_t = build_features(va_sub, coords, mkt, stats, include_trend=False)

        y_tr_rpm = tr_sub["rpm"].to_numpy()
        y_va_rate = va_sub["posted_rate"].to_numpy()
        d_va = va_sub["distance"].to_numpy()

        inlier_tr = _train_inlier_mask(x_tr_r, y_tr_rpm)
        clean_va = _independent_clean_eval_mask(va_sub["rpm"].to_numpy())

        median_rpm = float(np.median(y_tr_rpm[inlier_tr]))
        pred_median = np.full(len(va_sub), median_rpm) * d_va

        simple_lin = RobustRidgeRegressor(alpha=1e-6, huber_delta=100.0, n_iters=1)
        simple_lin.fit(x_tr_r[BASE_COLS][inlier_tr], y_tr_rpm[inlier_tr])
        pred_simple = np.maximum(simple_lin.predict(x_va_r[BASE_COLS]), 0.5) * d_va

        ridge = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=15)
        ridge.fit(x_tr_r[inlier_tr], y_tr_rpm[inlier_tr])
        pred_ridge = np.maximum(ridge.predict(x_va_r), 0.5) * d_va

        gbdt = NumpyHistGBDT(**DEFAULT_GBDT_CFG)
        gbdt.fit(x_tr_t[inlier_tr], y_tr_rpm[inlier_tr])
        pred_gbdt = np.maximum(gbdt.predict(x_va_t), 0.5) * d_va

        hybrid = HybridRateModel(ridge_alpha=15.0, gbdt_params=DEFAULT_GBDT_CFG)
        hybrid.fit(x_tr_r, x_tr_t, y_tr_rpm)
        pred_hybrid = hybrid.predict(x_va_r, x_va_t) * d_va

        model_preds = [
            ("MedianRPM", pred_median),
            ("SimpleLinear", pred_simple),
            ("Ridge", pred_ridge),
            ("HistGBDT", pred_gbdt),
            ("Hybrid", pred_hybrid),
        ]

        for model_name, pred in model_preds:
            m_all = compute_metrics(y_va_rate, pred)
            m_clean = compute_metrics(y_va_rate[clean_va], pred[clean_va])
            records.append(
                {
                    "fold": label,
                    "n_obs_all": m_all["n_obs"],
                    "n_obs_clean": m_clean["n_obs"],
                    "trend": include_trend,
                    "model": model_name,
                    "mae_all": m_all["mae"],
                    "rmse_all": m_all["rmse"],
                    "mape_all": m_all["mape"],
                    "r2_all": m_all["r2"],
                    "mae_clean": m_clean["mae"],
                    "rmse_clean": m_clean["rmse"],
                    "mape_clean": m_clean["mape"],
                    "r2_clean": m_clean["r2"],
                }
            )
    return pd.DataFrame(records)


def select_model_by_rolling_cv(cv_df):
    long_history_folds = ["Sep", "Oct", "Sep-Oct Holdout"]
    monthly = cv_df[cv_df["fold"].isin(["Jul", "Aug", "Sep", "Oct"])].copy()
    recent = cv_df[cv_df["fold"].isin(long_history_folds)].copy()

    cand_monthly = monthly[monthly["model"].isin(["Ridge", "HistGBDT", "Hybrid"])]
    cand_recent = recent[recent["model"].isin(["Ridge", "HistGBDT", "Hybrid"])]

    monthly_summary = (
        cand_monthly.groupby("model")[["mae_all", "rmse_all", "mae_clean", "rmse_clean"]]
        .mean()
        .sort_values("mae_all")
        .reset_index()
    )
    recent_summary = (
        cand_recent.groupby("model")[["mae_all", "rmse_all", "mae_clean", "rmse_clean"]]
        .mean()
        .sort_values("mae_all")
        .reset_index()
    )
    all_candidates = cv_df[cv_df["model"].isin(["Ridge", "HistGBDT", "Hybrid"])]
    winners = (
        all_candidates.loc[all_candidates.groupby("fold")["mae_all"].idxmin()][["fold", "model", "mae_all", "mae_clean"]]
        .to_dict(orient="records")
    )
    selected = str(recent_summary.iloc[0]["model"])
    return {
        "selection_criterion": "lowest mean MAE (All) across >=8-month-history folds (Sep, Oct, Sep-Oct Holdout)",
        "selected_model": selected,
        "long_history_means": recent_summary.to_dict(orient="records"),
        "all_4_monthly_means": monthly_summary.to_dict(orient="records"),
        "fold_winners": winners,
    }


def run_outlier_sensitivity(train_df):
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    tr_sub = df[df["date_dt"] < "2025-09-01"].copy()
    va_sub = df[df["date_dt"] >= "2025-09-01"].copy()

    coords = build_city_coords([tr_sub])
    mkt = build_daily_market([tr_sub])
    stats = fit_train_stats(tr_sub)

    x_tr_r = build_features(tr_sub, coords, mkt, stats, include_trend=True)
    x_va_r = build_features(va_sub, coords, mkt, stats, include_trend=True)
    x_tr_t = build_features(tr_sub, coords, mkt, stats, include_trend=False)
    x_va_t = build_features(va_sub, coords, mkt, stats, include_trend=False)

    y_tr_rpm = tr_sub["rpm"].to_numpy()
    y_va_rate = va_sub["posted_rate"].to_numpy()
    d_va = va_sub["distance"].to_numpy()
    clean_va = _independent_clean_eval_mask(va_sub["rpm"].to_numpy())

    pilot = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=10)
    pilot.fit(x_tr_r, y_tr_rpm)
    pilot_pred = np.maximum(pilot.predict(x_tr_r), 0.1)
    ratio = y_tr_rpm / pilot_pred
    q_pts = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0]
    q_labels = ["min", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "max"]
    ratio_quantiles = {lbl: float(v) for lbl, v in zip(q_labels, np.quantile(ratio, q_pts))}

    configs = [
        ("No filtering (L2)", "none", None, 100.0, 1),
        ("Huber-only (d=0.18)", "none", None, 0.18, 15),
        ("Conservative [0.35, 2.80]", "filter", (0.35, 2.80), 0.18, 15),
        ("Pilot [0.70, 1.40]", "filter", (0.70, 1.40), 0.18, 15),
        ("Tight [0.95, 1.05]", "filter", (0.95, 1.05), 0.18, 15),
        ("Winsorized [0.70, 1.40]", "winsorize", (0.70, 1.40), 0.18, 15),
    ]

    rows = []
    n_total = len(y_tr_rpm)
    for label, mode, bounds, h_delta, n_iters in configs:
        if mode == "filter":
            inlier_tr = (ratio >= bounds[0]) & (ratio <= bounds[1])
            y_fit = y_tr_rpm[inlier_tr]
            xr_fit = x_tr_r[inlier_tr]
            xt_fit = x_tr_t[inlier_tr]
            n_excl = int((~inlier_tr).sum())
        elif mode == "winsorize":
            y_fit = np.clip(y_tr_rpm, bounds[0] * pilot_pred, bounds[1] * pilot_pred)
            xr_fit = x_tr_r
            xt_fit = x_tr_t
            n_excl = 0
        else:
            y_fit = y_tr_rpm
            xr_fit = x_tr_r
            xt_fit = x_tr_t
            n_excl = 0

        pct_excl = float(n_excl / n_total * 100.0)
        pct_retained = float((n_total - n_excl) / n_total * 100.0)

        ridge = RobustRidgeRegressor(alpha=15.0, huber_delta=h_delta, n_iters=n_iters)
        ridge.fit(xr_fit, y_fit)
        res = y_fit - ridge.predict(xr_fit)

        cfg = dict(DEFAULT_GBDT_CFG)
        cfg["huber_delta"] = None if h_delta > 10.0 else h_delta
        gbdt = NumpyHistGBDT(**cfg)
        gbdt.fit(xt_fit, res)
        pred_rate = np.maximum(ridge.predict(x_va_r) + gbdt.predict(x_va_t), 0.5) * d_va

        ma = compute_metrics(y_va_rate, pred_rate)
        mc = compute_metrics(y_va_rate[clean_va], pred_rate[clean_va])
        rows.append({
            "threshold": label,
            "n_excluded": n_excl,
            "pct_excluded": pct_excl,
            "pct_retained": pct_retained,
            "mae_all": ma["mae"],
            "rmse_all": ma["rmse"],
            "r2_all": ma["r2"],
            "mae_clean": mc["mae"],
            "rmse_clean": mc["rmse"],
            "mape_clean": mc["mape"],
            "r2_clean": mc["r2"],
        })
    return pd.DataFrame(rows), ratio_quantiles


def run_feature_ablation(train_df):
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    tr_sub = df[df["date_dt"] < "2025-09-01"].copy()
    va_sub = df[df["date_dt"] >= "2025-09-01"].copy()

    coords = build_city_coords([tr_sub])
    mkt = build_daily_market([tr_sub])
    stats = fit_train_stats(tr_sub)

    x_tr_r = build_features(tr_sub, coords, mkt, stats, include_trend=True)
    x_va_r = build_features(va_sub, coords, mkt, stats, include_trend=True)
    x_tr_t = build_features(tr_sub, coords, mkt, stats, include_trend=False)
    x_va_t = build_features(va_sub, coords, mkt, stats, include_trend=False)

    y_tr_rpm = tr_sub["rpm"].to_numpy()
    y_va_rate = va_sub["posted_rate"].to_numpy()
    d_va = va_sub["distance"].to_numpy()

    inlier_tr = _train_inlier_mask(x_tr_r, y_tr_rpm)
    clean_va = _independent_clean_eval_mask(va_sub["rpm"].to_numpy())

    experiments = [
        ("Model A: Original Freight Features", BASE_COLS),
        ("Model B: Original + Temporal", BASE_COLS + TEMPORAL_COLS),
        ("Model C: Original + Spatial", BASE_COLS + SPATIAL_COLS),
        ("Model D: Original + Temporal + Spatial (Full Ridge)", list(x_tr_r.columns)),
    ]

    rows = []
    for name, cols in experiments:
        reg = RobustRidgeRegressor(alpha=15.0, huber_delta=0.18, n_iters=15)
        reg.fit(x_tr_r[cols][inlier_tr], y_tr_rpm[inlier_tr])
        pred = np.maximum(reg.predict(x_va_r[cols]), 0.5) * d_va
        mc = compute_metrics(y_va_rate[clean_va], pred[clean_va])
        ma = compute_metrics(y_va_rate, pred)
        rows.append({
            "experiment": name,
            "n_features": len(cols),
            "mae_all": ma["mae"],
            "rmse_all": ma["rmse"],
            "mae_clean": mc["mae"],
            "rmse_clean": mc["rmse"],
            "mape_clean": mc["mape"],
            "r2_clean": mc["r2"],
        })

    hybrid = HybridRateModel(ridge_alpha=15.0, gbdt_params=DEFAULT_GBDT_CFG)
    hybrid.fit(x_tr_r, x_tr_t, y_tr_rpm)
    pred_h = hybrid.predict(x_va_r, x_va_t) * d_va
    mc_h = compute_metrics(y_va_rate[clean_va], pred_h[clean_va])
    ma_h = compute_metrics(y_va_rate, pred_h)
    rows.append({
        "experiment": "Model E: Complete Hybrid (Ridge + HistGBDT)",
        "n_features": len(x_tr_r.columns),
        "mae_all": ma_h["mae"],
        "rmse_all": ma_h["rmse"],
        "mae_clean": mc_h["mae"],
        "rmse_clean": mc_h["rmse"],
        "mape_clean": mc_h["mape"],
        "r2_clean": mc_h["r2"],
    })
    return pd.DataFrame(rows)


def run_cold_start_stress_test(train_df, include_trend=True, seeds=(7, 21, 42, 100, 2026)):
    df = train_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]
    all_cities = sorted(df["pickup"].unique())
    geo_coords = build_city_coords([df])

    seed_runs = []
    tested_cities = set()
    primary_detail = None

    for idx, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        unseen_cities = set(rng.choice(all_cities, size=8, replace=False))
        tested_cities.update(unseen_cities)

        tr_sub = df[
            (df["date_dt"] < "2025-09-01")
            & (~df["pickup"].isin(unseen_cities))
            & (~df["delivery"].isin(unseen_cities))
        ].copy()
        va_sub = df[df["date_dt"] >= "2025-09-01"].copy()

        city_obs = {}
        for c_name in sorted(unseen_cities):
            cnt = int(((va_sub["pickup"] == c_name) | (va_sub["delivery"] == c_name)).sum())
            city_obs[str(c_name)] = cnt
        min_city_obs = int(min(city_obs.values()))

        orig_unseen = va_sub["pickup"].isin(unseen_cities).to_numpy()
        dest_unseen = va_sub["delivery"].isin(unseen_cities).to_numpy()
        va_unseen = orig_unseen | dest_unseen

        mkt = build_daily_market([tr_sub])
        stats = fit_train_stats(tr_sub)

        x_tr_r = build_features(tr_sub, geo_coords, mkt, stats, include_trend=include_trend)
        x_va_r = build_features(va_sub, geo_coords, mkt, stats, include_trend=include_trend)
        x_tr_t = build_features(tr_sub, geo_coords, mkt, stats, include_trend=False)
        x_va_t = build_features(va_sub, geo_coords, mkt, stats, include_trend=False)

        hybrid = HybridRateModel(ridge_alpha=15.0, gbdt_params=DEFAULT_GBDT_CFG)
        hybrid.fit(x_tr_r, x_tr_t, tr_sub["rpm"].to_numpy())
        pred_rate = hybrid.predict(x_va_r, x_va_t) * va_sub["distance"].to_numpy()

        clean_va = _independent_clean_eval_mask(va_sub["rpm"].to_numpy())
        y_rate = va_sub["posted_rate"].to_numpy()
        dist_va = va_sub["distance"].to_numpy()

        m_seen = compute_metrics(y_rate[(~va_unseen) & clean_va], pred_rate[(~va_unseen) & clean_va])
        m_unseen = compute_metrics(y_rate[va_unseen & clean_va], pred_rate[va_unseen & clean_va])
        m_unseen_all = compute_metrics(y_rate[va_unseen], pred_rate[va_unseen])
        m_seen_all = compute_metrics(y_rate[~va_unseen], pred_rate[~va_unseen])

        seed_runs.append({
            "seed": int(seed),
            "unseen_cities": [str(c) for c in sorted(unseen_cities)],
            "min_city_val_obs": min_city_obs,
            "seen_mae_all": m_seen_all["mae"],
            "unseen_mae_all": m_unseen_all["mae"],
            "seen_mae_clean": m_seen["mae"],
            "unseen_mae_clean": m_unseen["mae"],
            "unseen_mape_clean": m_unseen["mape"],
            "n_unseen_clean": m_unseen["n_obs"],
        })

        if idx == 0:
            segments = {
                "seen_all": (~va_unseen),
                "unseen_all": va_unseen,
                "seen_clean": (~va_unseen) & clean_va,
                "unseen_clean": va_unseen & clean_va,
                "origin_only_unseen": orig_unseen & (~dest_unseen) & clean_va,
                "dest_only_unseen": (~orig_unseen) & dest_unseen & clean_va,
                "both_unseen": orig_unseen & dest_unseen & clean_va,
                "short_haul_le_500": (dist_va <= 500.0) & clean_va,
                "mid_haul_500_1500": (dist_va > 500.0) & (dist_va <= 1500.0) & clean_va,
                "long_haul_gt_1500": (dist_va > 1500.0) & clean_va,
            }
            primary_detail = {
                "unseen_cities": [str(c) for c in sorted(unseen_cities)],
                "held_out_city_obs": city_obs,
            }
            for key, mask in segments.items():
                primary_detail[key] = compute_metrics(y_rate[mask], pred_rate[mask])

    unseen_clean_maes = [r["unseen_mae_clean"] for r in seed_runs]
    unseen_all_maes = [r["unseen_mae_all"] for r in seed_runs]
    seen_clean_maes = [r["seen_mae_clean"] for r in seed_runs]
    min_obs_across_seeds = min(r["min_city_val_obs"] for r in seed_runs)

    primary_detail["multi_seed"] = {
        "seeds": [int(s) for s in seeds],
        "n_distinct_cities_tested": int(len(tested_cities)),
        "min_city_val_obs": int(min_obs_across_seeds),
        "mean_unseen_mae_all": float(np.mean(unseen_all_maes)),
        "std_unseen_mae_all": float(np.std(unseen_all_maes)),
        "mean_unseen_mae_clean": float(np.mean(unseen_clean_maes)),
        "std_unseen_mae_clean": float(np.std(unseen_clean_maes)),
        "worst_unseen_mae_clean": float(np.max(unseen_clean_maes)),
        "mean_seen_mae_clean": float(np.mean(seen_clean_maes)),
        "runs": seed_runs,
    }
    return primary_detail


def compute_hybrid_permutation_importance(model, x_r, x_t, y_rate, dist, clean_mask, n_repeats=3, seed=42):
    rng = np.random.default_rng(seed)
    base_pred = model.predict(x_r, x_t) * dist
    base_mae = float(np.mean(np.abs(base_pred[clean_mask] - y_rate[clean_mask])))

    feature_groups = {
        "distance_curve": ["dist", "log_d", "inv_d", "sqrt_d", "short_hinge", "mid_hinge", "hav", "circuity"],
        "equipment_type": ["is_reefer", "is_flatbed", "reefer_log_d", "flatbed_log_d", "reefer_inv_d", "flatbed_inv_d", "reefer_mkt", "flatbed_mkt"],
        "market_index": ["mkt", "mkt_sq", "mkt_log_d", "reefer_mkt", "flatbed_mkt"],
        "weight": ["w_k", "w_k_sq", "w_missing", "w_neg", "w_log_d"],
        "spatial_geometry": [
            "plat_c", "plon_c", "dlat_c", "dlon_c", "plat_sq", "plon_sq", "plat_plon",
            "dlat_sq", "dlon_sq", "dlat_dlon", "p_rad", "d_rad", "delta_lat", "delta_lon",
            "abs_dlat", "abs_dlon", "bear_sin", "bear_cos",
        ] + [f"p_rbf_{i}" for i in range(8)] + [f"d_rbf_{i}" for i in range(8)],
        "temporal_seasonality": ["doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "days_elapsed"],
        "quarter_month_end": ["dom_frac", "eom_ramp", "q_end_ramp", "q_end_late"],
        "day_of_week": ["dow_sin", "dow_cos", "is_weekend"],
    }

    rows = []
    for group_name, cols in feature_groups.items():
        deltas = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(x_r))
            xr_p = x_r.copy()
            xt_p = x_t.copy()
            for col in cols:
                if col in xr_p.columns:
                    xr_p[col] = xr_p[col].to_numpy()[perm]
                if col in xt_p.columns:
                    xt_p[col] = xt_p[col].to_numpy()[perm]
            p_perm = model.predict(xr_p, xt_p) * dist
            mae_p = float(np.mean(np.abs(p_perm[clean_mask] - y_rate[clean_mask])))
            deltas.append(mae_p - base_mae)
        rows.append({
            "feature_group": group_name,
            "mae_increase": float(np.mean(deltas)),
            "mae_increase_std": float(np.std(deltas)),
        })
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True)


def main():
    base_dir = Path(__file__).resolve().parent.parent
    train_df, val_df, _, _ = load_datasets(base_dir)

    print("=== Data Quality Audit ===")
    dq = compute_data_quality_summary(train_df, val_df)
    for k, v in dq.items():
        print(f"{k}: {v}")

    print("\n=== Temporal CV & Baselines ===")
    res_t = run_temporal_benchmark(train_df, include_trend=True)
    print(res_t.to_string(index=False))

    print("\n=== Rolling Model Selection ===")
    print(select_model_by_rolling_cv(res_t))

    print("\n=== Outlier-Filter Sensitivity (Sep-Oct Holdout) ===")
    out_s, r_qs = run_outlier_sensitivity(train_df)
    print("Pilot ratio quantiles:", r_qs)
    print(out_s.to_string(index=False))
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_s.to_csv(reports_dir / "outlier_sensitivity.csv", index=False)

    print("\n=== Feature Ablation Study (Sep-Oct Holdout) ===")
    abl = run_feature_ablation(train_df)
    print(abl.to_string(index=False))

    print("\n=== Multi-Seed Geographical & Segment Error Analysis ===")
    cs = run_cold_start_stress_test(train_df, include_trend=True)
    for k, v in cs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
