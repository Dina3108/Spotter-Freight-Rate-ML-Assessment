from pathlib import Path
import numpy as np
import pandas as pd


REF_DATE = pd.Timestamp("2025-01-01")
LAT_CENTER = 36.0
LON_CENTER = -95.0
RBF_CENTERS = [
    (34.0, -118.0),
    (32.8, -96.8),
    (41.8, -87.6),
    (33.7, -84.4),
    (40.7, -74.0),
    (28.0, -82.4),
    (47.6, -122.3),
    (39.7, -105.0),
]


def load_datasets(base_dir):
    root = Path(base_dir)
    data_dir = root / "data"
    train = pd.read_csv(data_dir / "train_test.csv")
    val = pd.read_csv(data_dir / "validation.csv")
    template = pd.read_csv(data_dir / "validation_predictions_template.csv")
    december = pd.read_csv(data_dir / "december_chart_inputs.csv")
    return train, val, template, december


def build_city_coords(frames):
    coords = {}
    for df in frames:
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            sub = df[["pickup", "pickup_lat", "pickup_lon"]].dropna().drop_duplicates("pickup")
            for row in sub.itertuples(index=False):
                coords[row.pickup] = (float(row.pickup_lat), float(row.pickup_lon))
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            sub = df[["delivery", "delivery_lat", "delivery_lon"]].dropna().drop_duplicates("delivery")
            for row in sub.itertuples(index=False):
                coords[row.delivery] = (float(row.delivery_lat), float(row.delivery_lon))
    return coords


def build_daily_market(frames):
    parts = []
    for df in frames:
        if {"date", "market_index"}.issubset(df.columns):
            parts.append(df[["date", "market_index"]])
    merged = pd.concat(parts, ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"])
    daily = merged.groupby("date")["market_index"].median().dropna()
    return daily


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fit_train_stats(train_df):
    w = train_df["weight"].copy()
    w = w.where(w > 0, w.abs())
    return {
        "weight_median": float(w.median()),
        "market_median": float(train_df["market_index"].median()),
    }


def _lookup_coord_pair(city_series, city_coords):
    lats = city_series.map(lambda c: city_coords.get(c, (LAT_CENTER, LON_CENTER))[0]).to_numpy(dtype=np.float64)
    lons = city_series.map(lambda c: city_coords.get(c, (LAT_CENTER, LON_CENTER))[1]).to_numpy(dtype=np.float64)
    return lats, lons


def _fill_missing_coords(df, city_coords):
    out = df.copy()
    p_map_lat, p_map_lon = _lookup_coord_pair(out["pickup"], city_coords)
    d_map_lat, d_map_lon = _lookup_coord_pair(out["delivery"], city_coords)

    if "pickup_lat" in out.columns:
        raw_plat = pd.to_numeric(out["pickup_lat"], errors="coerce").to_numpy(dtype=np.float64)
        out["pickup_lat"] = np.where(np.isfinite(raw_plat), raw_plat, p_map_lat)
    else:
        out["pickup_lat"] = p_map_lat

    if "pickup_lon" in out.columns:
        raw_plon = pd.to_numeric(out["pickup_lon"], errors="coerce").to_numpy(dtype=np.float64)
        out["pickup_lon"] = np.where(np.isfinite(raw_plon), raw_plon, p_map_lon)
    else:
        out["pickup_lon"] = p_map_lon

    if "delivery_lat" in out.columns:
        raw_dlat = pd.to_numeric(out["delivery_lat"], errors="coerce").to_numpy(dtype=np.float64)
        out["delivery_lat"] = np.where(np.isfinite(raw_dlat), raw_dlat, d_map_lat)
    else:
        out["delivery_lat"] = d_map_lat

    if "delivery_lon" in out.columns:
        raw_dlon = pd.to_numeric(out["delivery_lon"], errors="coerce").to_numpy(dtype=np.float64)
        out["delivery_lon"] = np.where(np.isfinite(raw_dlon), raw_dlon, d_map_lon)
    else:
        out["delivery_lon"] = d_map_lon

    return out


def _fill_market_index(df, daily_market, fallback):
    dates = pd.to_datetime(df["date"])
    mapped = dates.map(daily_market)
    if "market_index" in df.columns:
        vals = pd.to_numeric(df["market_index"], errors="coerce").fillna(mapped)
    else:
        vals = mapped
    return vals.fillna(fallback).to_numpy(dtype=np.float64)


def build_features(df, city_coords, daily_market, train_stats, include_trend=True):
    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("date column contains invalid or missing timestamps")

    dist = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=np.float64)
    if np.isnan(dist).any() or not np.isfinite(dist).all() or (dist <= 0).any():
        raise ValueError("distance must be finite and strictly positive")

    work = _fill_missing_coords(df, city_coords)

    raw_w = pd.to_numeric(work["weight"], errors="coerce").to_numpy(dtype=np.float64)
    w_missing = np.isnan(raw_w).astype(np.float64)
    w_neg = (~np.isnan(raw_w) & (raw_w <= 0)).astype(np.float64)
    w_clean = np.where(np.isnan(raw_w), train_stats["weight_median"], np.abs(raw_w))
    w_k = w_clean / 1000.0

    mkt = _fill_market_index(work, daily_market, train_stats["market_median"])

    plat = work["pickup_lat"].to_numpy(dtype=np.float64)
    plon = work["pickup_lon"].to_numpy(dtype=np.float64)
    dlat = work["delivery_lat"].to_numpy(dtype=np.float64)
    dlon = work["delivery_lon"].to_numpy(dtype=np.float64)

    hav = haversine_miles(plat, plon, dlat, dlon)
    circuity = dist / np.maximum(hav, 15.0)
    log_d = np.log(dist)
    inv_d = 1.0 / dist
    sqrt_d = np.sqrt(dist)
    short_hinge = np.maximum(0.0, 250.0 - dist) / 250.0
    mid_hinge = np.maximum(0.0, 600.0 - dist) / 600.0

    delta_lat = dlat - plat
    delta_lon = dlon - plon
    bearing_rad = np.arctan2(delta_lon, delta_lat)

    plat_c = (plat - LAT_CENTER) / 10.0
    plon_c = (plon - LON_CENTER) / 15.0
    dlat_c = (dlat - LAT_CENTER) / 10.0
    dlon_c = (dlon - LON_CENTER) / 15.0

    p_rad = np.sqrt(plat_c ** 2 + plon_c ** 2)
    d_rad = np.sqrt(dlat_c ** 2 + dlon_c ** 2)

    equip = work["equipment"].fillna("").astype(str)
    is_reefer = (equip == "Reefer").to_numpy(dtype=np.float64)
    is_flatbed = (equip == "Flatbed").to_numpy(dtype=np.float64)

    doy = dates.dt.day_of_year.to_numpy(dtype=np.float64)
    dow = dates.dt.day_of_week.to_numpy(dtype=np.float64)
    dom = dates.dt.day.to_numpy(dtype=np.float64)
    dim = dates.dt.days_in_month.to_numpy(dtype=np.float64)
    month = dates.dt.month.to_numpy(dtype=np.int64)
    days_elapsed = (dates - REF_DATE).dt.days.to_numpy(dtype=np.float64) / 365.0

    is_q_end = np.isin(month, [3, 6, 9, 12]).astype(np.float64)
    days_to_eom = dim - dom
    eom_ramp = np.exp(-days_to_eom / 3.0)
    q_end_ramp = is_q_end * np.exp(-days_to_eom / 4.5)
    q_end_late = is_q_end * np.maximum(0.0, dom - 20.0) / 11.0
    dom_frac = dom / dim

    cols = {
        "dist": dist,
        "log_d": log_d,
        "inv_d": inv_d,
        "sqrt_d": sqrt_d,
        "short_hinge": short_hinge,
        "mid_hinge": mid_hinge,
        "hav": hav,
        "circuity": circuity,
        "is_reefer": is_reefer,
        "is_flatbed": is_flatbed,
        "reefer_log_d": is_reefer * log_d,
        "flatbed_log_d": is_flatbed * log_d,
        "reefer_inv_d": is_reefer * inv_d,
        "flatbed_inv_d": is_flatbed * inv_d,
        "reefer_mkt": is_reefer * mkt,
        "flatbed_mkt": is_flatbed * mkt,
        "w_k": w_k,
        "w_k_sq": w_k ** 2,
        "w_missing": w_missing,
        "w_neg": w_neg,
        "w_log_d": w_k * log_d,
        "mkt": mkt,
        "mkt_sq": mkt ** 2,
        "mkt_log_d": mkt * log_d,
        "plat_c": plat_c,
        "plon_c": plon_c,
        "dlat_c": dlat_c,
        "dlon_c": dlon_c,
        "plat_sq": plat_c ** 2,
        "plon_sq": plon_c ** 2,
        "plat_plon": plat_c * plon_c,
        "dlat_sq": dlat_c ** 2,
        "dlon_sq": dlon_c ** 2,
        "dlat_dlon": dlat_c * dlon_c,
        "p_rad": p_rad,
        "d_rad": d_rad,
        "delta_lat": delta_lat,
        "delta_lon": delta_lon,
        "abs_dlat": np.abs(delta_lat),
        "abs_dlon": np.abs(delta_lon),
        "bear_sin": np.sin(bearing_rad),
        "bear_cos": np.cos(bearing_rad),
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        "is_weekend": (dow >= 5).astype(np.float64),
        "doy_sin1": np.sin(2.0 * np.pi * doy / 365.25),
        "doy_cos1": np.cos(2.0 * np.pi * doy / 365.25),
        "doy_sin2": np.sin(4.0 * np.pi * doy / 365.25),
        "doy_cos2": np.cos(4.0 * np.pi * doy / 365.25),
        "dom_frac": dom_frac,
        "eom_ramp": eom_ramp,
        "q_end_ramp": q_end_ramp,
        "q_end_late": q_end_late,
    }

    if include_trend:
        cols["days_elapsed"] = days_elapsed

    for idx, (clat, clon) in enumerate(RBF_CENTERS):
        p_d2 = ((plat - clat) / 8.0) ** 2 + ((plon - clon) / 10.0) ** 2
        d_d2 = ((dlat - clat) / 8.0) ** 2 + ((dlon - clon) / 10.0) ** 2
        cols[f"p_rbf_{idx}"] = np.exp(-0.5 * p_d2)
        cols[f"d_rbf_{idx}"] = np.exp(-0.5 * d_d2)

    feat_df = pd.DataFrame(cols, index=df.index)
    return feat_df
