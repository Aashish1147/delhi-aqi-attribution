import h3
import numpy as np
import pandas as pd

from src.config import H3_RESOLUTION


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def initial_bearing_deg(lat1, lon1, lat2, lon2):
    """Vectorized compass bearing (0-360 deg) from point 1 (sensor) to point 2 (fire)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def compute_upwind_fire_features(
    target_lat: float,
    target_lon: float,
    target_time: pd.Timestamp,
    wind_speed_kmh: float,
    wind_dir_deg: float,
    fires_df: pd.DataFrame,
    cone_half_angle: float = 40.0,
) -> dict:
    """
    Calculate advection-weighted upwind Fire Radiative Power (FRP) arriving at
    (target_lat, target_lon) at target_time.
    """
    empty = {
        "upwind_frp_6h": 0.0,
        "upwind_frp_24h": 0.0,
        "upwind_frp_48h": 0.0,
        "upwind_fire_count_24h": 0,
        "advection_weighted_frp": 0.0,
    }
    if fires_df.empty:
        return empty

    delta_hours = (target_time - fires_df["acq_datetime"]).dt.total_seconds() / 3600.0
    valid = (delta_hours >= 0.5) & (delta_hours <= 48.0)
    if not valid.any():
        return empty

    sub = fires_df.loc[valid]
    dt = delta_hours.loc[valid].to_numpy()
    f_lat = sub["latitude"].to_numpy()
    f_lon = sub["longitude"].to_numpy()
    frp = sub["frp"].fillna(1.0).to_numpy()

    dist_km = haversine_km(target_lat, target_lon, f_lat, f_lon)
    bearing = initial_bearing_deg(target_lat, target_lon, f_lat, f_lon)

    # Meteorological wind_dir_deg is the direction wind blows FROM.
    ang_diff = np.abs((bearing - wind_dir_deg + 180.0) % 360.0 - 180.0)
    in_cone = (ang_diff <= cone_half_angle) & (dist_km <= 500.0)
    if not in_cone.any():
        return empty

    eff_wind = max(float(wind_speed_kmh), 3.0)
    expected_transit_h = dist_km[in_cone] / eff_wind
    time_weight = np.exp(-0.5 * ((dt[in_cone] - expected_transit_h) / 8.0) ** 2)
    angle_weight = np.cos(np.radians(ang_diff[in_cone]))
    dist_weight = 1.0 / (1.0 + dist_km[in_cone] / 100.0)

    weighted_frp = frp[in_cone] * angle_weight * dist_weight * time_weight
    dt_cone = dt[in_cone]
    frp_cone = frp[in_cone]

    return {
        "upwind_frp_6h": float(frp_cone[dt_cone <= 6].sum()),
        "upwind_frp_24h": float(frp_cone[dt_cone <= 24].sum()),
        "upwind_frp_48h": float(frp_cone.sum()),
        "upwind_fire_count_24h": int((dt_cone <= 24).sum()),
        "advection_weighted_frp": float(weighted_frp.sum()),
    }


def add_h3_and_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assign H3 v4 index, hex centroids, and cyclical local diurnal features."""
    df = df.copy()
    df["h3_cell"] = [
        h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
        for lat, lon in zip(df["lat"], df["lon"])
    ]
    centroids = [h3.cell_to_latlng(c) for c in df["h3_cell"]]
    df["hex_lat"] = [c[0] for c in centroids]
    df["hex_lon"] = [c[1] for c in centroids]

    ist_time = df["timestamp"] + pd.Timedelta(hours=5, minutes=30)
    hour = ist_time.dt.hour + ist_time.dt.minute / 60.0
    dow = ist_time.dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["is_weekend"] = (dow >= 5).astype(int)

    w_rad = np.radians(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(w_rad)
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(w_rad)

    blh = df["boundary_layer_height"].fillna(400.0).clip(lower=50.0)
    df["ventilation_coeff"] = df["wind_speed_10m"] * blh
    return df
