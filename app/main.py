import time
from pathlib import Path
from threading import Lock
from typing import Literal

import h3
import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import MODEL_PATH, get_basemap_config
from src.features import add_h3_and_temporal_features, compute_upwind_fire_features
from src.ingest import (
    fetch_nasa_firms_fires,
    fetch_open_meteo_weather,
    fetch_openaq_live_pm25,
)
from src.model import AttributionEngine

app = FastAPI(
    title="Delhi-NCR Hyperlocal AQI & Crop-Burning Attribution Engine",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory="app/static"), name="static")
engine = AttributionEngine.load(MODEL_PATH)

ATTRIBUTION_CACHE_TTL_SEC = 900.0
_ATTRIBUTION_CACHE: dict[str, tuple[float, dict]] = {}
_ATTRIBUTION_LOCK = Lock()

_PEAK_REPLAY_WEATHER_FALLBACK = {
    "wind_speed_10m": 5.7,
    "wind_direction_10m": 298.0,
    "boundary_layer_height": 110.0,
    "temperature_2m": 19.4,
    "relative_humidity_2m": 49.0,
    "precipitation": 0.0,
    "timestamp": pd.Timestamp("2025-11-08 16:00:00", tz="UTC"),
}


@app.get("/")
def serve_dashboard():
    return FileResponse("app/static/index.html")


@app.get("/health")
def health_check():
    """Lightweight health check endpoint for container platforms."""
    return {"status": "ok"}


@app.get("/api/config")
def get_frontend_config():
    """Return frontend map configuration including authenticated CARTO basemap URL."""
    return get_basemap_config()


_PEAK_REPLAY_FIRES_PATH = Path("data/nov8_peak_fires.csv")


def _load_peak_replay_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load Nov 8, 2025 smog episode telemetry (with archive fallback if rate-limited)."""
    try:
        weather_df = fetch_open_meteo_weather(
            start_date="2025-11-08", end_date="2025-11-08"
        )
        w = weather_df.iloc[16]
    except (httpx.HTTPError, IndexError, KeyError, ValueError):
        w = pd.Series(_PEAK_REPLAY_WEATHER_FALLBACK)

    stations_df = pd.DataFrame(
        [
            {"station_name": "Anand Vihar", "lat": 28.6469, "lon": 77.3160, "pm25": 412.0, "timestamp": w["timestamp"]},
            {"station_name": "Punjabi Bagh", "lat": 28.6740, "lon": 77.1310, "pm25": 388.0, "timestamp": w["timestamp"]},
            {"station_name": "RK Puram", "lat": 28.5633, "lon": 77.1869, "pm25": 355.0, "timestamp": w["timestamp"]},
            {"station_name": "Rohini", "lat": 28.7325, "lon": 77.1199, "pm25": 405.0, "timestamp": w["timestamp"]},
            {"station_name": "Noida Sec 62", "lat": 28.6245, "lon": 77.3577, "pm25": 340.0, "timestamp": w["timestamp"]},
            {"station_name": "Gurugram Sec 51", "lat": 28.4227, "lon": 77.0667, "pm25": 318.0, "timestamp": w["timestamp"]},
        ]
    )
    if _PEAK_REPLAY_FIRES_PATH.exists():
        fires_df = pd.read_csv(_PEAK_REPLAY_FIRES_PATH)
        fires_df["acq_datetime"] = pd.to_datetime(fires_df["acq_datetime"], utc=True)
        fires_df = fires_df.sort_values("frp", ascending=False).reset_index(drop=True)
    else:
        fires_df = pd.DataFrame(
            [
                {"latitude": 30.34, "longitude": 76.38, "frp": 82.0, "acq_datetime": w["timestamp"] - pd.Timedelta(hours=14)},
                {"latitude": 30.90, "longitude": 75.85, "frp": 115.0, "acq_datetime": w["timestamp"] - pd.Timedelta(hours=18)},
                {"latitude": 29.97, "longitude": 76.84, "frp": 64.0, "acq_datetime": w["timestamp"] - pd.Timedelta(hours=9)},
                {"latitude": 30.21, "longitude": 74.95, "frp": 98.0, "acq_datetime": w["timestamp"] - pd.Timedelta(hours=22)},
            ]
        )
    return stations_df, fires_df, w


def _load_live_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load real-time OpenAQ, NASA FIRMS, and live weather telemetry."""
    try:
        stations_df = fetch_openaq_live_pm25()
        fires_df = fetch_nasa_firms_fires(day_range=2)
        weather_df = fetch_open_meteo_weather()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream telemetry API error: {exc}",
        ) from exc

    if stations_df.empty:
        raise HTTPException(
            status_code=503,
            detail="No active OpenAQ PM2.5 station readings returned for Delhi-NCR.",
        )

    now_utc = pd.Timestamp.now(tz="UTC")
    idx = (weather_df["timestamp"] - now_utc).abs().idxmin()
    return stations_df, fires_df, weather_df.loc[idx]


@app.get("/api/attribution")
def get_attribution(mode: Literal["live", "peak_replay"] = Query("live")):
    """
    Returns H3 GeoJSON polygons with PM2.5 + Causal Stubble-Burning Attribution,
    plus active upwind NASA FIRMS fire markers and wind vector metadata.
    """
    now = time.monotonic()
    with _ATTRIBUTION_LOCK:
        cached = _ATTRIBUTION_CACHE.get(mode)
        if cached and (now - cached[0]) < ATTRIBUTION_CACHE_TTL_SEC:
            return cached[1]

    try:
        if mode == "live":
            stations_df, fires_df, w = _load_live_inputs()
        else:
            stations_df, fires_df, w = _load_peak_replay_inputs()
    except HTTPException:
        if cached:
            return cached[1]
        raise

    rows = []
    for _, st in stations_df.iterrows():
        fire_feats = compute_upwind_fire_features(
            st["lat"],
            st["lon"],
            st["timestamp"],
            w["wind_speed_10m"],
            w["wind_direction_10m"],
            fires_df,
        )
        rows.append({**st.to_dict(), **w.drop("timestamp").to_dict(), **fire_feats})

    feat_df = add_h3_and_temporal_features(pd.DataFrame(rows))
    attr_df = engine.attribute(feat_df)

    hex_features = []
    for _, r in attr_df.iterrows():
        boundary = h3.cell_to_boundary(r["h3_cell"])
        coords = [[lng, lat] for lat, lng in boundary]
        coords.append(coords[0])
        hex_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coords]},
                "properties": {
                    "h3_cell": r["h3_cell"],
                    "station": r["station_name"],
                    "observed_pm25": round(float(r["pm25"]), 1),
                    "pred_pm25": float(r["pred_pm25"]),
                    "stubble_share_pct": float(r["stubble_share_pct"]),
                    "local_share_pct": float(r["local_share_pct"]),
                    "shap_fire": float(r["shap_fire"]),
                    "shap_met": float(r["shap_met_trapping"]),
                    "shap_local": float(r["shap_local_diurnal"]),
                },
            }
        )

    fires_list = [
        {"lat": float(f.latitude), "lon": float(f.longitude), "frp": float(f.frp)}
        for f in fires_df.head(250).itertuples()
    ]

    payload = {
        "mode": mode,
        "weather": {
            "wind_speed_kmh": float(w["wind_speed_10m"]),
            "wind_dir_deg": float(w["wind_direction_10m"]),
            "boundary_layer_m": float(w["boundary_layer_height"] or 0),
        },
        "hex_geojson": {"type": "FeatureCollection", "features": hex_features},
        "fires": fires_list,
    }
    with _ATTRIBUTION_LOCK:
        _ATTRIBUTION_CACHE[mode] = (now, payload)
    return payload
