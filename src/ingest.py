import io

import httpx
import pandas as pd

from src.config import (
    DELHI_BBOX,
    DELHI_CENTER,
    FIRE_BBOX,
    NASA_FIRMS_MAP_KEY,
    OPENAQ_API_KEY,
)


def fetch_openaq_live_pm25() -> pd.DataFrame:
    """Pull latest PM2.5 readings for active Delhi-NCR stations via OpenAQ v3."""
    if not OPENAQ_API_KEY:
        raise ValueError("Missing OPENAQ_API_KEY in environment.")

    headers = {"X-API-Key": OPENAQ_API_KEY}
    bbox_str = ",".join(map(str, DELHI_BBOX))

    with httpx.Client(timeout=20.0) as client:
        loc_resp = client.get(
            "https://api.openaq.org/v3/locations",
            headers=headers,
            params={"bbox": bbox_str, "parameters_id": 2, "limit": 100},
        )
        loc_resp.raise_for_status()
        locations = loc_resp.json().get("results", [])

        sensor_meta = {}
        for loc in locations:
            coords = loc.get("coordinates", {})
            for s in loc.get("sensors", []):
                if s.get("parameter", {}).get("id") == 2:
                    sensor_meta[s["id"]] = {
                        "location_id": loc["id"],
                        "station_name": loc["name"],
                        "lat": coords.get("latitude"),
                        "lon": coords.get("longitude"),
                    }

        records = []
        seen_locations = set()
        for meta in list(sensor_meta.values())[:35]:
            loc_id = meta["location_id"]
            if loc_id in seen_locations:
                continue
            seen_locations.add(loc_id)

            latest_resp = client.get(
                f"https://api.openaq.org/v3/locations/{loc_id}/latest",
                headers=headers,
            )
            if latest_resp.status_code != 200:
                continue
            for item in latest_resp.json().get("results", []):
                sid = item.get("sensorsId")
                val = item.get("value")
                if sid in sensor_meta and val is not None and 0 < val < 1500:
                    records.append(
                        {
                            "station_name": sensor_meta[sid]["station_name"],
                            "lat": sensor_meta[sid]["lat"],
                            "lon": sensor_meta[sid]["lon"],
                            "pm25": float(val),
                            "timestamp": item["datetime"]["utc"],
                        }
                    )

    df = pd.DataFrame(records)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def fetch_nasa_firms_fires(day_range: int = 2) -> pd.DataFrame:
    """Pull live VIIRS active fire hotspots across Punjab/Haryana/NCR."""
    if not NASA_FIRMS_MAP_KEY:
        raise ValueError("Missing NASA_FIRMS_MAP_KEY in environment.")

    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{NASA_FIRMS_MAP_KEY}/VIIRS_SNPP_NRT/{FIRE_BBOX}/{day_range}"
    )
    resp = httpx.get(url, timeout=25.0)
    resp.raise_for_status()

    df = pd.read_csv(io.StringIO(resp.text))
    if df.empty or "latitude" not in df.columns:
        return pd.DataFrame(columns=["latitude", "longitude", "frp", "acq_datetime"])

    time_str = df["acq_time"].astype(str).str.zfill(4)
    df["acq_datetime"] = pd.to_datetime(
        df["acq_date"] + " " + time_str, format="%Y-%m-%d %H%M", utc=True
    )
    if "confidence" in df.columns:
        df = df[df["confidence"].astype(str).str.lower() != "l"]
    return df[["latitude", "longitude", "frp", "acq_datetime"]].reset_index(drop=True)


def fetch_open_meteo_weather(
    lat: float = DELHI_CENTER[0],
    lon: float = DELHI_CENTER[1],
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch hourly meteorological & boundary layer data from Open-Meteo."""
    hourly_vars = (
        "wind_speed_10m,wind_direction_10m,boundary_layer_height,"
        "temperature_2m,relative_humidity_2m,precipitation"
    )
    if start_date and end_date:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": hourly_vars,
            "timezone": "UTC",
        }
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": hourly_vars,
            "past_days": 2,
            "forecast_days": 1,
            "timezone": "UTC",
        }

    resp = httpx.get(url, params=params, timeout=20.0)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["timestamp"] = pd.to_datetime(df["time"], utc=True)
    return df.drop(columns=["time"])
