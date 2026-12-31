import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

import httpx
import pandas as pd

from src.config import (
    DELHI_BBOX,
    DELHI_CENTER,
    FIRE_BBOX,
    NASA_FIRMS_MAP_KEY,
    OPENAQ_API_KEY,
)

_WEATHER_CACHE: dict[tuple, tuple[float, pd.DataFrame]] = {}
_WEATHER_LOCK = Lock()
_MET_NO_USER_AGENT = (
    "delhi-aqi-attribution/1.0 (https://github.com/Aashish1147/delhi-aqi-attribution)"
)


def _fetch_location_latest(
    client: httpx.Client, loc_id: int, headers: dict, sensor_meta: dict
) -> list[dict]:
    """Fetch latest PM2.5 readings for a single OpenAQ location."""
    resp = client.get(
        f"https://api.openaq.org/v3/locations/{loc_id}/latest",
        headers=headers,
    )
    if resp.status_code != 200:
        return []

    rows = []
    for item in resp.json().get("results", []):
        sid = item.get("sensorsId")
        val = item.get("value")
        if sid in sensor_meta and val is not None and 0 < val < 1500:
            rows.append(
                {
                    "station_name": sensor_meta[sid]["station_name"],
                    "lat": sensor_meta[sid]["lat"],
                    "lon": sensor_meta[sid]["lon"],
                    "pm25": float(val),
                    "timestamp": item["datetime"]["utc"],
                }
            )
    return rows


def _fetch_openaq_locations(
    client: httpx.Client, headers: dict, limit: int = 100
) -> list[dict]:
    """Fetch Delhi-NCR locations reporting PM2.5 (parameter_id=2) from OpenAQ v3."""
    bbox_str = ",".join(map(str, DELHI_BBOX))
    loc_resp = client.get(
        "https://api.openaq.org/v3/locations",
        headers=headers,
        params={"bbox": bbox_str, "parameters_id": 2, "limit": limit},
    )
    loc_resp.raise_for_status()
    return loc_resp.json().get("results", [])


def fetch_openaq_live_pm25() -> pd.DataFrame:
    """Pull latest PM2.5 readings for active Delhi-NCR stations via OpenAQ v3."""
    if not OPENAQ_API_KEY:
        raise ValueError("Missing OPENAQ_API_KEY in environment.")

    headers = {"X-API-Key": OPENAQ_API_KEY}

    with httpx.Client(timeout=20.0) as client:
        locations = _fetch_openaq_locations(client, headers)

        sensor_meta = {}
        location_ids = []
        seen_locations = set()
        for loc in locations:
            coords = loc.get("coordinates", {})
            loc_id = loc["id"]
            for s in loc.get("sensors", []):
                if s.get("parameter", {}).get("id") == 2:
                    sensor_meta[s["id"]] = {
                        "location_id": loc_id,
                        "station_name": loc["name"],
                        "lat": coords.get("latitude"),
                        "lon": coords.get("longitude"),
                    }
                    if loc_id not in seen_locations:
                        seen_locations.add(loc_id)
                        location_ids.append(loc_id)

        records = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(_fetch_location_latest, client, loc_id, headers, sensor_meta)
                for loc_id in location_ids[:35]
            ]
            for fut in futures:
                records.extend(fut.result())

    df = pd.DataFrame(records)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _fetch_sensor_hours(
    client: httpx.Client,
    meta: dict,
    headers: dict,
    dt_from: str,
    dt_to: str,
) -> list[dict]:
    """Fetch paginated hourly PM2.5 averages for a single OpenAQ v3 sensor."""
    rows: list[dict] = []
    page = 1
    while True:
        resp = client.get(
            f"https://api.openaq.org/v3/sensors/{meta['sensor_id']}/hours",
            headers=headers,
            params={
                "datetime_from": dt_from,
                "datetime_to": dt_to,
                "limit": 1000,
                "page": page,
            },
        )
        if resp.status_code == 429:
            time.sleep(1.5)
            continue
        if resp.status_code != 200:
            break

        results = resp.json().get("results", [])
        if not results:
            break

        for item in results:
            val = item.get("value")
            period = item.get("period") or {}
            dt_end = (period.get("datetimeTo") or {}).get("utc")
            dt_start = (period.get("datetimeFrom") or {}).get("utc")
            if val is None or not (0 < val < 1500) or not dt_end:
                continue

            # CPCB/DPCC IST hours end at :30Z; midpoint rounds cleanly to UTC hour.
            end_ts = pd.Timestamp(dt_end)
            if dt_start:
                start_ts = pd.Timestamp(dt_start)
                ts = (start_ts + (end_ts - start_ts) / 2).round("h")
            else:
                ts = end_ts.round("h")

            rows.append(
                {
                    "station_name": meta["station_name"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "pm25": float(val),
                    "timestamp": ts,
                }
            )

        if len(results) < 1000:
            break
        page += 1
    return rows


def fetch_openaq_historical_pm25(
    start_date: str,
    end_date: str,
    max_stations: int = 25,
) -> pd.DataFrame:
    """Pull historical hourly PM2.5 averages across Delhi-NCR stations via OpenAQ v3."""
    if not OPENAQ_API_KEY:
        raise ValueError("Missing OPENAQ_API_KEY in environment.")

    headers = {"X-API-Key": OPENAQ_API_KEY}
    dt_from = f"{start_date}T00:00:00Z"
    dt_to = f"{end_date}T23:59:59Z"

    with httpx.Client(timeout=30.0) as client:
        locations = _fetch_openaq_locations(client, headers)

        sensors: list[dict] = []
        for loc in locations:
            dt_last = (loc.get("datetimeLast") or {}).get("utc", "")
            dt_first = (loc.get("datetimeFirst") or {}).get("utc", "")
            if not dt_last or not dt_first:
                continue
            if dt_last < start_date or dt_first > f"{end_date}T23:59:59Z":
                continue

            coords = loc.get("coordinates", {})
            lat, lon = coords.get("latitude"), coords.get("longitude")
            if lat is None or lon is None:
                continue

            for s in loc.get("sensors", []):
                if s.get("parameter", {}).get("id") == 2:
                    sensors.append(
                        {
                            "sensor_id": s["id"],
                            "station_name": loc["name"],
                            "lat": float(lat),
                            "lon": float(lon),
                        }
                    )
                    break

        records: list[dict] = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [
                pool.submit(_fetch_sensor_hours, client, meta, headers, dt_from, dt_to)
                for meta in sensors[:max_stations]
            ]
            for fut in futures:
                records.extend(fut.result())

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(
            columns=["station_name", "lat", "lon", "pm25", "timestamp"]
        )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return (
        df.groupby(["station_name", "lat", "lon", "timestamp"], as_index=False)["pm25"]
        .mean()
        .sort_values(["timestamp", "station_name"])
        .reset_index(drop=True)
    )


def normalize_firms_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize NASA FIRMS VIIRS/MODIS fire hotspot CSV columns and filter low confidence."""
    cols = ["latitude", "longitude", "frp", "acq_datetime"]
    if df.empty or "latitude" not in df.columns:
        return pd.DataFrame(columns=cols)

    df = df.copy()
    time_str = df["acq_time"].astype(str).str.zfill(4)
    df["acq_datetime"] = pd.to_datetime(
        df["acq_date"].astype(str) + " " + time_str,
        format="%Y-%m-%d %H%M",
        utc=True,
    )
    if "confidence" in df.columns:
        df = df[df["confidence"].astype(str).str.lower() != "l"]
    return df[cols].drop_duplicates().reset_index(drop=True)


def load_nasa_firms_csv(path: str | Path) -> pd.DataFrame:
    """Load and normalize a local NASA FIRMS archive CSV file."""
    return normalize_firms_df(pd.read_csv(path))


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
    return normalize_firms_df(pd.read_csv(io.StringIO(resp.text)))


def fetch_nasa_firms_archive(
    start_date: str,
    end_date: str,
    source: str = "VIIRS_SNPP_SP",
    raw_save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Pull science-quality historical VIIRS active fire hotspots in 5-day chunks."""
    if not NASA_FIRMS_MAP_KEY:
        raise ValueError("Missing NASA_FIRMS_MAP_KEY in environment.")

    cur = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    raw_frames: list[pd.DataFrame] = []

    with httpx.Client(timeout=30.0) as client:
        while cur <= end:
            chunk_days = min(5, (end - cur).days + 1)
            url = (
                f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                f"{NASA_FIRMS_MAP_KEY}/{source}/{FIRE_BBOX}/{chunk_days}/{cur.isoformat()}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            chunk_df = pd.read_csv(io.StringIO(resp.text))
            if not chunk_df.empty and "latitude" in chunk_df.columns:
                raw_frames.append(chunk_df)
            cur += timedelta(days=chunk_days)

    if not raw_frames:
        return pd.DataFrame(columns=["latitude", "longitude", "frp", "acq_datetime"])

    combined_raw = pd.concat(raw_frames, ignore_index=True).drop_duplicates()
    if raw_save_path is not None:
        save_p = Path(raw_save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        combined_raw.to_csv(save_p, index=False)
    return normalize_firms_df(combined_raw)


def _fetch_met_no_live_weather(lat: float, lon: float) -> pd.DataFrame:
    """Fetch live hourly weather from api.met.no as a keyless fallback when Open-Meteo rate-limits."""
    resp = httpx.get(
        "https://api.met.no/weatherapi/locationforecast/2.0/compact",
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers={"User-Agent": _MET_NO_USER_AGENT},
        timeout=15.0,
    )
    resp.raise_for_status()

    rows = []
    for entry in resp.json().get("properties", {}).get("timeseries", [])[:48]:
        data = entry.get("data", {})
        details = data.get("instant", {}).get("details", {})
        next_1h = data.get("next_1_hours", {}).get("details", {})
        wind_ms = details.get("wind_speed")
        wind_dir = details.get("wind_from_direction")
        if wind_ms is None or wind_dir is None:
            continue

        ts = pd.to_datetime(entry["time"], utc=True)
        ist_hour = (ts.hour + 5.5) % 24.0
        est_blh = 750.0 if 9.0 <= ist_hour <= 17.0 else 220.0
        rows.append(
            {
                "wind_speed_10m": round(float(wind_ms) * 3.6, 2),
                "wind_direction_10m": float(wind_dir),
                "boundary_layer_height": est_blh,
                "temperature_2m": float(details.get("air_temperature", 20.0)),
                "relative_humidity_2m": float(details.get("relative_humidity", 55.0)),
                "precipitation": float(next_1h.get("precipitation_amount", 0.0)),
                "timestamp": ts,
            }
        )

    if not rows:
        raise ValueError("MET Norway returned no usable timeseries entries.")
    return pd.DataFrame(rows)


def fetch_open_meteo_weather(
    lat: float = DELHI_CENTER[0],
    lon: float = DELHI_CENTER[1],
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch hourly meteorological & boundary layer data from Open-Meteo (with cache & fallback)."""
    cache_key = (round(lat, 4), round(lon, 4), start_date, end_date)
    ttl = 86400.0 if (start_date and end_date) else 900.0
    now = time.monotonic()

    with _WEATHER_LOCK:
        cached = _WEATHER_CACHE.get(cache_key)
        if cached and (now - cached[0]) < ttl:
            return cached[1].copy()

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

    try:
        resp = httpx.get(url, params=params, timeout=20.0)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        df = pd.DataFrame(hourly)
        df["timestamp"] = pd.to_datetime(df["time"], utc=True)
        df = df.drop(columns=["time"])
    except (httpx.HTTPError, KeyError, ValueError):
        if cached:
            return cached[1].copy()
        if not (start_date and end_date):
            df = _fetch_met_no_live_weather(lat, lon)
        else:
            raise

    with _WEATHER_LOCK:
        _WEATHER_CACHE[cache_key] = (now, df.copy())
    return df
