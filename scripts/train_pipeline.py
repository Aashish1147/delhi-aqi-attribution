import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH
from src.features import add_h3_and_temporal_features, compute_upwind_fire_features
from src.ingest import (
    fetch_nasa_firms_archive,
    fetch_open_meteo_weather,
    fetch_openaq_historical_pm25,
    load_nasa_firms_csv,
)
from src.model import AttributionEngine


def _build_historical_features(
    stations_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    fires_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join hourly OpenAQ PM2.5 with Open-Meteo weather and 48h upwind fire advection."""
    merged = pd.merge(stations_df, weather_df, on="timestamp", how="inner")
    if merged.empty:
        raise ValueError("No overlapping timestamps between OpenAQ stations and Open-Meteo weather.")

    fires_sorted = fires_df.sort_values("acq_datetime").reset_index(drop=True)
    fire_series = fires_sorted["acq_datetime"]

    fire_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    rows = []
    for rec in merged.to_dict(orient="records"):
        ts = rec["timestamp"]
        if ts not in fire_cache and not fires_sorted.empty:
            t_lo = ts - pd.Timedelta(hours=48)
            t_hi = ts - pd.Timedelta(minutes=30)
            lo = int(fire_series.searchsorted(t_lo, side="left"))
            hi = int(fire_series.searchsorted(t_hi, side="right"))
            fire_cache[ts] = fires_sorted.iloc[lo:hi]
        elif fires_sorted.empty:
            fire_cache[ts] = fires_sorted

        fire_feats = compute_upwind_fire_features(
            rec["lat"],
            rec["lon"],
            ts,
            rec["wind_speed_10m"],
            rec["wind_direction_10m"],
            fire_cache[ts],
        )
        rows.append({**rec, **fire_feats})

    return add_h3_and_temporal_features(pd.DataFrame(rows))


def build_historical_dataset(
    start_date: str = "2025-10-15",
    end_date: str = "2025-11-25",
    max_stations: int = 25,
    firms_csv: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Build the production training dataset from historical Oct-Nov OpenAQ v3 hourly PM2.5,
    NASA FIRMS VIIRS archive hotspots, and Open-Meteo historical weather.
    Caches raw & processed snapshots under data/raw/ and data/processed/.
    """
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    fire_start = (
        pd.Timestamp(start_date) - pd.Timedelta(days=2)
    ).strftime("%Y-%m-%d")

    openaq_cache = raw_dir / f"openaq_pm25_{start_date}_{end_date}.csv"
    weather_cache = raw_dir / f"open_meteo_{start_date}_{end_date}.csv"
    firms_cache = raw_dir / f"firms_viirs_{fire_start}_{end_date}.csv"

    if openaq_cache.exists() and not refresh:
        stations_df = pd.read_csv(openaq_cache)
        stations_df["timestamp"] = pd.to_datetime(stations_df["timestamp"], utc=True)
    else:
        print(f"Fetching OpenAQ v3 hourly PM2.5 ({start_date} to {end_date})...")
        stations_df = fetch_openaq_historical_pm25(
            start_date=start_date, end_date=end_date, max_stations=max_stations
        )
        stations_df.to_csv(openaq_cache, index=False)

    if weather_cache.exists() and not refresh:
        weather_df = pd.read_csv(weather_cache)
        weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], utc=True)
    else:
        print(f"Fetching Open-Meteo archive weather ({start_date} to {end_date})...")
        weather_df = fetch_open_meteo_weather(start_date=start_date, end_date=end_date)
        weather_df.to_csv(weather_cache, index=False)

    if firms_csv is not None:
        print(f"Loading NASA FIRMS archive CSV from {firms_csv}...")
        fires_df = load_nasa_firms_csv(firms_csv)
    elif firms_cache.exists() and not refresh:
        fires_df = load_nasa_firms_csv(firms_cache)
    else:
        print(f"Fetching NASA FIRMS VIIRS_SNPP_SP archive ({fire_start} to {end_date})...")
        fires_df = fetch_nasa_firms_archive(
            start_date=fire_start,
            end_date=end_date,
            raw_save_path=firms_cache,
        )

    if stations_df.empty:
        raise RuntimeError("OpenAQ historical query returned 0 PM2.5 records.")

    stations_df = stations_df[
        (stations_df["pm25"] >= 5.0) & (stations_df["pm25"] <= 700.0)
    ].reset_index(drop=True)

    print(
        f"Loaded {len(stations_df)} OpenAQ station-hours "
        f"({stations_df['station_name'].nunique()} stations), "
        f"{len(fires_df)} VIIRS fire hotspots, {len(weather_df)} weather hours."
    )
    df = _build_historical_features(stations_df, weather_df, fires_df)

    processed_path = proc_dir / "delhi_training.parquet"
    try:
        df.to_parquet(processed_path, index=False)
        print(f"Saved processed features to {processed_path}")
    except ImportError:
        csv_fallback = proc_dir / "delhi_training.csv"
        df.to_csv(csv_fallback, index=False)
        print(f"Saved processed features to {csv_fallback}")
    return df


def build_bootstrap_dataset() -> pd.DataFrame:
    """Offline synthetic smoke-test fallback paired with real Oct-Nov Open-Meteo weather."""
    weather = fetch_open_meteo_weather(start_date="2025-10-15", end_date="2025-11-25")
    rng = np.random.default_rng(42)
    stations = [
        ("Anand Vihar", 28.6469, 77.3160),
        ("RK Puram", 28.5633, 77.1869),
        ("Punjabi Bagh", 28.6740, 77.1310),
        ("Rohini", 28.7325, 77.1199),
        ("Gurugram Sector 51", 28.4227, 77.0667),
        ("Noida Sector 62", 28.6245, 77.3577),
    ]
    n_fires = 1800
    fire_times = pd.to_datetime("2025-10-15", utc=True) + pd.to_timedelta(
        rng.uniform(0, 40 * 24, n_fires), unit="h"
    )
    fires_df = pd.DataFrame(
        {
            "latitude": rng.uniform(29.3, 31.6, n_fires),
            "longitude": rng.uniform(74.4, 76.8, n_fires),
            "frp": rng.gamma(shape=2.2, scale=18.0, size=n_fires),
            "acq_datetime": fire_times,
        }
    )

    rows = []
    for _, w in weather.iloc[::3].iterrows():
        for name, lat, lon in stations:
            fire_feats = compute_upwind_fire_features(
                lat, lon, w["timestamp"], w["wind_speed_10m"], w["wind_direction_10m"], fires_df
            )
            blh = max(float(w["boundary_layer_height"] or 350.0), 80.0)
            ist_h = (w["timestamp"].hour + 5.5) % 24
            rush = (
                1.0
                + 0.45 * np.exp(-0.5 * ((ist_h - 9) / 2.5) ** 2)
                + 0.55 * np.exp(-0.5 * ((ist_h - 21) / 3.0) ** 2)
            )
            local_base = (85.0 * rush) * (400.0 / blh) ** 0.55
            smoke_add = 0.085 * fire_feats["advection_weighted_frp"]
            pm25 = max(18.0, local_base + smoke_add + rng.normal(0, 14.0))
            rows.append(
                {
                    "station_name": name,
                    "lat": lat,
                    "lon": lon,
                    "timestamp": w["timestamp"],
                    "pm25": pm25,
                    **w.drop("timestamp").to_dict(),
                    **fire_feats,
                }
            )
    return add_h3_and_temporal_features(pd.DataFrame(rows))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Delhi-NCR AQI causal attribution model on historical Oct-Nov data."
    )
    parser.add_argument("--start-date", default="2025-10-15")
    parser.add_argument("--end-date", default="2025-11-25")
    parser.add_argument("--max-stations", type=int, default=25)
    parser.add_argument("--firms-csv", type=Path, default=None)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    if args.bootstrap:
        print("Building synthetic bootstrap dataset...")
        df = build_bootstrap_dataset()
    else:
        print("Building historical dataset from OpenAQ v3 + NASA FIRMS + Open-Meteo...")
        df = build_historical_dataset(
            start_date=args.start_date,
            end_date=args.end_date,
            max_stations=args.max_stations,
            firms_csv=args.firms_csv,
            refresh=args.refresh,
        )

    engine = AttributionEngine()
    metrics = engine.train(df, save_path=MODEL_PATH)
    print(f"Model saved to {MODEL_PATH} | Validation Metrics: {metrics}")


if __name__ == "__main__":
    main()
