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
from src.ingest import fetch_open_meteo_weather
from src.model import AttributionEngine


def build_bootstrap_dataset() -> pd.DataFrame:
    """
    Pulls REAL historical Oct-Nov Open-Meteo weather for Delhi and pairs it with
    Delhi-NCR stations & Punjab/Haryana fire episodes to bootstrap the pipeline.
    Replace with OpenAQ historical + NASA FIRMS archive CSVs for production weights.
    """
    weather = fetch_open_meteo_weather(
        start_date="2025-10-15", end_date="2025-11-25"
    )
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

    df = pd.DataFrame(rows)
    return add_h3_and_temporal_features(df)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    print("Building dataset & engineering H3 + back-trajectory features...")
    df = build_bootstrap_dataset()
    engine = AttributionEngine()
    metrics = engine.train(df, save_path=MODEL_PATH)
    print(f"Model saved to {MODEL_PATH} | Validation Metrics: {metrics}")
