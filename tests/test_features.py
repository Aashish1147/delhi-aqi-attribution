import httpx
import pandas as pd
from fastapi.testclient import TestClient

import app.main as main_module
import scripts.train_pipeline as train_module
import src.ingest as ingest_module
from app.main import app
from src.config import (
    OSM_FALLBACK_BASEMAP_URL,
    get_basemap_config,
    get_carto_basemap_url,
    has_carto_api_key,
)
from src.features import compute_upwind_fire_features, initial_bearing_deg


def test_upwind_cone_alignment():
    """A fire NW of Delhi (Punjab) should register under NW wind (315°) and be 0 under SE wind (135°)."""
    target_time = pd.Timestamp("2025-11-08 16:00:00", tz="UTC")
    fires_df = pd.DataFrame(
        [
            {
                "latitude": 30.5,
                "longitude": 75.5,
                "frp": 100.0,
                "acq_datetime": target_time - pd.Timedelta(hours=12),
            }
        ]
    )

    nw_feats = compute_upwind_fire_features(
        target_lat=28.6139,
        target_lon=77.2090,
        target_time=target_time,
        wind_speed_kmh=15.0,
        wind_dir_deg=315.0,
        fires_df=fires_df,
    )
    se_feats = compute_upwind_fire_features(
        target_lat=28.6139,
        target_lon=77.2090,
        target_time=target_time,
        wind_speed_kmh=15.0,
        wind_dir_deg=135.0,
        fires_df=fires_df,
    )

    assert nw_feats["upwind_fire_count_24h"] == 1
    assert nw_feats["advection_weighted_frp"] > 0.0
    assert se_feats["upwind_fire_count_24h"] == 0
    assert se_feats["advection_weighted_frp"] == 0.0


def test_bearing_cardinal_directions():
    """Verify north bearing is ~0° and east bearing is ~90°."""
    north = initial_bearing_deg(28.0, 77.0, 29.0, 77.0)
    east = initial_bearing_deg(28.0, 77.0, 28.0, 78.0)
    assert abs(north - 0.0) < 1.0 or abs(north - 360.0) < 1.0
    assert abs(east - 90.0) < 1.0


def test_carto_basemap_url_key_handling():
    """Verify CARTO basemap URL appends ?key= only for non-placeholder keys."""
    base_url = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
    assert not has_carto_api_key("")
    assert not has_carto_api_key("your_carto_basemaps_api_key_here")
    assert get_carto_basemap_url("") == base_url
    assert get_carto_basemap_url("your_carto_basemaps_api_key_here") == base_url

    assert has_carto_api_key("test_carto_key_123")
    assert get_carto_basemap_url("test_carto_key_123") == f"{base_url}?key=test_carto_key_123"
    assert (
        get_carto_basemap_url('CARTO_BASEMAPS_API_KEY="test_carto_key_123"')
        == f"{base_url}?key=test_carto_key_123"
    )

    fallback_cfg = get_basemap_config("")
    assert fallback_cfg == {
        "basemap_url": OSM_FALLBACK_BASEMAP_URL,
        "basemap_provider": "osm_fallback",
        "carto_key_configured": False,
    }
    carto_cfg = get_basemap_config("test_carto_key_123")
    assert carto_cfg == {
        "basemap_url": f"{base_url}?key=test_carto_key_123",
        "basemap_provider": "carto",
        "carto_key_configured": True,
    }


def test_health_and_config_endpoints():
    """Verify lightweight /health and /api/config FastAPI endpoints."""
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    body = cfg.json()
    assert "basemap_url" in body
    assert body["basemap_provider"] in {"carto", "osm_fallback"}


def test_open_meteo_falls_back_to_met_no_on_429(monkeypatch):
    """Verify live weather falls back to api.met.no and converts m/s wind to km/h."""
    ingest_module._WEATHER_CACHE.clear()

    def fake_get(url, **kwargs):
        req = httpx.Request("GET", url)
        if "open-meteo.com" in url:
            return httpx.Response(429, request=req)
        return httpx.Response(
            200,
            request=req,
            json={
                "properties": {
                    "timeseries": [
                        {
                            "time": "2026-12-31T10:00:00Z",
                            "data": {
                                "instant": {
                                    "details": {
                                        "wind_speed": 2.5,
                                        "wind_from_direction": 300.0,
                                        "air_temperature": 18.0,
                                        "relative_humidity": 60.0,
                                    }
                                },
                                "next_1_hours": {"details": {"precipitation_amount": 0.2}},
                            },
                        }
                    ]
                }
            },
        )

    monkeypatch.setattr(ingest_module.httpx, "get", fake_get)
    df = ingest_module.fetch_open_meteo_weather()
    assert len(df) == 1
    assert df.loc[0, "wind_speed_10m"] == 9.0  # 2.5 m/s * 3.6
    assert df.loc[0, "wind_direction_10m"] == 300.0
    assert df.loc[0, "precipitation"] == 0.2


def test_live_empty_stations_returns_503_and_cache_works(monkeypatch):
    """Verify empty OpenAQ response returns 503 (not 500) and peak_replay uses TTL cache."""
    main_module._ATTRIBUTION_CACHE.clear()
    client = TestClient(app)

    monkeypatch.setattr(main_module, "fetch_openaq_live_pm25", lambda: pd.DataFrame())
    monkeypatch.setattr(main_module, "fetch_nasa_firms_fires", lambda day_range=2: pd.DataFrame())
    monkeypatch.setattr(
        main_module,
        "fetch_open_meteo_weather",
        lambda **kwargs: pd.DataFrame(
            [
                {
                    "wind_speed_10m": 6.0,
                    "wind_direction_10m": 300.0,
                    "boundary_layer_height": 200.0,
                    "temperature_2m": 18.0,
                    "relative_humidity_2m": 50.0,
                    "precipitation": 0.0,
                    "timestamp": pd.Timestamp("2026-12-31 10:00:00", tz="UTC"),
                }
            ]
        ),
    )

    live_resp = client.get("/api/attribution?mode=live")
    assert live_resp.status_code == 503

    calls = {"count": 0}

    def counting_peak_weather(**kwargs):
        calls["count"] += 1
        raise httpx.ConnectError("simulated archive outage")

    monkeypatch.setattr(main_module, "fetch_open_meteo_weather", counting_peak_weather)
    p1 = client.get("/api/attribution?mode=peak_replay")
    p2 = client.get("/api/attribution?mode=peak_replay")
    assert p1.status_code == 200
    assert p2.status_code == 200
    assert calls["count"] == 1  # second request served from TTL cache


def test_normalize_firms_and_historical_feature_join():
    """Verify FIRMS normalization drops low confidence and historical join builds features."""
    raw_firms = pd.DataFrame(
        [
            {"latitude": 30.5, "longitude": 75.5, "frp": 95.0, "acq_date": "2025-11-08", "acq_time": 400, "confidence": "n"},
            {"latitude": 30.6, "longitude": 75.6, "frp": 12.0, "acq_date": "2025-11-08", "acq_time": 500, "confidence": "l"},
        ]
    )
    fires = ingest_module.normalize_firms_df(raw_firms)
    assert len(fires) == 1
    assert fires.loc[0, "acq_datetime"] == pd.Timestamp("2025-11-08 04:00:00", tz="UTC")

    ts = pd.Timestamp("2025-11-08 16:00:00", tz="UTC")
    stations = pd.DataFrame(
        [{"station_name": "Test Station", "lat": 28.6139, "lon": 77.2090, "pm25": 240.0, "timestamp": ts}]
    )
    weather = pd.DataFrame(
        [
            {
                "wind_speed_10m": 12.0,
                "wind_direction_10m": 315.0,
                "boundary_layer_height": 200.0,
                "temperature_2m": 19.0,
                "relative_humidity_2m": 50.0,
                "precipitation": 0.0,
                "timestamp": ts,
            }
        ]
    )
    feat_df = train_module._build_historical_features(stations, weather, fires)
    assert len(feat_df) == 1
    assert feat_df.loc[0, "upwind_fire_count_24h"] == 1
    assert feat_df.loc[0, "advection_weighted_frp"] > 0.0
