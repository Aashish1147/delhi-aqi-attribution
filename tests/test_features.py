import pandas as pd
from fastapi.testclient import TestClient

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
