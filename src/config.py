import os
from urllib.parse import quote

from dotenv import load_dotenv

load_dotenv()

OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "").strip()
NASA_FIRMS_MAP_KEY = os.getenv("NASA_FIRMS_MAP_KEY", "").strip()
CARTO_BASEMAPS_API_KEY = os.getenv("CARTO_BASEMAPS_API_KEY", "").strip()

# Delhi-NCR bounding box: [min_lon, min_lat, max_lon, max_lat]
DELHI_BBOX = (76.80, 28.35, 77.55, 28.90)
DELHI_CENTER = (28.6139, 77.2090)

# Upwind agricultural belt (Punjab, Haryana, West UP, Delhi-NCR)
FIRE_BBOX = "73.5,27.5,78.5,32.5"  # west,south,east,north

H3_RESOLUTION = 7  # ~5.16 km^2 per hex
MODEL_PATH = "models/lgbm_attribution.joblib"

CARTO_DARK_BASEMAP_URL = (
    "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
)
OSM_FALLBACK_BASEMAP_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"


def has_carto_api_key(api_key: str | None = None) -> bool:
    """Return True when a non-placeholder CARTO Basemaps API key is configured."""
    key = (CARTO_BASEMAPS_API_KEY if api_key is None else api_key).strip()
    return bool(key) and not key.startswith("your_")


def get_carto_basemap_url(api_key: str | None = None) -> str:
    """Build the CARTO Dark Matter tile URL, appending ?key= when configured."""
    key = (CARTO_BASEMAPS_API_KEY if api_key is None else api_key).strip()
    if has_carto_api_key(key):
        return f"{CARTO_DARK_BASEMAP_URL}?key={quote(key, safe='')}"
    return CARTO_DARK_BASEMAP_URL


def get_basemap_config(api_key: str | None = None) -> dict:
    """Return authenticated CARTO basemap config or OpenStreetMap fallback if unconfigured."""
    if has_carto_api_key(api_key):
        return {
            "basemap_url": get_carto_basemap_url(api_key),
            "basemap_provider": "carto",
            "carto_key_configured": True,
        }
    return {
        "basemap_url": OSM_FALLBACK_BASEMAP_URL,
        "basemap_provider": "osm_fallback",
        "carto_key_configured": False,
    }
