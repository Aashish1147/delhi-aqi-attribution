---
title: Delhi-NCR AQI & Crop-Burning Attribution Engine
emoji: 🌫️
colorFrom: red
colorTo: indigo
sdk: docker
app_port: 7860
---

# Delhi-NCR Hyperlocal Air Quality & Crop-Burning Attribution Engine

A spatiotemporal causal attribution engine that separates **upwind agricultural stubble burning** (Punjab/Haryana) from **local traffic, industrial emissions, and winter boundary-layer trapping** across Delhi-NCR.

- **Live Interactive Map:** https://delhi-aqi-attribution.onrender.com
- **Interactive API Docs (Swagger):** https://delhi-aqi-attribution.onrender.com/docs
- **Executed EDA & TreeSHAP Notebook:** [notebooks/01_eda_backtrajectory.ipynb](notebooks/01_eda_backtrajectory.ipynb)

*(Note: hosted on Render's free tier, so the first visit after 15 minutes of inactivity may take ~50 seconds to wake up.)*

## Key Features
- **Live Multi-API Ingestion:** Aggregates real-time CPCB/DPCC PM2.5 readings via **OpenAQ v3**, active VIIRS 375m fire hotspots via **NASA FIRMS**, and hourly wind/boundary-layer fields via **Open-Meteo** (with automatic `api.met.no` fallback on `429` rate limits and 15-minute TTL caching).
- **Uber H3 Spatial Indexing:** Maps sensor telemetry onto **H3 Resolution 7** hexagonal grids (~5.16 km² per cell) for uniform spatial neighborhoods.
- **Physics-Informed Wind Back-Trajectory:** Weights upwind Fire Radiative Power (FRP) by angular plume alignment, inverse-distance dispersion, and wind-speed transit lag.
- **Causal Counterfactual Attribution + TreeSHAP:** Evaluates `do(F_fire = 0)` on a monotonically constrained **LightGBM** model to estimate the exact % of PM2.5 attributable to crop burning vs. local sources.
- **Interactive Dark-Mode Map:** Built with **FastAPI** + **Leaflet** + **CARTO Dark Matter**, featuring **Live Feed**, **Nov Smog Peak Replay** (real Nov 8, 2025 FIRMS fire plumes), and a real-time attribution summary & legend overlay.

## Historical Training Data & Evaluation
- **Dataset (`2025-10-15` to `2025-11-25`):** `22,633` OpenAQ v3 hourly PM2.5 station observations (`25` Delhi-NCR stations), `11,419` NASA FIRMS `VIIRS_SNPP_SP` fire hotspots, and `1,008` Open-Meteo archive weather hours.
- **Chronological Split Validation (80/20):** `val_mae = 49.85 µg/m³`, `val_r2 = 0.357` on held-out late-November observations.

## Quickstart (Local)
```bash
git clone https://github.com/Aashish1147/delhi-aqi-attribution.git
cd delhi-aqi-attribution
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env
# Add your OPENAQ_API_KEY, NASA_FIRMS_MAP_KEY, and CARTO_BASEMAPS_API_KEY to .env

python scripts/train_pipeline.py
uvicorn app.main:app --reload
```
- **Dashboard:** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`

## Testing & Linting
```bash
ruff check src app scripts tests
pytest -v
```

## Deployment (Render Free Docker)
1. Push this repository to GitHub (`render.yaml` and `Dockerfile` are preconfigured for Render's free Docker tier).
2. In [Render](https://dashboard.render.com/), choose **New + → Blueprint** (or **Web Service** → Docker) and connect your GitHub repository.
3. Add your secrets as environment variables: `OPENAQ_API_KEY`, `NASA_FIRMS_MAP_KEY`, and `CARTO_BASEMAPS_API_KEY`.

## Architecture
`OpenAQ v3 + NASA FIRMS + Open-Meteo` → `H3 Res-7 & Wind Back-Trajectory Engine` → `Monotonic LightGBM (Counterfactual + TreeSHAP)` → `FastAPI + Leaflet H3 Choropleth`
