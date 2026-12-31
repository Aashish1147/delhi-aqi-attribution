# Delhi-NCR Hyperlocal Air Quality & Crop-Burning Attribution Engine

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://delhi-aqi-attribution.onrender.com)
[![CI Pipeline](https://github.com/Aashish1147/delhi-aqi-attribution/actions/workflows/ci.yml/badge.svg)](https://github.com/Aashish1147/delhi-aqi-attribution/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Causal%20%2B%20TreeSHAP-orange)](https://lightgbm.readthedocs.io/)

A **spatiotemporal causal attribution engine** that separates **upwind agricultural stubble burning** (Punjab & Haryana) from **local Delhi-NCR emissions and winter meteorological trapping** across **Uber H3 Resolution 7** hexagonal cells.

| Resource | Link |
| :--- | :--- |
| **Live Interactive Map UI** | https://delhi-aqi-attribution.onrender.com |
| **Interactive API Docs (Swagger)** | https://delhi-aqi-attribution.onrender.com/docs |
| **Service Health Check** | https://delhi-aqi-attribution.onrender.com/health |
| **Executed EDA & TreeSHAP Notebook** | [notebooks/01_eda_backtrajectory.ipynb](notebooks/01_eda_backtrajectory.ipynb) |

> **Note:** Hosted on Render's free Docker tier — if the service has spun down after 15 minutes of inactivity, the first page load takes ~50 seconds to wake up.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["1. Multi-Source Telemetry (src/ingest.py)"]
        OAQ["OpenAQ v3<br/>CPCB / DPCC PM2.5<br/>(Concurrent Station Fetch)"]
        FIRMS["NASA FIRMS VIIRS<br/>375m Active Fire Hotspots<br/>(NRT Live / SP Archive)"]
        MET["Open-Meteo Weather<br/>Wind + BLH + Temp + RH<br/>(api.met.no Fallback on 429)"]
    end

    subgraph Physics ["2. Spatial & Physics Engine (src/features.py)"]
        H3["Uber H3 Res-7 Grid<br/>(~5.16 km² Hexagons)"]
        CONE["Upwind Back-Trajectory Cone<br/>(Δα ≤ 40°, d ≤ 500 km, τ ≈ d/v)"]
        DIURNAL["Diurnal & Ventilation Features<br/>(IST sin/cos, u/v Wind, v × BLH)"]
    end

    subgraph Causal ["3. Causal ML + Explainability (src/model.py)"]
        LGBM["Monotonic LightGBM<br/>(+1 Constraints on Fire Features)"]
        CF["Counterfactual Inference<br/>do(F_fire = 0) vs. Actual"]
        SHAP["TreeSHAP Decomposition<br/>Fire vs. Weather Trap vs. Local"]
    end

    subgraph Serving ["4. Serving & Visualization (app/)"]
        API["FastAPI Server<br/>15-min TTL Cache<br/>(/api/attribution, /api/config)"]
        UI["Leaflet + CARTO Dark Matter<br/>H3 Choropleth + Fire Markers<br/>(OSM Dark Fallback)"]
    end

    OAQ --> H3
    FIRMS --> CONE
    MET --> CONE
    MET --> DIURNAL
    H3 --> LGBM
    CONE --> LGBM
    DIURNAL --> LGBM
    LGBM --> CF
    LGBM --> SHAP
    CF --> API
    SHAP --> API
    API --> UI
```

---

## Why Causal Attribution Instead of Forecasting?

Standard AQI projects predict future PM2.5 from lagged PM2.5 time series, which only answers *what* will happen — not *why*. This system isolates three distinct physical drivers:

1. **Spatial Indexing (Uber H3 Resolution 7):** Every CPCB/DPCC/IMD monitor maps to an H3 Res-7 hexagon (`~5.16 km²`) for uniform spatial neighborhoods (`hex_lat`, `hex_lon`).
2. **Physics-Informed Wind Back-Trajectory (`src/features.py`):**
   - Computes the great-circle distance $d_{i,f}$ and forward compass bearing from each Delhi receptor $i$ to every NASA FIRMS fire $f$ within the prior $0.5\text{–}48\text{ hours}$ and $500\text{ km}$.
   - Selects fires inside the upwind cone ($\Delta\alpha_{i,f} \le 40^\circ$ around meteorological `wind_direction_10m`) and weights Fire Radiative Power ($\text{FRP}_f$) by angular alignment, distance dispersion, and wind-speed transit-time alignment ($\tau = d_{i,f} / \max(v, 3.0)$):
   $$\text{AdvectionFRP}(i, t) = \sum_{f \in \text{upwind}} \text{FRP}_f \cdot \cos(\Delta\alpha_{i,f}) \cdot \frac{1}{1 + d_{i,f}/100} \cdot \exp\left(-\frac{(\Delta t_f - d_{i,f}/v_{\text{eff}})^2}{2 \cdot 8^2}\right)$$
3. **Separating Stagnant Trapping from Smoke (`src/model.py`):**
   - Includes `boundary_layer_height` and `ventilation_coeff` ($v \times \text{BLH}$) alongside monotonic `+1` constraints on all 5 fire features (`upwind_frp_6h`, `upwind_frp_24h`, `upwind_frp_48h`, `upwind_fire_count_24h`, `advection_weighted_frp`).
   - Evaluates two worlds at inference:
     - **Observed World:** $\hat{y}_{\text{actual}} = f(F_{\text{fire}}, F_{\text{local}}, F_{\text{met}})$
     - **Counterfactual World:** $\hat{y}_{\text{no\_fire}} = f(\mathbf{0}, F_{\text{local}}, F_{\text{met}})$
   - Reports stubble-burning share $\max(0, \hat{y}_{\text{actual}} - \hat{y}_{\text{no\_fire}}) / \hat{y}_{\text{actual}}$ cross-checked by grouped **TreeSHAP** values (`shap_fire`, `shap_met_trapping`, `shap_local_diurnal`).

---

## Historical Training Data & Empirical Insights

Trained chronologically (`80/20` split) on **real Oct 15 – Nov 25, 2025** telemetry (`scripts/train_pipeline.py`):
- **Air Quality:** `22,633` OpenAQ v3 hourly PM2.5 station observations across `25` Delhi-NCR monitors (`5.0 <= pm25 <= 700.0`)
- **Fire Hotspots:** `11,419` science-quality NASA FIRMS `VIIRS_SNPP_SP` hotspots (`2025-10-13` – `2025-11-25` for 48h lags)
- **Meteorology:** `1,008` Open-Meteo archive weather hours (`val_mae = 49.85 µg/m³`, `val_r2 = 0.357` on held-out late-Nov dates)

| Daily Time Series & Lag Correlations | Boundary-Layer Trapping vs. Smoke | Global TreeSHAP Feature Importance |
| :---: | :---: | :---: |
| ![Daily PM2.5 vs Advection FRP](docs/images/eda_timeseries_corr.png) | ![BLH vs Smoke](docs/images/blh_vs_smoke.png) | ![Global TreeSHAP](docs/images/treeshap_importance.png) |

Notice that `advection_weighted_frp` ranks **#3 globally** in TreeSHAP (`mean |SHAP| ≈ 12 µg/m³`), outperforming raw unweighted fire counts by accounting for wind direction, distance dispersion, and plume travel lag.

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Interactive Leaflet dark-mode map with summary card, legend, and station TreeSHAP popups |
| `GET /api/attribution?mode=live` | Live OpenAQ v3 + NASA FIRMS NRT + live weather H3 GeoJSON attribution (15-min TTL cache) |
| `GET /api/attribution?mode=peak_replay` | Nov 8, 2025 smog episode replay using 700 real Nov 6–8 VIIRS fire hotspots (`data/nov8_peak_fires.csv`) |
| `GET /api/config` | Returns authenticated CARTO Dark Matter URL (or dark OpenStreetMap fallback if unconfigured) |
| `GET /health` | Lightweight liveness check (`{"status": "ok"}`) |
| `GET /docs` | Interactive OpenAPI / Swagger UI |

---

## Repository Structure

```text
delhi-aqi-attribution/
├── .github/workflows/ci.yml        # GitHub Actions (ruff lint + pytest)
├── app/
│   ├── main.py                     # FastAPI server, 15m TTL cache, GeoJSON attribution API
│   └── static/index.html           # Leaflet + CARTO map, summary panel, legend & SHAP popups
├── data/
│   └── nov8_peak_fires.csv         # Real Nov 6–8, 2025 NASA VIIRS fire snapshot for Peak Replay
├── docs/images/                    # Exported EDA & TreeSHAP charts rendered in README
├── models/lgbm_attribution.joblib  # Trained monotonic LightGBM attribution model
├── notebooks/
│   └── 01_eda_backtrajectory.ipynb # Executed EDA & TreeSHAP validation notebook
├── scripts/train_pipeline.py       # Historical OpenAQ + NASA FIRMS + Open-Meteo training pipeline
├── src/
│   ├── config.py                   # Bounding boxes, H3 config, defensive env normalization
│   ├── ingest.py                   # Concurrent OpenAQ v3, FIRMS NRT/SP, Open-Meteo + met.no fallback
│   ├── features.py                 # H3 v4 indexing, upwind back-trajectory physics, ventilation
│   └── model.py                    # Monotonic LightGBM + counterfactual do(F_fire=0) + TreeSHAP
├── tests/test_features.py          # Unit tests (geometry, endpoints, cache, fallback, historical join)
├── Dockerfile                      # Non-root UID 1000 container for Render / Docker hosting
├── pyproject.toml                  # pytest pythonpath configuration
└── render.yaml                     # Render Free Docker Blueprint spec
```

---

## Quickstart (Local)

```bash
git clone https://github.com/Aashish1147/delhi-aqi-attribution.git
cd delhi-aqi-attribution
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env
# Add OPENAQ_API_KEY, NASA_FIRMS_MAP_KEY, and CARTO_BASEMAPS_API_KEY to .env

# Train on historical Oct–Nov OpenAQ + NASA FIRMS + Open-Meteo data
python scripts/train_pipeline.py

# Launch FastAPI dashboard
uvicorn app.main:app --reload
```
- **Dashboard:** `http://127.0.0.1:8000`
- **API Docs:** `http://127.0.0.1:8000/docs`

### Testing & Linting
```bash
ruff check src app scripts tests
pytest -v
```
