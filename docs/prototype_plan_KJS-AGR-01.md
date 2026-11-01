# Prototype Plan — AI Irrigation Advisory System (KJS-AGR-01)
### "No hardware, no dataset yet" version — build with GEE + public data + simulation

---

## 1. Reframe: what a prototype actually needs to prove

The full use case has 11 AI models, IoT hardware, GIS plot digitization, and 25,000 farmers. A prototype cannot (and shouldn't) build all of that. Its job is to prove the **core loop**:

```
Field/plot location → Pull real environmental data (satellite + weather)
→ Estimate soil moisture / crop water need → Predict "irrigate or not, how much, when"
→ Turn that into a plain-language farmer advisory → Show it on a dashboard
```

Everything else (real IoT sensors, real farmer database, pump automation, 25k-scale infra) is Phase 2+. We simulate what we don't have and use real satellite/weather data for what we can get for free.

**Target demo:** Pick 1–3 real sugarcane-growing locations (e.g., in Karnataka/Maharashtra sugar belt — Sameerwadi is a real place we can use as the demo coordinates), pull real data for them, run the models, and show a working dashboard with a Kannada/Marathi/English advisory sentence like *"Irrigate tomorrow morning for 2.5 hours."*

---

## 2. Data acquisition strategy (the part you're missing hardware/dataset for)

Since there's no sensor network or labeled dataset yet, replace each missing input with the closest free equivalent:

| Needed input (per original spec) | No-hardware substitute | Source |
|---|---|---|
| Soil moisture (sensor) | Satellite-derived soil moisture proxy | **Google Earth Engine**: NASA `SMAP` (`NASA_USDA/HSL/SMAP10KM_soil_moisture`), or Sentinel-1 SAR backscatter as a moisture proxy |
| Crop health / growth stage (sensor/manual) | Vegetation indices | GEE: **Sentinel-2** (`COPERNICUS/S2_SR_HARMONIZED`) → compute NDVI, NDMI, NDWI |
| Evapotranspiration / crop water demand | ET products | GEE: **MODIS MOD16A2** (8-day ET), or FAO-56 Penman-Monteith calculated manually from weather data |
| Rainfall (sensor/forecast) | Satellite rainfall estimate + forecast API | GEE: **CHIRPS daily rainfall**; live forecast: **Open-Meteo API** (free, no key) or **NASA POWER API** |
| Weather (temp, humidity, wind) | Reanalysis + forecast | **NASA POWER API** (historical, free, no signup) + **Open-Meteo** (forecast) |
| Plot boundaries / geofencing | Manually digitize 2–3 demo plots | Draw polygons in GEE code editor / QGIS around real sugarcane fields near Sameerwadi, Karnataka using satellite basemap |
| Soil type / soil report | Public soil maps | **Bhuvan (ISRO)** soil data, or **SoilGrids** (global, free API) |
| Farmer/farm records | Synthetic data | Generate a small synthetic CSV (50–100 fake farmer/plot records) to simulate the farmer database |
| IoT sensor readings (live) | Simulated sensor stream | Python script that generates plausible soil-moisture/temperature values (with noise) at intervals, standing in for a real sensor — clearly labeled as "simulated" in the demo |
| Historical yield data | Public/academic datasets | Search **ICRISAT**, **data.gov.in** (Ministry of Agriculture), **Kaggle "sugarcane yield"** datasets, or state agriculture department reports |

**Key point for your report/demo:** be explicit that satellite + reanalysis data is real and free, while the *sensor layer* and *farmer database* are simulated stand-ins until KIAAR/GBL hand over actual sensor and farm data. This is a legitimate and common approach for agri-tech prototypes.

---

## 3. Simplified system architecture for the prototype

```
┌─────────────────────────────────────────────────────────────┐
│  DATA LAYER                                                  │
│  - GEE Python API (satellite: NDVI/NDMI, SMAP, CHIRPS, MODIS)│
│  - NASA POWER / Open-Meteo (weather + forecast)              │
│  - Synthetic sensor simulator (Python, cron-like loop)        │
│  - Synthetic farmer/plot CSV or SQLite table                  │
└───────────────────────┬───────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  PROCESSING / FEATURE ENGINEERING                             │
│  - Pull & align time series per plot (daily)                  │
│  - Compute NDVI, NDMI, ET, rainfall deficit, soil-moisture     │
│    trend, days-since-last-irrigation                          │
└───────────────────────┬───────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  AI / MODEL LAYER (simplified but real)                       │
│  1. Water-balance model → next irrigation date + duration      │
│  2. Water-stress classifier (rule-based/ML on NDVI+NDMI+ET)    │
│  3. Rainfall-adjusted recommendation (skip if rain forecast)   │
│  4. Yield-risk flag (simple threshold or small regression)     │
│  5. LLM advisory generator (Claude/GPT API) → farmer language  │
└───────────────────────┬───────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  PRESENTATION LAYER                                            │
│  - Dashboard (Streamlit or React) showing map, plot status,    │
│    irrigation advisory, charts (soil moisture/ET/rainfall)     │
│  - Optional: simple chatbot for Q&A using the LLM              │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Mapping the 11 original AI models → prototype-feasible versions

| Original model | Prototype version (buildable now) |
|---|---|
| Next Irrigation Date Prediction | Water-balance approach: track cumulative ET − rainfall − last soil moisture; threshold-based date output. Later upgrade to ML regression once real data exists. |
| Irrigation Duration Prediction | Simple formula from soil-moisture deficit and known sugarcane crop coefficient (Kc) by growth stage |
| Crop Water Requirement Prediction | FAO-56 Penman-Monteith ET₀ × Kc (standard, well-documented, computable from weather API data) |
| Water Stress Probability Model | Rule-based / logistic regression on NDVI, NDMI, days-since-rain (train on synthetic + literature thresholds initially) |
| Rainfall-Adjusted Recommendation | If forecast rainfall (Open-Meteo) > threshold in next 48h → suppress/delay irrigation advisory |
| Yield Loss Prediction | Simple heuristic tied to cumulative stress-days (real ML version needs real yield data — flag as future work) |
| Pump Scheduling Optimization | Skip or mock — needs real electricity-availability data; can simulate a "power window" input |
| Fertigation Recommendation | Rule-based table by crop stage + NDVI trend (from agronomy literature, cite KIAAR guidelines if available) |
| Disease/Water Stress Forecasting | Out of scope for prototype — mention as future model |
| Yield Prediction Model | Out of scope — needs historical yield dataset |
| LLM-Based Advisory Generation | **Fully buildable now** — use Claude/GPT API to turn model outputs into a 1–2 line multilingual farmer message |

This mapping is honest scoping: 6 of 11 models are realistically prototype-able with public data now; the rest need real farm/sensor/yield data from KIAAR/GBL and should be marked "Phase 2" in your submission.

---

## 5. Tech stack recommendation

| Layer | Tool |
|---|---|
| Satellite data | Google Earth Engine (Python API `earthengine-api`), or GEE JavaScript code editor for quick prototyping |
| Weather/forecast | Open-Meteo API, NASA POWER API (both free, no key needed for Open-Meteo) |
| Backend/glue | Python (pandas, numpy, scikit-learn for the stress classifier) |
| Storage | SQLite or a simple CSV/Parquet store for the prototype (Postgres later) |
| LLM advisory | Claude API (or any LLM API) — prompt with structured JSON of model outputs, get back farmer-friendly text in English/Kannada/Marathi/Hindi |
| Dashboard | Streamlit (fastest to build) or a React + Leaflet/Mapbox map if you want a more "product" feel |
| Hosting for demo | Local machine / Streamlit Community Cloud / any free tier is enough for a college demo |

---

## 6. Suggested task split (mapped to your listed departments)

| Team | Prototype task |
|---|---|
| AI & DS / CE / IT | GEE data pulls, feature engineering, water-balance + stress models, LLM integration |
| ECE/EXTC/CCE (if involved) | Design the *simulated* sensor module (even a mock JSON generator counts as "IoT layer" for the demo) — or scope real IoT for Phase 2 only |
| CSBS | Dashboard UX, farmer workflow screens, advisory presentation |
| All | Write up the "Phase 1 (prototype) vs Phase 2 (real deployment)" scoping clearly for the report — this is expected and looks credible, not incomplete |

---

## 7. Suggested timeline (4–6 week prototype sprint)

| Week | Milestone |
|---|---|
| 1 | Set up GEE account/API access; pick 2–3 real demo plot coordinates near Sameerwadi/sugar belt; pull first NDVI/NDMI/SMAP/CHIRPS time series |
| 2 | Pull weather/forecast data; compute ET₀ and water balance; build first rule-based irrigation-date/duration logic |
| 3 | Build water-stress classifier; integrate rainfall-adjustment logic; generate synthetic sensor + farmer data for completeness |
| 4 | Integrate LLM for advisory generation (multilingual); build Streamlit dashboard with map + charts + advisory |
| 5 | Testing, tuning thresholds against agronomy literature/KIAAR guidelines if available, polish UI |
| 6 | Buffer + prepare demo narrative + document Phase 2 roadmap for full deployment |

---

## 8. What the demo should show end-to-end

1. Map with 2–3 real sugarcane plots (polygon or point) near Sameerwadi.
2. For a selected plot: current NDVI/NDMI trend chart, soil-moisture proxy trend, rainfall forecast.
3. Model output: "Water stress: Low/Medium/High", "Next irrigation: tomorrow, 6 AM, for 2.5 hrs".
4. LLM-generated advisory sentence in English + one regional language.
5. A toggle showing "this is where real IoT sensor data would replace the satellite proxy" — this demonstrates you understand the upgrade path, which is exactly what evaluators want to see in a prototype built without real hardware.

---

## 9. Risks / things to flag honestly in your report

- Satellite-derived soil moisture (SMAP, 9–10 km resolution) is coarse compared to a real in-field sensor — good enough for a prototype, not for final precision irrigation.
- Without real yield/labeled irrigation data, the ML models are rule-based/statistical approximations, not trained predictive models yet — call this out rather than overclaiming "AI-trained model" in the report.
- Cloud cover can gap Sentinel-2 optical data for days — Sentinel-1 SAR (cloud-penetrating) is a useful backup for soil moisture during monsoon.
- GEE has usage limits on the free tier — fine for prototype scale (a few plots), would need Earth Engine's commercial/institutional access for 25,000-farm scale.

---

## 10. Immediate next steps

1. Get a Google Earth Engine account (free, needs a Google account + short approval) — do this first, it's the long-pole item.
2. Pick real demo coordinates (I can help pull satellite imagery/boundaries for Sameerwadi, Karnataka once you confirm exact plot locations, or we can start with representative coordinates in that region).
3. Decide dashboard tool (Streamlit = fastest for a working demo in a few days; React = more polished but slower).
4. I can help you write the actual GEE Python scripts (NDVI/NDMI/SMAP/CHIRPS pulls), the water-balance/stress model code, the LLM advisory prompt, and the Streamlit dashboard — just say which piece to start with.
