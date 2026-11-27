# skip-prediction-platform

Predicting whether I'll skip a song — and keeping that model healthy as my taste changes.

An end-to-end MLOps platform built on my own Spotify listening history: ingestion, data layers, feature store, training, serving and drift monitoring.

> Not affiliated with Spotify.

## Why this project

Most Spotify ML projects cluster songs by audio features (danceability, energy, valence). That's no longer possible: since November 2024, new apps can't access `/audio-features`, `/audio-analysis`, `/recommendations` or `/related-artists`, and the February 2026 changes removed more fields. This project is designed around what is still available:

- **Extended Streaming History**, the export you can request from Spotify (Account → Privacy). It covers years of plays with timestamps, `ms_played`, `reason_start`/`reason_end`, shuffle and device.
- **Web API**: `/me/player/recently-played`, `/me/top/{type}` and `/me/tracks`, used for continuous ingestion.

**The ML problem:** predict whether a track will be skipped, given the listening context. The label comes from the data itself, so nothing has to be annotated by hand. My taste also changes over time, so the data drifts for real. That drift is what makes the MLOps side useful: monitor the model, detect when it degrades, retrain it, and promote the new model only if it beats the current one.

## Architecture

```mermaid
flowchart LR
    A[Extended Streaming<br/>History export] --> B[(Bronze<br/>raw JSON)]
    API[Spotify Web API<br/>recently-played] -->|scheduled job| B
    B --> S[(Silver<br/>typed Parquet)]
    S --> G[(Gold<br/>labels + features)]
    G --> FS[Feature store<br/>Feast]
    FS --> T[Training<br/>LightGBM + MLflow]
    T --> R[Model registry]
    R --> SV[Serving<br/>FastAPI + Docker]
    SV --> M[Monitoring<br/>Evidently]
    M -->|drift detected| T
    SV --> D[Demo<br/>Streamlit]
```

| Layer | Stack | Status |
| --- | --- | --- |
| Ingestion (export + API) | Python, Spotipy | ✅ done |
| Storage (bronze → silver → gold) | Parquet + DuckDB | ✅ done |
| Exploratory analysis | Jupyter, DuckDB, matplotlib | ✅ done |
| Infrastructure | Docker Compose (local, zero cost) | ⬜ planned |
| Data quality | Pandera / Soda Core | ⬜ planned |
| Transformation | dbt-duckdb | ⬜ planned |
| Feature store | Feast | ⬜ planned |
| Training & experiments | LightGBM, MLflow, Optuna | ⬜ planned |
| Serving | FastAPI + Docker | ⬜ planned |
| Orchestration | Prefect | ⬜ planned |
| Monitoring & retraining | Evidently, Prometheus + Grafana | ⬜ planned |
| CI/CD | GitHub Actions + GitHub Container Registry | ⬜ planned |
| Demo | Streamlit | ⬜ planned |

### MLOps infrastructure: Docker only, no cloud bill

The whole platform runs locally with `docker compose`. There's no paid cloud service: each managed component is replaced by an open-source container that plays the same role. That makes the stack reproducible on any machine, and moving to a cloud later only changes configuration, not code.

| Service (container) | Role | Stands in for |
| --- | --- | --- |
| `postgres` | Metadata store for MLflow and Prefect | Managed database (RDS / Cloud SQL) |
| `minio` | S3-compatible object storage for data layers and model artifacts | S3 / GCS |
| `mlflow` | Experiment tracking + model registry (`champion` / `challenger` aliases) | Managed MLflow / SageMaker / Vertex AI |
| `prefect-server` + `prefect-worker` | Scheduled flows: ingestion, feature refresh, retraining | Managed Airflow / Prefect Cloud |
| `trainer` | One-off container that trains, evaluates and registers a model | Managed training jobs |
| `api` | FastAPI service loading the `champion` model from the registry | Cloud Run / ECS / SageMaker endpoint |
| `prometheus` + `grafana` | Service metrics and drift dashboards | CloudWatch / Cloud Monitoring |
| `streamlit` | Public demo on synthetic data | Hosted app |

Compose profiles keep it light: `core` (postgres, minio, mlflow) is enough for training, and `serving`, `orchestration` and `monitoring` are switched on only when needed.

**CI/CD on free tiers.** GitHub Actions is free for public repositories and includes 2,000 minutes/month for private ones.
- **CI**, on every pull request: lint (ruff), unit tests (pytest), data-contract tests on a synthetic sample, `docker compose config` validation and image builds.
- **CD**, on a version tag: build and push images to GitHub Container Registry. "Deploying" means `docker compose pull && docker compose up -d` on whatever machine hosts the stack.
- **Model CD**, inside the platform: a retraining flow registers a `challenger` model, compares it with the `champion` on the most recent period, and moves the alias only if the challenger wins.

## Findings so far

**The export's `skipped` field can't be used as a label.** Across eleven years of history, it behaves like this:

| Year | `skipped = true` | ended by next button (`fwdbtn`) | played < 30s |
| --- | --- | --- | --- |
| 2017–2021 | **0%** | 39–48% | 37–47% |
| 2022 | 8.8% | 39.8% | 41.0% |
| 2023–2026 | 42–47% | 24–33% | 28–35% |

Spotify didn't fill the field for five years and seems to have changed what it means in 2023. A model trained on it would learn Spotify's logging history instead of my behavior. The label is therefore derived from `reason_end` and `ms_played`, which are consistent across all years. The raw field is kept as `skipped_raw` only for reference.

**`ts` in the export is when a play *ended*, not when it started.** The silver layer derives `started_at = ended_at - ms_played`, which session-based features depend on.

**Most skips are browsing, not judgments.** Half of the plays ended by the next button lasted under 2 seconds, and 84% of those sub-2s skips happen in runs of two or more. That's flipping through tracks to find something. It has two consequences for the model:
- Skip momentum is the strongest signal. After one skip, the skip rate goes from 19% to 75%.
- A model can look excellent by learning nothing but "keep skipping". So every model is compared with a *repeat-last-action* baseline and also evaluated on "first decision" plays, the ones with no skip right before them.

**There's signal beyond momentum.** Artist familiarity (65% skip rate on a first listen vs 33% for artists with 1,000+ prior plays), shuffle (50% vs 37%), device (tablet 61%, desktop 33%) and hour of day (28% at 5 a.m. vs 48% at 9 a.m.) all move the skip rate.

**Taste drift is real.** The monthly skip rate went from about 60% (2018) to about 20% (2025) and back to about 40% (2026). Only 15–43% of each year's top-50 artists were also in the previous year's top 50. Splits are therefore strictly temporal, and monitoring targets the skip rate and the artist-familiarity distribution.

**How a track started says a lot.** `reason_start` mostly repeats how the previous track ended. A track reached with the next button is skipped 83.5% of the time, and one I picked from a list only 2.9%. That's a legitimate feature, since the app knows how a track started, but it carries much of the momentum signal. So models are also compared with a `reason_start`-only baseline.

**The label can't see click-skips.** Switching tracks by clicking another song ends the current one as `endplay`, not as a button skip: 83% of `endplay` plays are followed by a `clickrow` start. Label A only sees skips made with the buttons. Measuring how much this matters is left for after the first model.

Details are in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb). Its outputs are stripped from the repository for privacy, so run it locally to see the charts.

## Project structure

```
src/
  ingestion/
    spotify_client.py     # shared OAuth client (Spotipy)
    auth_check.py         # sanity check: authenticates and calls each endpoint
    recently_played.py    # incremental job: recently-played → bronze (cursor-based)
  transform/
    build_silver_plays.py # bronze export → data/silver/plays.parquet (DuckDB)
    build_gold.py         # silver → data/gold/training_set.parquet: label + point-in-time features
tests/
  test_build_gold.py      # leakage and feature tests on synthetic plays (pytest)
docs/superpowers/         # design specs and implementation plans
notebooks/
  01_eda.ipynb            # exploratory analysis: data quality, label definition, signal, drift
  02_listening_insights.ipynb  # personal analytics: top artists/tracks, listening habits, discoveries
data/                     # git-ignored, never committed
  bronze/                 # raw, as received
  silver/                 # typed, deduplicated, music only
  gold/                   # one row per labeled play: label, features, split
```

## Running it

Requires Python 3.11+ and a Spotify Premium account. Spotify requires Premium for apps in development mode.

1. Create an app at the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard). Select **Web API** and set the redirect URI to `http://127.0.0.1:8888/callback`. Spotify no longer accepts `localhost`.
2. Configure and install:
   ```bash
   cp .env.example .env          # fill in SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET
   python -m venv .venv
   .venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
   pip install -r requirements.txt
   ```
3. Run the scripts from the repository root:
   ```bash
   python src/ingestion/auth_check.py        # first run opens the browser for authorization
   python src/ingestion/recently_played.py   # appends new plays to data/bronze/recently_played/
   ```
4. Unzip your Extended Streaming History so the `Streaming_History_Audio_*.json` files are in `data/bronze/extended_history/`, then build the silver table:
   ```bash
   python src/transform/build_silver_plays.py
   python src/transform/build_gold.py        # label + features → data/gold/training_set.parquet
   ```
5. To run the notebooks, install the analysis dependencies. The `nbstripout` filter removes notebook outputs from commits:
   ```bash
   pip install -r requirements-dev.txt
   nbstripout --install
   ```

## Privacy

Listening history reveals a daily routine: when someone is awake, which devices they use, where they connect from. Because of that:

- Raw and processed data stay local. `data/`, `.env` and `.spotify_cache` are git-ignored.
- Notebook outputs (charts, tables) are stripped before each commit with `nbstripout`.
- `ip_addr` is dropped at the silver layer, since nothing in the project uses it.
- The public demo will use an anonymized or synthetic sample, never the real history.

## Roadmap

1. **Data:** ingestion, bronze/silver, EDA and the gold layer (label + point-in-time features) ✅.
2. **Local platform:** `docker-compose.yml` with the `core` profile (postgres, minio, mlflow), plus a CI pipeline (ruff, pytest, image builds) on GitHub Actions.
3. **Model:** temporal split (train ≤ 2024, validation 2025, test 2026), a repeat-last-action baseline, then LightGBM tuned with Optuna. Everything is tracked in the containerized MLflow and registered as `champion`.
4. **Serving:** Feast feature store, a FastAPI container serving the `champion` model, and CD that pushes images to GHCR on tags.
5. **Operations:** Prefect server and worker containers running ingestion and retraining flows, Evidently drift reports, Prometheus + Grafana, and conditional promotion (challenger → champion).
6. **Showcase:** Streamlit demo on synthetic data and a write-up of the design decisions.
