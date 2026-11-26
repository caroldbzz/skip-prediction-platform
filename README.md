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
| Storage (bronze → silver → gold) | Parquet + DuckDB | 🟡 bronze and silver done |
| Data quality | Pandera / Soda Core | ⬜ planned |
| Transformation | dbt-duckdb | ⬜ planned |
| Feature store | Feast | ⬜ planned |
| Training & experiments | LightGBM, MLflow, Optuna | ⬜ planned |
| Serving | FastAPI + Docker | ⬜ planned |
| Orchestration | Prefect | ⬜ planned |
| Monitoring & retraining | Evidently, Prometheus + Grafana | ⬜ planned |
| CI/CD | GitHub Actions | ⬜ planned |
| Demo | Streamlit | ⬜ planned |

## Findings so far

**The export's `skipped` field can't be used as a label.** Across eleven years of history, it behaves like this:

| Year | `skipped = true` | ended by next button (`fwdbtn`) | played < 30s |
| --- | --- | --- | --- |
| 2017–2021 | **0%** | 39–48% | 37–47% |
| 2022 | 8.8% | 39.8% | 41.0% |
| 2023–2026 | 42–47% | 24–33% | 28–35% |

Spotify didn't fill the field for five years and seems to have changed what it means in 2023. A model trained on it would learn Spotify's logging history instead of my behavior. The label is therefore derived from `reason_end` and `ms_played`, which are consistent across all years. The raw field is kept as `skipped_raw` only for reference.

**`ts` in the export is when a play *ended*, not when it started.** The silver layer derives `started_at = ended_at - ms_played`, which session-based features depend on.

## Project structure

```
src/
  ingestion/
    spotify_client.py     # shared OAuth client (Spotipy)
    auth_check.py         # sanity check: authenticates and calls each endpoint
    recently_played.py    # incremental job: recently-played → bronze (cursor-based)
  transform/
    build_silver_plays.py # bronze export → data/silver/plays.parquet (DuckDB)
data/                     # git-ignored, never committed
  bronze/                 # raw, as received
  silver/                 # typed, deduplicated, music only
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
   ```

## Privacy

Listening history reveals a daily routine: when someone is awake, which devices they use, where they connect from. Because of that:

- Raw and processed data stay local. `data/`, `.env` and `.spotify_cache` are git-ignored.
- `ip_addr` is dropped at the silver layer, since nothing in the project uses it.
- The public demo will use an anonymized or synthetic sample, never the real history.

## Roadmap

1. **Data:** ingestion, bronze/silver, EDA. *In progress.*
2. **Model:** label definition, temporal train/test split, baseline, then LightGBM, all tracked in MLflow.
3. **Production:** feature store, FastAPI service, Docker, CI with tests.
4. **Operations:** daily orchestration, drift monitoring, retraining with conditional promotion.
5. **Showcase:** Streamlit dashboard and a write-up of the design decisions.
