# Gold layer: skip label and features (design)

Date: 2026-11-26. Status: awaiting the owner's approval.
The rationale behind these decisions (in Portuguese, for the owner) lives in the project's rationale doc; this file is what a builder plans from.

## Intent

Build `data/gold/training_set.parquet`: one row per **labeled** music play, with the skip label, ~25 features computed only from information available when the play started, and the metadata needed for a temporal split and for "first decision" evaluation. It is the input to the next step (baselines, LightGBM, MLflow), whose main risk is not beating the repeat-last-action baseline. So this step optimizes for getting a correct, leak-free table quickly, not for the final tooling.

## Goals, non-goals, anti-goals

- **Goals:** label A, the four feature groups below, strict point-in-time correctness, fully rebuildable from `data/silver/plays.parquet`, unit tests on synthetic data that prove the leakage rules.
- **Non-goals:** training or baselines (next spec), Feast, dbt, Last.fm/MusicBrainz enrichment, track duration, serving request contract.
- **Anti-goals (a failure even if it runs):** any feature that uses the current play's `ms_played`, `reason_end` or `ended_at`; outcome features that use plays which had not ended when the current play started; real data in tests or commits.

## Constraints

- Windows, Python 3.11 via `.venv/Scripts/python`, run from the repo root, scripts run as files (CLAUDE.md).
- DuckDB 2.0 + Parquet, same style as `src/transform/build_silver_plays.py`. Comments and docstrings in English (owner's rule since 2026-11-26).
- Privacy: tests use a small synthetic silver table built in the test; `data/` is never committed.

## Approaches considered

1. **DuckDB script, like silver (chosen).** Fastest path to the first model and consistent with the existing code. The SQL is split into named CTE stages so it can move to dbt models later almost verbatim.
2. **dbt-duckdb now.** Schema tests, lineage, docs; but it puts a new tool's setup ahead of learning whether the features beat the baseline.
3. **Feast first.** Point-in-time joins for free, but session features don't fit its entity model, and it needs infrastructure too early.

The owner picked 1.

## Decided by the owner

- **Label A:** `y = 1` if `reason_end IN ('fwdbtn','backbtn') AND ms_played < 30000`; `y = 0` if `reason_end = 'trackdone'`; other rows unlabeled.
- **Split:** train ≤ 2024, validation 2025, test 2026 (by local year of `started_at`).
- Every model is compared with the repeat-last-action baseline and reported on the "first decision" subset.

## Design

### Files

- `src/transform/build_gold.py`: `build_training_set(con, silver_path) -> duckdb.DuckDBPyRelation` (pure, testable) + `main()` that writes `data/gold/training_set.parquet` and prints a summary (rows, skip rate per split, first-decision share, null rate per feature).
- `tests/test_build_gold.py`: pytest on hand-built synthetic plays. `tests/conftest.py` puts `src/transform` on `sys.path`. Add `pytest` to `requirements-dev.txt`.

### Definitions

- **`play_id`:** `md5` of all silver columns concatenated. Silver is `DISTINCT` over all columns, so this is unique; 46 rows share (`started_at`, `ended_at`, `track_id`, `ms_played`, `platform_raw`) and differ elsewhere, so a narrower key is not enough.
- **Order:** `started_at, ended_at, play_id`.
- **Local time:** `SET TimeZone='UTC'`, then `timezone('America/New_York', ...)` when `conn_country = 'US'`, else `America/Sao_Paulo`.
- **Session:** a new session starts when `started_at` is more than 30 min after the running max of `ended_at` over all earlier plays (the running max tolerates overlaps). `session_id` = cumulative count of session starts.
- **"Ended before start" (`known`):** a play's outcome is known at time *t* when its `ended_at <= t + 5 s`. Measured: gaps between -1 s and -5 s are timestamp rounding (`ts` has 1 s resolution, 68k rows); real overlaps beyond 5 s are ~5.8%.
- **Outcome event:** a play whose outcome (label, `ms_played`, `reason_end`) becomes visible at `ended_at`. **Start event:** visible at `started_at` (the track, artist, context).

### Features (all point-in-time at the current play's `started_at`)

| Group | Column(s) | Definition |
| --- | --- | --- |
| Context | `reason_start`, `shuffle`, `device_type`, `offline`, `incognito_mode` | As in silver (current play, known at start) |
| Context | `hour_local`, `dow_local`, `is_weekend` | From local `started_at` |
| Session | `prev_skip` | Label of the last play in the same session whose outcome is `known` (1, 0 or NULL if unlabeled/none) |
| Session | `prev_ms_played_log`, `prev_reason_end` | Same play as `prev_skip`; `ln(1 + ms_played)` |
| Session | `skip_run_length` | Consecutive `y = 1` among known plays in the session, ending at that play |
| Session | `session_position`, `session_minutes` | Plays started earlier in the session; minutes since the session's first `started_at` |
| Session | `session_skip_rate`, `session_labeled` | Skips / labeled among known plays in the session (NULL when 0 labeled) |
| Session | `gap_prev_seconds` | Whole seconds from the `ended_at` of the same known play as `prev_skip`, clamped at 0 (NULL if none). Changed after review: measuring from the previous play by start order leaked a still-playing play's `ms_played` |
| Session | `same_artist_prev`, `same_album_prev` | Versus the last play in the session that started strictly earlier (same-start ties never count) |
| Affinity | `artist_prior_plays_log`, `artist_first_time` | Plays of this artist started earlier |
| Affinity | `artist_skip_rate_smooth`, `artist_prior_labeled` | From known outcomes of this artist; smoothing below |
| Affinity | `track_prior_plays_log`, `track_skip_rate_smooth`, `track_prior_labeled` | Same, per `track_id` |
| Affinity | `artist_days_since_last`, `track_days_since_last` | Days since the last start of this artist / track (NULL if never) |
| Affinity | `artist_plays_30d` | Plays of this artist started in the 30 days before |
| State | `user_skip_rate_7d`, `user_skip_rate_30d` | Skips / labeled among outcomes known in the last 7 / 30 days (NULL when 0) |
| State | `user_plays_24h` | Plays started in the 24 h before |

Excluded plays (unlabeled) still count in every history feature; only the output is filtered to labeled rows.

**Smoothing:** `(skips + m * p_ref) / (labeled + m)` with `m = 20` and `p_ref = user_skip_rate_30d` (falling back to the expanding user rate, then 0.5). Never the dataset-wide rate. `m = 20` is my call; the raw counts ship alongside so the model can rely on them instead.

### Evaluation metadata (not features)

`play_id`, `started_at`, `ended_at`, `session_id`, `y`, `split` (`train`/`valid`/`test`), `first_decision` (`prev_skip` is not 1, i.e. 0 or NULL, and no other skip was logged in the same session at the same instant, since the order of same-second browsing skips is unknowable), plus `track_id` and `artist_name` for later joins. The model must not train on these.

### Implementation notes

- Time-difference features (`gap_prev_seconds`, `session_minutes`, `*_days_since_last`) are floored to whole seconds: silver's `started_at` gets its sub-second part from the play's own `ms_played` (`ts` has no milliseconds). `gap_prev_seconds` is also clamped at 0, because within the 5 s tolerance its sign only reflects that rounding.
- `play_id` = `md5` of the row as JSON (`to_json(struct_pack(...))`), which keeps NULL and '' apart and escapes separators.
- Ties: events with the same `visible_at` in a session resolve to the one that ended last; per-row values follow the total order `visible_at, ended_at, play_id`. The build is deterministic across thread counts.

- "Started earlier" counts: window functions over the start order with frames that exclude the current row (`ROWS ... 1 PRECEDING`, or `RANGE ... EXCLUDE CURRENT ROW` for time windows).
- Outcome-based features: give every play a `visible_at = greatest(ended_at - INTERVAL 5 SECOND, started_at + INTERVAL 1 MICROSECOND)`. Build an outcome-event table ordered by `visible_at` with cumulative sums per key (artist, track, session, user), then `ASOF JOIN ... ON <equality keys> AND event.visible_at <= play.started_at`. DuckDB's ASOF allows only one inequality, and this single one covers both rules: the 5 s rounding tolerance, and a play never seeing its own outcome (its `visible_at` is always after its own `started_at`, even when `ms_played < 5 s`). Windowed rates (7d, 30d) = the difference of two ASOF lookups (at *t* and at *t* − window).
- `skip_run_length`: computed on the outcome-event table per session (consecutive-run counter in `visible_at` order), then fetched with the same ASOF join.

### Tests (synthetic plays, in memory)

1. Label rule: `fwdbtn` 29 s → 1; `fwdbtn` 31 s → excluded; `trackdone` → 0; `endplay` → excluded.
2. Sessions: a 31 min gap starts a new session; an overlapping play doesn't.
3. Overlap leakage: play B starts while A (other device) is still playing 2 min more → B's `prev_skip` and artist skip rate don't see A's outcome; a play starting after A ended does.
4. Rounding tolerance: previous play ending 1 s after the next start is still `known`.
5. Own outcome: a short play's own label never feeds its own artist/track/session/user rates.
6. Unlabeled plays count in `artist_prior_plays` but not in `artist_prior_labeled`.
7. Split and local time: a play at 2025-01-01 01:00 UTC from BR is in 2024 local → `train`.
8. Output has unique `play_id` and only labeled rows.

### Sanity checks on the real data (printed by `main`, eyeballed before reporting done)

- ~186k rows (70% of 265,577), overall skip rate ≈ 42.5%.
- Per split: train 148,927 rows / 45.3% skip; valid 14,507 / 27.1%; test 21,772 / 33.1% (UTC-year counts; small shifts from local time are expected).
- Skip rate by `prev_skip`: ≈ 19% vs ≈ 75%; by `artist_first_time`: ≈ 65% on first play.

### Docs to update

- CLAUDE.md: label A is confirmed; gold exists and how to run it; new facts (`reason_start` mirrors the previous `reason_end` in 75% of plays, skip rate 2.9% after `clickrow` vs 83.5% after `fwdbtn`; 83% of `endplay` are followed by `clickrow`, so click-skips are invisible to label A; overlap tolerance 5 s).
- README: storage row → gold done, project structure, a short "Findings so far" note on `reason_start` and click-skips.

## Left to the builder

CTE naming and ordering, exact SQL for the run-length counter, how the summary is formatted, and test fixture helpers.

## Open (recorded, not blocking)

- Click-skips (`endplay` < 30 s followed by `clickrow`): measure after the first model.
- New labels only arrive with a new Extended History export; shapes the retraining loop.
- Serving request contract (client sends context and session state).
