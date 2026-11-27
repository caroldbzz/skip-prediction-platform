# Gold Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `data/gold/training_set.parquet`: one row per labeled play (label A) with ~25 point-in-time features, `split` and `first_decision`.

**Architecture:** One DuckDB script, `src/transform/build_gold.py`, in the style of `build_silver_plays.py`. `build_training_set(con, silver_path)` registers a chain of temp views (base → session → affinity/state) and returns the final relation; `main()` writes Parquet and prints sanity checks. Outcome-based features use an outcome-event table keyed by `visible_at` plus `ASOF JOIN`; "started earlier" features use window frames with `EXCLUDE GROUP`.

**Tech Stack:** Python 3.11, DuckDB 2.0.1, pytest.

**Spec:** `docs/superpowers/specs/2026-11-26-gold-layer-design.md`

## Global Constraints

- Run everything from the repo root with `.venv/Scripts/python`; scripts run as files, not modules.
- Comments and docstrings in English (owner's rule since 2026-11-26; the plan originally said Portuguese).
- Tests use synthetic plays only, never `data/`. Never commit `data/`, `.env`, `.spotify_cache`.
- Label A: `y = 1` if `reason_end IN ('fwdbtn','backbtn') AND ms_played < 30000`; `y = 0` if `reason_end = 'trackdone'`; else unlabeled (NULL).
- Session break: `started_at` more than 30 min after the running max `ended_at` of all earlier plays.
- `visible_at = greatest(ended_at - INTERVAL 5 SECOND, started_at + INTERVAL 1 MICROSECOND)`; an outcome is usable by a play iff `visible_at <= play.started_at`.
- Local time: `SET TimeZone='UTC'` first; `America/New_York` when `conn_country = 'US'`, else `America/Sao_Paulo` (NULL country included).
- Split by local year of `started_at`: ≤ 2024 `train`, 2025 `valid`, ≥ 2026 `test`.
- Smoothing: `(skips + 20 * p_ref) / (labeled + 20)`, `p_ref = coalesce(user_skip_rate_30d, user expanding rate, 0.5)`.
- Branch `feat/gold-layer`; stage only the files each task names.

## Review Focus

- Two plays with the same `started_at` (multi-device duplicates): neither counts the other as "started earlier". Test in Task 3.
- First play of a session: prev/session-outcome features NULL, `session_position = 0`, `first_decision = true`. Test in Task 2.
- `ms_played = 0` browsing skips: labeled 1 and visible to the very next play even with identical second-level timestamps. Test in Task 2.
- First 7 days of history: `user_skip_rate_7d` NULL and smoothing falls back to 0.5, without division errors. Test in Task 3.
- NULL `conn_country`: treated as Brazil, not dropped. Test in Task 1.

---

### Task 1: Base stage (label, ids, local time, split, sessions) + test harness

**Files:**
- Create: `src/transform/build_gold.py`
- Create: `tests/conftest.py`, `tests/test_build_gold.py`
- Modify: `requirements-dev.txt` (add `pytest>=8`)

**Interfaces:**
- Produces: `build_training_set(con: duckdb.DuckDBPyConnection, silver_path: str | Path) -> duckdb.DuckDBPyRelation`, labeled rows only, columns so far: `play_id, started_at, ended_at, session_id, y, split, track_id, artist_name, reason_start, shuffle, device_type, offline, incognito_mode, hour_local, dow_local, is_weekend`. Internally registers temp view `gold_base` (ALL plays, with `play_id, y, visible_at, local_started_at, session_id` plus every silver column) for later stages.
- Produces (tests): fixture helper `make_silver(tmp_path, plays: list[dict]) -> Path` in `tests/conftest.py`; each dict needs `start` (ISO UTC string), `ms` and optional overrides; it fills the silver schema (`ended_at = start + ms`, defaults `track_id='t'+index`, `artist_name='a'`, `album_name='al'`, `reason_start='trackdone'`, `reason_end='trackdone'`, `shuffle=False`, `offline=False`, `incognito_mode=False`, `device_type='mobile'`, `platform_raw='android'`, `conn_country='BR'`, `skipped_raw=None`). Also `run(tmp_path, plays) -> list[dict]` returning output rows sorted by `started_at`. `conftest.py` inserts `src/transform` into `sys.path`.

- [ ] **Step 0: Branch** — `git checkout -b feat/gold-layer`; `.venv/Scripts/python -m pip install "pytest>=8"` after adding it to `requirements-dev.txt`.

- [ ] **Step 1: Write failing tests**

```python
def test_label_rule(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=29_000, reason_end="fwdbtn"),   # 1
        dict(start="2024-03-01T12:01:00", ms=31_000, reason_end="fwdbtn"),   # excluído
        dict(start="2024-03-01T12:02:00", ms=10_000, reason_end="backbtn"),  # 1
        dict(start="2024-03-01T12:03:00", ms=200_000, reason_end="trackdone"),  # 0
        dict(start="2024-03-01T12:07:00", ms=5_000, reason_end="endplay"),   # excluído
    ])
    assert [r["y"] for r in rows] == [1, 1, 0]

def test_sessions_break_after_30_min_and_tolerate_overlap(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=600_000),   # termina 12:10
        dict(start="2024-03-01T12:05:00", ms=60_000),    # sobreposta: mesma sessão
        dict(start="2024-03-01T12:40:01", ms=60_000),    # 30 min e 1 s após 12:10 -> nova
    ])
    assert rows[0]["session_id"] == rows[1]["session_id"] != rows[2]["session_id"]

def test_split_uses_local_year(tmp_path):
    rows = run(tmp_path, [dict(start="2025-01-01T01:00:00", ms=200_000)])  # 22h de 31/12 em SP
    assert rows[0]["split"] == "train" and rows[0]["hour_local"] == 22

def test_null_country_is_brazil(tmp_path):
    rows = run(tmp_path, [dict(start="2025-06-01T15:00:00", ms=200_000, conn_country=None)])
    assert rows[0]["hour_local"] == 12

def test_us_uses_new_york(tmp_path):
    rows = run(tmp_path, [dict(start="2025-06-01T15:00:00", ms=200_000, conn_country="US")])
    assert rows[0]["hour_local"] == 11

def test_output_unique_ids_labeled_only(tmp_path):
    rows = run(tmp_path, [dict(start="2024-03-01T12:00:00", ms=200_000),
                          dict(start="2024-03-01T12:00:00", ms=200_000, platform_raw="ios"),
                          dict(start="2024-03-01T12:10:00", ms=1_000, reason_end="logout")])
    assert len(rows) == 2 and len({r["play_id"] for r in rows}) == 2
```

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests -v` → FAIL (`ModuleNotFoundError: build_gold`).

- [ ] **Step 3: Implement** `build_training_set` with the `gold_base` view. `play_id = md5(concat_ws('|', <every silver column cast to VARCHAR, NULL as ''>))`. Order everywhere: `started_at, ended_at, play_id`. `dow_local` = ISO day of week (1 = Monday); `is_weekend` = `dow_local >= 6`. Session algorithm:

```sql
max(ended_at) OVER (ORDER BY started_at, ended_at, play_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_max_end
-- new_session = prev_max_end IS NULL OR started_at > prev_max_end + INTERVAL 30 MINUTE
-- session_id  = sum(new_session::INT) OVER (same order, ROWS UNBOUNDED PRECEDING)
```

- [ ] **Step 4: Run tests** → all PASS.

- [ ] **Step 5: Commit** `src/transform/build_gold.py tests/ requirements-dev.txt` — `feat(gold): label A, sessions, local time and split`.

---

### Task 2: Session features

**Files:** Modify `src/transform/build_gold.py`; test in `tests/test_build_gold.py`.

**Interfaces:**
- Consumes: view `gold_base`.
- Produces: view `gold_events` (one row per play: `play_id, session_id, artist_name, track_id, visible_at, y, ms_played, reason_end, run_len, cum_*` columns as Task 3 needs) and output columns `prev_skip, prev_ms_played_log, prev_reason_end, skip_run_length, session_position, session_minutes, session_skip_rate, session_labeled, gap_prev_seconds, same_artist_prev, same_album_prev, first_decision`.

- [ ] **Step 1: Write failing tests**

```python
def test_prev_features_ignore_overlapping_play(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=10_000, reason_end="fwdbtn"),     # skip, termina 12:00:10
        dict(start="2024-03-01T12:00:10", ms=300_000, platform_raw="ios"),
        # ^ outro dispositivo, trackdone (y=0), só termina 12:05:10
        dict(start="2024-03-01T12:01:00", ms=200_000),                         # começa antes de 12:05:10
    ])
    last = rows[-1]
    assert last["prev_skip"] == 1                 # vê a 1ª (terminou), não a 2ª (ainda tocando)
    assert last["session_labeled"] == 1           # se vazasse, seriam 2 e prev_skip seria 0

def test_rounding_tolerance(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=5_000, reason_end="fwdbtn"),      # termina 12:00:05
        dict(start="2024-03-01T12:00:04", ms=200_000),                         # 1 s antes do fim
    ])
    assert rows[1]["prev_skip"] == 1

def test_zero_ms_browsing_skip_visible_to_next(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=0, reason_end="fwdbtn"),
        dict(start="2024-03-01T12:00:00.001", ms=0, reason_end="fwdbtn"),
        dict(start="2024-03-01T12:00:00.002", ms=200_000),
    ])
    assert rows[0]["y"] == 1 and rows[2]["prev_skip"] == 1 and rows[2]["skip_run_length"] == 2

def test_session_start_defaults(tmp_path):
    rows = run(tmp_path, [dict(start="2024-03-01T12:00:00", ms=200_000)])
    r = rows[0]
    assert r["prev_skip"] is None and r["session_position"] == 0
    assert r["session_skip_rate"] is None and r["first_decision"] is True

def test_run_length_resets_on_non_skip(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=3_000, reason_end="fwdbtn"),
        dict(start="2024-03-01T12:00:03", ms=200_000),                         # trackdone zera
        dict(start="2024-03-01T12:03:23", ms=3_000, reason_end="fwdbtn"),
        dict(start="2024-03-01T12:03:26", ms=200_000),
    ])
    assert rows[-1]["skip_run_length"] == 1 and rows[-1]["session_position"] == 3
    assert rows[-1]["session_skip_rate"] == pytest.approx(2 / 3)
    assert rows[-1]["first_decision"] is False
```

- [ ] **Step 2: Run** → FAIL (`KeyError: 'prev_skip'`).

- [ ] **Step 3: Implement.** `gold_events`: `run_len` = consecutive `y = 1` per session in `visible_at` order (an unlabeled or `y = 0` play resets to 0), plus per-session cumulative `skips`/`labeled`. Join to plays with `ASOF LEFT JOIN gold_events e ON p.session_id = e.session_id AND p.started_at >= e.visible_at`. `prev_ms_played_log = ln(1 + e.ms_played)`. `session_position` = `count(*)` over the session ordered by `started_at` with `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP`. `gap_prev_seconds`, `same_artist_prev`, `same_album_prev` use `lag` by start order within the session (NULL on the first play). `first_decision = coalesce(prev_skip, 0) <> 1`.

- [ ] **Step 4: Run all tests** → PASS.

- [ ] **Step 5: Commit** — `feat(gold): session features with point-in-time outcomes`.

---

### Task 3: Affinity and state features

**Files:** Modify `src/transform/build_gold.py`; test in `tests/test_build_gold.py`.

**Interfaces:**
- Consumes: `gold_base`, `gold_events`.
- Produces output columns `artist_prior_plays_log, artist_first_time, artist_skip_rate_smooth, artist_prior_labeled, track_prior_plays_log, track_skip_rate_smooth, track_prior_labeled, artist_days_since_last, track_days_since_last, artist_plays_30d, user_skip_rate_7d, user_skip_rate_30d, user_plays_24h`.

- [ ] **Step 1: Write failing tests**

```python
def test_own_outcome_never_leaks(tmp_path):
    rows = run(tmp_path, [dict(start="2024-03-01T12:00:00", ms=1_000, reason_end="fwdbtn")])
    r = rows[0]
    assert r["artist_prior_labeled"] == 0 and r["track_prior_labeled"] == 0
    assert r["user_skip_rate_30d"] is None and r["artist_skip_rate_smooth"] == pytest.approx(0.5)

def test_unlabeled_counts_in_plays_not_in_labeled(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=100_000, reason_end="endplay"),
        dict(start="2024-03-02T12:00:00", ms=200_000),
    ])
    r = rows[-1]
    assert r["artist_prior_plays_log"] == pytest.approx(math.log1p(1))
    assert r["artist_prior_labeled"] == 0 and r["artist_first_time"] is False
    assert r["artist_days_since_last"] == pytest.approx(1.0)

def test_same_start_ties_do_not_count_each_other(tmp_path):
    rows = run(tmp_path, [dict(start="2024-03-01T12:00:00", ms=200_000),
                          dict(start="2024-03-01T12:00:00", ms=200_000, platform_raw="ios")])
    assert all(r["artist_first_time"] is True and r["user_plays_24h"] == 0 for r in rows)

def test_smoothing_and_windows(tmp_path):
    plays = [dict(start=f"2024-03-{d:02d}T12:00:00", ms=3_000, reason_end="fwdbtn") for d in (1, 2)]
    plays.append(dict(start="2024-03-20T12:00:00", ms=200_000))
    r = run(tmp_path, plays)[-1]
    assert r["user_skip_rate_30d"] == pytest.approx(1.0)
    assert r["user_skip_rate_7d"] is None                      # nada nos últimos 7 dias
    assert r["artist_skip_rate_smooth"] == pytest.approx((2 + 20 * 1.0) / (2 + 20))
    assert r["artist_plays_30d"] == 2
```

- [ ] **Step 2: Run** → FAIL (`KeyError`).

- [ ] **Step 3: Implement.** Counts of plays started earlier: windows partitioned by `artist_name` / `track_id` (or unpartitioned for the user), ordered by `started_at`, `RANGE ... EXCLUDE GROUP` (`UNBOUNDED PRECEDING`, `INTERVAL 30 DAYS PRECEDING`, `INTERVAL 24 HOURS PRECEDING`); days since last = `max(started_at)` over the same frame. Outcome rates: cumulative `skips`/`labeled` per artist, per track and for the user in `gold_events`, fetched with `ASOF LEFT JOIN ... p.started_at >= e.visible_at`; the 7d/30d user rates subtract a second ASOF lookup at `p.started_at - INTERVAL n DAYS`; a rate with 0 labeled is NULL. `artist_prior_labeled`/`track_prior_labeled` are 0 (not NULL) when nothing matched.

- [ ] **Step 4: Run all tests** → PASS.

- [ ] **Step 5: Commit** — `feat(gold): artist, track and user history features`.

---

### Task 4: `main()`, real-data run and docs

**Files:** Modify `src/transform/build_gold.py`, `CLAUDE.md`, `README.md`.

**Interfaces:** Consumes `build_training_set`. Produces `data/gold/training_set.parquet` and CLI `.venv/Scripts/python src/transform/build_gold.py`.

- [ ] **Step 1: Implement `main()`**: create `data/gold/`, `COPY` the relation to Parquet, print (ASCII only) rows, skip rate and first-decision share per split, skip rate by `prev_skip` and by `artist_first_time`, and the NULL share per feature column.

- [ ] **Step 2: Run** `.venv/Scripts/python src/transform/build_gold.py` and check against the spec: about 185,206 rows; overall skip ≈ 42.5%; train ≈ 148.9k / 45.3%, valid ≈ 14.5k / 27.1%, test ≈ 21.8k / 33.1% (small shifts from the local-year split are fine); skip ≈ 19% vs ≈ 75% by `prev_skip` 0/1; ≈ 65% when `artist_first_time`. Investigate any value far outside these before going on.

- [ ] **Step 3: Docs.** CLAUDE.md: label A confirmed; gold command in the commands block; data layout line for `data/gold/training_set.parquet`; facts — `reason_start` mirrors the previous `reason_end` in 75% of plays, 2.9% skip after `clickrow` vs 83.5% after `fwdbtn`, 83% of `endplay` followed by `clickrow` (click-skips invisible to label A), overlap tolerance 5 s; test command `.venv/Scripts/python -m pytest tests -v`. README: storage row → done, project structure (`build_gold.py`, `tests/`), one "Findings so far" paragraph on `reason_start` and click-skips.

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest tests -v` → all PASS.

- [ ] **Step 5: Commit** `src/transform/build_gold.py CLAUDE.md README.md` — `feat(gold): build script and docs`.
