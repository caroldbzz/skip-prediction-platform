"""Silver -> gold: skip label + point-in-time features, one row per labeled play.

Usage:  python src/transform/build_gold.py

Input:   data/silver/plays.parquet
Output:  data/gold/training_set.parquet

Rules (see docs/superpowers/specs/2026-11-26-gold-layer-design.md):
- Label A: skip = 1 if `reason_end` in (fwdbtn, backbtn) and `ms_played` < 30 s;
  skip = 0 if `trackdone`; everything else is unlabeled (but still counts in the history).
- No leakage: features only use what was known when the play STARTED.
  * "Started earlier" (counts, previous artist) uses `started_at`.
  * Another play's outcome (label, ms_played) only counts after its `visible_at`,
    which is its end with a 5 s tolerance (the export's `ts` has 1 s resolution),
    and never before its own start + 1 us, so a play can never see its own outcome.
- Temporal split by the LOCAL year of the start: <= 2024 train, 2025 valid, >= 2026 test.

The build is a chain of temporary views (gold_base -> ...), one function per stage,
to make a later move to dbt models easy.
"""
from pathlib import Path

import duckdb

SILVER = Path("data/silver/plays.parquet")
GOLD_DIR = Path("data/gold")
OUT = GOLD_DIR / "training_set.parquet"

SILVER_COLUMNS = [
    "ended_at", "started_at", "ms_played", "track_id", "track_name", "artist_name", "album_name",
    "reason_start", "reason_end", "shuffle", "skipped_raw", "offline", "incognito_mode",
    "platform_raw", "device_type", "conn_country",
]

SESSION_GAP = "INTERVAL 30 MINUTE"
VISIBILITY_TOLERANCE = "INTERVAL 5 SECOND"
SMOOTHING_M = 20


def _stage_base(con: duckdb.DuckDBPyConnection, silver_path: Path) -> None:
    """gold_base: ALL plays, with id, label, local time, split and session."""
    # JSON keeps NULL and '' apart and escapes separators, so distinct rows never share an id
    id_struct = ", ".join(f"{c} := {c}" for c in SILVER_COLUMNS)
    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW gold_base AS
    WITH plays AS (
        SELECT
            *,
            md5(CAST(to_json(struct_pack({id_struct})) AS VARCHAR))            AS play_id,
            CASE
                WHEN reason_end IN ('fwdbtn', 'backbtn') AND ms_played < 30000 THEN 1
                WHEN reason_end = 'trackdone'                                  THEN 0
            END                                                                AS y,
            greatest(ended_at - {VISIBILITY_TOLERANCE},
                     started_at + INTERVAL 1 MICROSECOND)                      AS visible_at,
            timezone(
                CASE WHEN conn_country = 'US' THEN 'America/New_York' ELSE 'America/Sao_Paulo' END,
                CAST(started_at AS TIMESTAMPTZ)
            )                                                                  AS local_started_at
        FROM read_parquet('{Path(silver_path).as_posix()}')
    ),
    gaps AS (
        SELECT
            *,
            max(ended_at) OVER (
                ORDER BY started_at, ended_at, play_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS prev_max_end
        FROM plays
    )
    SELECT
        *,
        sum(CAST(prev_max_end IS NULL OR started_at > prev_max_end + {SESSION_GAP} AS INT)) OVER (
            ORDER BY started_at, ended_at, play_id ROWS UNBOUNDED PRECEDING
        ) AS session_id
    FROM gaps
    """)


def _stage_events(con: duckdb.DuckDBPyConnection) -> None:
    """gold_events: the OUTCOME of each play, which only becomes known at `visible_at`.

    Holds running sums (ordered by `visible_at`) to be looked up with an ASOF JOIN:
    the latest event with `visible_at <= started_at` of the current play carries the state
    of the history at that instant. RANGE includes ties, so the ASOF always sees the same value.
    Per-row values (y, run_len, ...) follow the total order (visible_at, ended_at, play_id);
    gold_session_events keeps only the last row of each tie, so the ASOF is deterministic.
    """
    con.execute("""
    CREATE OR REPLACE TEMP VIEW gold_events AS
    WITH ev AS (
        SELECT
            play_id, session_id, artist_name, track_id, visible_at, ended_at, y, ms_played, reason_end,
            -- run group: changes at every play that is NOT a skip (labeled 0 or unlabeled)
            sum(CASE WHEN y = 1 THEN 0 ELSE 1 END) OVER (
                PARTITION BY session_id ORDER BY visible_at, ended_at, play_id ROWS UNBOUNDED PRECEDING
            ) AS run_group
        FROM gold_base
    )
    SELECT
        *,
        sum(CASE WHEN y = 1 THEN 1 ELSE 0 END) OVER (
            PARTITION BY session_id, run_group ORDER BY visible_at, ended_at, play_id
            ROWS UNBOUNDED PRECEDING
        ) AS run_len,
        sum(coalesce(y, 0)) OVER (
            PARTITION BY session_id ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS sess_skips,
        count(y) OVER (
            PARTITION BY session_id ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS sess_labeled,
        sum(coalesce(y, 0)) OVER (
            PARTITION BY artist_name ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS art_skips,
        count(y) OVER (
            PARTITION BY artist_name ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS art_labeled,
        sum(coalesce(y, 0)) OVER (
            PARTITION BY track_id ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS trk_skips,
        count(y) OVER (
            PARTITION BY track_id ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS trk_labeled,
        sum(coalesce(y, 0)) OVER (ORDER BY visible_at RANGE UNBOUNDED PRECEDING) AS usr_skips,
        count(y) OVER (ORDER BY visible_at RANGE UNBOUNDED PRECEDING)            AS usr_labeled
    FROM ev
    """)
    # Tied visible_at within a session: the play that ended last wins.
    con.execute("""
    CREATE OR REPLACE TEMP VIEW gold_session_events AS
    SELECT * FROM gold_events
    QUALIFY row_number() OVER (
        PARTITION BY session_id, visible_at ORDER BY ended_at DESC, play_id DESC
    ) = 1
    """)
    # Starts: what is known about a play as soon as it starts (artist, album).
    # Tied started_at: a single row, picked without looking at any outcome.
    con.execute("""
    CREATE OR REPLACE TEMP VIEW gold_starts AS
    SELECT session_id, started_at, artist_name, album_name FROM gold_base
    QUALIFY row_number() OVER (
        PARTITION BY session_id, started_at ORDER BY artist_name, album_name, track_id
    ) = 1
    """)


def _stage_session(con: duckdb.DuckDBPyConnection) -> None:
    """gold_session: gold_base + session features.

    - prev_* / skip_run_length / session_skip_rate: the last play in the session whose outcome
      was already known (ASOF on visible_at), never "the previous one in order", because of
      overlaps between devices.
    - gap_prev_seconds: since the end of that same finished play (NULL if none).
    - same artist / same album: the last play that started STRICTLY earlier (artist and album
      are known at the start; plays starting at the same instant never count as "previous").
    - Whole-second times: the sub-second part of started_at comes from the play's own ms_played
      (the export's `ts` has no milliseconds), so it must not become a feature.
    """
    con.execute("""
    CREATE OR REPLACE TEMP VIEW gold_session AS
    WITH known AS (
        SELECT
            b.*,
            e.y                    AS prev_skip,
            ln(1 + e.ms_played)    AS prev_ms_played_log,
            e.reason_end           AS prev_reason_end,
            coalesce(e.run_len, 0) AS skip_run_length,
            e.sess_skips,
            coalesce(e.sess_labeled, 0) AS session_labeled,
            -- clamped at 0: within the tolerance the sign only reflects 1 s rounding,
            -- which depends on the play's own ms_played
            -- (DuckDB's greatest() skips NULLs, so keep NULL explicitly when nothing was known)
            CASE WHEN e.ended_at IS NOT NULL
                 THEN greatest(floor(epoch(b.started_at - e.ended_at)), 0) END AS gap_prev_seconds
        FROM gold_base b
        ASOF LEFT JOIN gold_session_events e
            ON b.session_id = e.session_id AND b.started_at >= e.visible_at
    ),
    started AS (
        SELECT
            k.*,
            k.artist_name = s.artist_name AS same_artist_prev,
            k.album_name = s.album_name   AS same_album_prev
        FROM known k
        ASOF LEFT JOIN gold_starts s
            ON k.session_id = s.session_id AND k.started_at > s.started_at
    )
    SELECT
        *,
        sess_skips / nullif(session_labeled, 0)                       AS session_skip_rate,
        count(*) OVER (
            PARTITION BY session_id ORDER BY started_at
            RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP
        )                                                             AS session_position,
        floor(epoch(started_at - min(started_at) OVER (PARTITION BY session_id))) / 60.0
                                                                      AS session_minutes,
        -- a skip logged in the same instant may have come right before: order unknowable
        coalesce(prev_skip, 0) <> 1
            AND sum(coalesce(y, 0)) OVER (PARTITION BY session_id, started_at) - coalesce(y, 0) = 0
                                                                      AS first_decision
    FROM started
    """)


def _stage_history(con: duckdb.DuckDBPyConnection) -> None:
    """gold_features: gold_session + affinity (artist, track) and user state.

    - Counts and "days since" use plays that STARTED earlier (EXCLUDE GROUP drops the
      play itself and the ones that started at the same instant).
    - Skip rates use outcomes already visible (ASOF on gold_events). 7/30-day windows
      = running total at t minus running total at t - window.
    - Smoothing: (skips + M * p_ref) / (labeled + M), p_ref = my 30-day skip rate
      at that moment (never the dataset-wide rate).
    """
    excl = "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP"
    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW gold_features AS
    WITH counts AS (
        SELECT
            *,
            count(*) OVER (PARTITION BY artist_name ORDER BY started_at {excl})        AS artist_prior_plays,
            max(started_at) OVER (PARTITION BY artist_name ORDER BY started_at {excl}) AS artist_last_start,
            count(*) OVER (
                PARTITION BY artist_name ORDER BY started_at
                RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND CURRENT ROW EXCLUDE GROUP
            )                                                                          AS artist_plays_30d,
            count(*) OVER (PARTITION BY track_id ORDER BY started_at {excl})           AS track_prior_plays,
            max(started_at) OVER (PARTITION BY track_id ORDER BY started_at {excl})    AS track_last_start,
            count(*) OVER (
                ORDER BY started_at
                RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND CURRENT ROW EXCLUDE GROUP
            )                                                                          AS user_plays_24h,
            started_at - INTERVAL 7 DAY                                                AS t_minus_7d,
            started_at - INTERVAL 30 DAY                                               AS t_minus_30d
        FROM gold_session
    ),
    art AS (
        SELECT c.play_id, e.art_skips, e.art_labeled
        FROM counts c ASOF LEFT JOIN gold_events e
            ON c.artist_name = e.artist_name AND c.started_at >= e.visible_at
    ),
    trk AS (
        SELECT c.play_id, e.trk_skips, e.trk_labeled
        FROM counts c ASOF LEFT JOIN gold_events e
            ON c.track_id = e.track_id AND c.started_at >= e.visible_at
    ),
    usr_now AS (
        SELECT c.play_id, e.usr_skips, e.usr_labeled
        FROM counts c ASOF LEFT JOIN gold_events e ON c.started_at >= e.visible_at
    ),
    usr_7d AS (
        SELECT c.play_id, e.usr_skips, e.usr_labeled
        FROM counts c ASOF LEFT JOIN gold_events e ON c.t_minus_7d >= e.visible_at
    ),
    usr_30d AS (
        SELECT c.play_id, e.usr_skips, e.usr_labeled
        FROM counts c ASOF LEFT JOIN gold_events e ON c.t_minus_30d >= e.visible_at
    ),
    joined AS (
        SELECT
            c.*,
            coalesce(art.art_skips, 0)   AS art_skips,
            coalesce(art.art_labeled, 0) AS artist_prior_labeled,
            coalesce(trk.trk_skips, 0)   AS trk_skips,
            coalesce(trk.trk_labeled, 0) AS track_prior_labeled,
            (coalesce(n.usr_skips, 0) - coalesce(w7.usr_skips, 0))
                / nullif(coalesce(n.usr_labeled, 0) - coalesce(w7.usr_labeled, 0), 0)   AS user_skip_rate_7d,
            (coalesce(n.usr_skips, 0) - coalesce(w30.usr_skips, 0))
                / nullif(coalesce(n.usr_labeled, 0) - coalesce(w30.usr_labeled, 0), 0) AS user_skip_rate_30d,
            n.usr_skips / nullif(n.usr_labeled, 0)                                     AS user_skip_rate_all
        FROM counts c
        JOIN art USING (play_id)
        JOIN trk USING (play_id)
        JOIN usr_now n USING (play_id)
        JOIN usr_7d w7 USING (play_id)
        JOIN usr_30d w30 USING (play_id)
    )
    SELECT
        *,
        ln(1 + artist_prior_plays)                                           AS artist_prior_plays_log,
        artist_prior_plays = 0                                               AS artist_first_time,
        ln(1 + track_prior_plays)                                            AS track_prior_plays_log,
        floor(epoch(started_at - artist_last_start)) / 86400.0               AS artist_days_since_last,
        floor(epoch(started_at - track_last_start)) / 86400.0                AS track_days_since_last,
        (art_skips + {SMOOTHING_M} * coalesce(user_skip_rate_30d, user_skip_rate_all, 0.5))
            / (artist_prior_labeled + {SMOOTHING_M})                         AS artist_skip_rate_smooth,
        (trk_skips + {SMOOTHING_M} * coalesce(user_skip_rate_30d, user_skip_rate_all, 0.5))
            / (track_prior_labeled + {SMOOTHING_M})                          AS track_skip_rate_smooth
    FROM joined
    """)


def build_training_set(con: duckdb.DuckDBPyConnection, silver_path: str | Path) -> duckdb.DuckDBPyRelation:
    """Builds gold from silver and returns only the labeled plays."""
    # Without this, the cast to TIMESTAMPTZ would use the machine's time zone.
    con.execute("SET TimeZone = 'UTC'")
    _stage_base(con, Path(silver_path))
    _stage_events(con)
    _stage_session(con)
    _stage_history(con)
    return con.sql("""
    SELECT
        play_id, started_at, ended_at, session_id, y,
        CASE
            WHEN year(local_started_at) <= 2024 THEN 'train'
            WHEN year(local_started_at) = 2025  THEN 'valid'
            ELSE 'test'
        END                                              AS split,
        track_id, artist_name,
        -- context (known when the play starts)
        reason_start, shuffle, device_type, offline, incognito_mode,
        hour(local_started_at)                           AS hour_local,
        isodow(local_started_at)                         AS dow_local,
        isodow(local_started_at) >= 6                    AS is_weekend,
        -- session
        prev_skip, prev_ms_played_log, prev_reason_end, skip_run_length,
        session_position, session_minutes, session_skip_rate, session_labeled,
        gap_prev_seconds, same_artist_prev, same_album_prev,
        -- affinity
        artist_prior_plays_log, artist_first_time, artist_skip_rate_smooth, artist_prior_labeled,
        track_prior_plays_log, track_skip_rate_smooth, track_prior_labeled,
        artist_days_since_last, track_days_since_last, artist_plays_30d,
        -- state
        user_skip_rate_7d, user_skip_rate_30d, user_plays_24h,
        -- evaluation metadata
        first_decision
    FROM gold_features
    WHERE y IS NOT NULL
    ORDER BY started_at, ended_at, play_id
    """)


FEATURES = [
    "reason_start", "shuffle", "device_type", "offline", "incognito_mode",
    "hour_local", "dow_local", "is_weekend",
    "prev_skip", "prev_ms_played_log", "prev_reason_end", "skip_run_length",
    "session_position", "session_minutes", "session_skip_rate", "session_labeled",
    "gap_prev_seconds", "same_artist_prev", "same_album_prev",
    "artist_prior_plays_log", "artist_first_time", "artist_skip_rate_smooth", "artist_prior_labeled",
    "track_prior_plays_log", "track_skip_rate_smooth", "track_prior_labeled",
    "artist_days_since_last", "track_days_since_last", "artist_plays_30d",
    "user_skip_rate_7d", "user_skip_rate_30d", "user_plays_24h",
]


def _pct(v: float | None) -> str:
    """Percent with one decimal, or 'n/a' when an aggregate came back NULL."""
    return "n/a" if v is None else f"{v:.1%}"


def main() -> None:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    rel = build_training_set(con, SILVER)
    con.execute(f"COPY ({rel.sql_query()}) TO '{OUT.as_posix()}' (FORMAT PARQUET)")

    src = f"read_parquet('{OUT.as_posix()}')"
    n, skip = con.execute(f"SELECT count(*), avg(y) FROM {src}").fetchone()
    print(f"Gold gravada em {OUT}: {n:,} plays rotulados, skip {_pct(skip)}")

    print("\nsplit | plays | skip | primeiras decisoes | skip nelas")
    for row in con.execute(f"""
        SELECT split, count(*), avg(y), avg(first_decision::INT), avg(y) FILTER (WHERE first_decision)
        FROM {src} GROUP BY 1 ORDER BY min(started_at)
    """).fetchall():
        print(f"{row[0]:<5} | {row[1]:>7,} | {_pct(row[2])} | {_pct(row[3])} | {_pct(row[4])}")

    print("\nskip por prev_skip:", [
        (k, _pct(v)) for k, v in con.execute(
            f"SELECT prev_skip, avg(y) FROM {src} GROUP BY 1 ORDER BY 1 NULLS LAST").fetchall()])
    print("skip por artist_first_time:", [
        (k, _pct(v)) for k, v in con.execute(
            f"SELECT artist_first_time, avg(y) FROM {src} GROUP BY 1 ORDER BY 1").fetchall()])

    nulls = con.execute(
        "SELECT " + ", ".join(f"avg(({c} IS NULL)::INT)" for c in FEATURES) + f" FROM {src}"
    ).fetchone()
    print("\n% nulo por feature:")
    for c, v in zip(FEATURES, nulls):
        print(f"  {c:<26} {_pct(v)}")


if __name__ == "__main__":
    main()
