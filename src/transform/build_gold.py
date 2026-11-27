"""Silver -> gold: rótulo de skip + features point-in-time, uma linha por reprodução rotulada.

Uso:  python src/transform/build_gold.py

Entrada:  data/silver/plays.parquet
Saída:    data/gold/training_set.parquet

Regras (ver docs/superpowers/specs/2026-11-26-gold-layer-design.md):
- Rótulo A: skip = 1 se `reason_end` in (fwdbtn, backbtn) e `ms_played` < 30 s;
  skip = 0 se `trackdone`; o resto fica sem rótulo (mas continua contando no histórico).
- Sem vazamento: features só usam o que se sabia quando a faixa COMEÇOU.
  * "Começou antes" (contagens, artista anterior) usa `started_at`.
  * Resultado de outra reprodução (rótulo, ms_played) só vale depois de `visible_at`,
    que é o fim dela com 5 s de tolerância (o `ts` do export tem resolução de 1 s),
    e nunca antes do próprio início + 1 µs, para uma faixa jamais ver o próprio resultado.
- Split temporal pelo ano LOCAL do início: <= 2024 treino, 2025 validação, >= 2026 teste.

A construção é uma cadeia de views temporárias (gold_base -> ...), cada etapa em uma função,
para facilitar migrar para modelos dbt depois.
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


def _stage_base(con: duckdb.DuckDBPyConnection, silver_path: Path) -> None:
    """gold_base: TODAS as reproduções, com id, rótulo, horário local, split e sessão."""
    id_parts = ", ".join(f"coalesce(CAST({c} AS VARCHAR), '')" for c in SILVER_COLUMNS)
    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW gold_base AS
    WITH plays AS (
        SELECT
            *,
            md5(concat_ws('|', {id_parts}))                                    AS play_id,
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
    """gold_events: o RESULTADO de cada reprodução, que só fica conhecido em `visible_at`.

    Guarda somas acumuladas (ordenadas por `visible_at`) para serem buscadas com ASOF JOIN:
    o evento mais recente com `visible_at <= started_at` da faixa atual traz o estado
    do histórico naquele instante. RANGE inclui empates, então o ASOF vê sempre o mesmo valor.
    """
    con.execute("""
    CREATE OR REPLACE TEMP VIEW gold_events AS
    WITH ev AS (
        SELECT
            play_id, session_id, visible_at, y, ms_played, reason_end,
            -- grupo de sequência: muda a cada reprodução que NÃO é skip (rotulada 0 ou sem rótulo)
            sum(CASE WHEN y = 1 THEN 0 ELSE 1 END) OVER (
                PARTITION BY session_id ORDER BY visible_at, play_id ROWS UNBOUNDED PRECEDING
            ) AS run_group
        FROM gold_base
    )
    SELECT
        *,
        sum(CASE WHEN y = 1 THEN 1 ELSE 0 END) OVER (
            PARTITION BY session_id, run_group ORDER BY visible_at, play_id ROWS UNBOUNDED PRECEDING
        ) AS run_len,
        sum(coalesce(y, 0)) OVER (
            PARTITION BY session_id ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS sess_skips,
        count(y) OVER (
            PARTITION BY session_id ORDER BY visible_at RANGE UNBOUNDED PRECEDING
        ) AS sess_labeled
    FROM ev
    """)


def _stage_session(con: duckdb.DuckDBPyConnection) -> None:
    """gold_session: gold_base + features de sessão.

    - prev_* / skip_run_length / session_skip_rate: última reprodução da sessão cujo resultado
      já era conhecido (ASOF em visible_at), nunca a "anterior na ordem", por causa das
      sobreposições entre dispositivos.
    - gap / mesmo artista / mesmo álbum: anterior por ordem de início (já se sabia ao começar).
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
            coalesce(e.sess_labeled, 0) AS session_labeled
        FROM gold_base b
        ASOF LEFT JOIN gold_events e
            ON b.session_id = e.session_id AND b.started_at >= e.visible_at
    )
    SELECT
        *,
        sess_skips / nullif(session_labeled, 0)                       AS session_skip_rate,
        count(*) OVER (
            PARTITION BY session_id ORDER BY started_at
            RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP
        )                                                             AS session_position,
        epoch(started_at - min(started_at) OVER (PARTITION BY session_id)) / 60.0
                                                                      AS session_minutes,
        epoch(started_at - lag(ended_at) OVER w)                      AS gap_prev_seconds,
        artist_name = lag(artist_name) OVER w                         AS same_artist_prev,
        album_name = lag(album_name) OVER w                           AS same_album_prev,
        coalesce(prev_skip, 0) <> 1                                   AS first_decision
    FROM known
    WINDOW w AS (PARTITION BY session_id ORDER BY started_at, ended_at, play_id)
    """)


def build_training_set(con: duckdb.DuckDBPyConnection, silver_path: str | Path) -> duckdb.DuckDBPyRelation:
    """Monta a gold a partir da silver e devolve só as reproduções rotuladas."""
    # Sem isso, o cast para TIMESTAMPTZ usaria o fuso da máquina.
    con.execute("SET TimeZone = 'UTC'")
    _stage_base(con, Path(silver_path))
    _stage_events(con)
    _stage_session(con)
    return con.sql("""
    SELECT
        play_id, started_at, ended_at, session_id, y,
        CASE
            WHEN year(local_started_at) <= 2024 THEN 'train'
            WHEN year(local_started_at) = 2025  THEN 'valid'
            ELSE 'test'
        END                                              AS split,
        track_id, artist_name,
        -- contexto (conhecido no início da faixa)
        reason_start, shuffle, device_type, offline, incognito_mode,
        hour(local_started_at)                           AS hour_local,
        isodow(local_started_at)                         AS dow_local,
        isodow(local_started_at) >= 6                    AS is_weekend,
        -- sessão
        prev_skip, prev_ms_played_log, prev_reason_end, skip_run_length,
        session_position, session_minutes, session_skip_rate, session_labeled,
        gap_prev_seconds, same_artist_prev, same_album_prev,
        -- metadado de avaliação
        first_decision
    FROM gold_session
    WHERE y IS NOT NULL
    ORDER BY started_at, ended_at, play_id
    """)
