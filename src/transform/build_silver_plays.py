"""Bronze -> silver: transforma o Extended Streaming History em uma tabela tipada de reproduções.

Uso:  python src/transform/build_silver_plays.py

Entrada:  data/bronze/extended_history/Streaming_History_Audio_*.json  (export cru do Spotify)
Saída:    data/silver/plays.parquet

O que a silver faz (e o que NÃO faz):
- Só músicas: podcasts/audiobooks ficam de fora (spotify_track_uri não nulo).
- Tipagem: `ts` vira TIMESTAMP UTC. No export, `ts` é o momento em que a reprodução
  TERMINOU; por isso derivamos `started_at = ended_at - ms_played`.
- Privacidade: `ip_addr` é descartado já aqui; não há uso para ele no projeto.
- Deduplicação de linhas idênticas.
- NÃO define o rótulo de skip. O campo `skipped` do export é inconsistente entre anos
  (zerado em 2017-2021), então ele é mantido só como `skipped_raw`; o rótulo será
  derivado de `reason_end`/`ms_played` na camada gold.
"""
from pathlib import Path

import duckdb

BRONZE_GLOB = "data/bronze/extended_history/Streaming_History_Audio_*.json"
SILVER_DIR = Path("data/silver")
OUT = SILVER_DIR / "plays.parquet"

QUERY = f"""
WITH raw AS (
    SELECT * FROM read_json(
        '{BRONZE_GLOB}',
        format = 'array',
        filename = true,
        columns = {{
            ts: 'VARCHAR', platform: 'VARCHAR', ms_played: 'BIGINT', conn_country: 'VARCHAR',
            master_metadata_track_name: 'VARCHAR', master_metadata_album_artist_name: 'VARCHAR',
            master_metadata_album_album_name: 'VARCHAR', spotify_track_uri: 'VARCHAR',
            reason_start: 'VARCHAR', reason_end: 'VARCHAR', shuffle: 'BOOLEAN', skipped: 'BOOLEAN',
            offline: 'BOOLEAN', offline_timestamp: 'BIGINT', incognito_mode: 'BOOLEAN'
        }}
    )
    WHERE spotify_track_uri IS NOT NULL
),
typed AS (
    SELECT DISTINCT
        CAST(strptime(ts, '%Y-%m-%dT%H:%M:%SZ') AS TIMESTAMP)              AS ended_at,
        CAST(strptime(ts, '%Y-%m-%dT%H:%M:%SZ') AS TIMESTAMP)
            - to_milliseconds(ms_played)                                    AS started_at,
        ms_played,
        replace(spotify_track_uri, 'spotify:track:', '')                    AS track_id,
        master_metadata_track_name                                          AS track_name,
        master_metadata_album_artist_name                                   AS artist_name,
        master_metadata_album_album_name                                    AS album_name,
        reason_start,
        reason_end,
        shuffle,
        skipped                                                             AS skipped_raw,
        offline,
        incognito_mode,
        platform                                                            AS platform_raw,
        CASE
            WHEN platform ILIKE 'ios%' OR platform ILIKE 'android%'
                 AND platform NOT ILIKE '%tablet%'                         THEN 'mobile'
            WHEN platform ILIKE '%tablet%' OR platform ILIKE 'ipad%'        THEN 'tablet'
            WHEN platform ILIKE 'windows%' OR platform ILIKE 'osx%'
                 OR platform ILIKE 'linux%' OR platform ILIKE 'os x%'       THEN 'desktop'
            WHEN platform ILIKE '%web%'                                     THEN 'web'
            ELSE 'other'
        END                                                                 AS device_type,
        conn_country
    FROM raw
)
SELECT * FROM typed ORDER BY started_at
"""


def main() -> None:
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"COPY ({QUERY}) TO '{OUT.as_posix()}' (FORMAT PARQUET)")

    n, first, last, tracks, artists = con.execute(
        f"SELECT count(*), min(started_at), max(ended_at), count(DISTINCT track_id), "
        f"count(DISTINCT artist_name) FROM '{OUT.as_posix()}'"
    ).fetchone()
    print(f"Silver gravada em {OUT}")
    print(f"  {n:,} reproduções | {tracks:,} faixas | {artists:,} artistas | {first} -> {last}")
    print(con.execute(
        f"SELECT device_type, count(*) n FROM '{OUT.as_posix()}' GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall())


if __name__ == "__main__":
    main()
