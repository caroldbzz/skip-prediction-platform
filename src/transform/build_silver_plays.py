"""Bronze -> silver: turns the Extended Streaming History into a typed table of plays.

Usage:  python src/transform/build_silver_plays.py

Input:   data/bronze/extended_history/Streaming_History_Audio_*.json  (raw Spotify export)
Output:  data/silver/plays.parquet

What silver does (and does NOT do):
- Music only: podcasts/audiobooks are left out (spotify_track_uri not null).
- Typing: `ts` becomes a UTC TIMESTAMP. In the export, `ts` is when the play
  ENDED, so we derive `started_at = ended_at - ms_played`.
- Privacy: `ip_addr` is dropped right here; nothing in the project uses it.
- Deduplication of identical rows.
- Does NOT define the skip label. The export's `skipped` field is inconsistent across years
  (always false in 2017-2021), so it is kept only as `skipped_raw`; the label is
  derived from `reason_end`/`ms_played` in the gold layer.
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
