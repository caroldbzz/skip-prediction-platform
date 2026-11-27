"""Utilitários de teste: monta uma silver sintética e roda a gold sobre ela.

Nada aqui lê `data/`: todos os testes usam reproduções inventadas.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "transform"))

from build_gold import build_training_set  # noqa: E402

# Esquema da silver (mesma ordem de colunas de build_silver_plays.py)
SILVER_COLUMNS = {
    "ended_at": "TIMESTAMP", "started_at": "TIMESTAMP", "ms_played": "BIGINT",
    "track_id": "VARCHAR", "track_name": "VARCHAR", "artist_name": "VARCHAR",
    "album_name": "VARCHAR", "reason_start": "VARCHAR", "reason_end": "VARCHAR",
    "shuffle": "BOOLEAN", "skipped_raw": "BOOLEAN", "offline": "BOOLEAN",
    "incognito_mode": "BOOLEAN", "platform_raw": "VARCHAR", "device_type": "VARCHAR",
    "conn_country": "VARCHAR",
}


def make_silver(tmp_path: Path, plays: list[dict]) -> Path:
    """Grava uma silver sintética. Cada dict tem `start` (ISO, UTC) e `ms`; o resto é opcional."""
    rows = []
    for i, p in enumerate(plays):
        p = dict(p)
        start = datetime.fromisoformat(p.pop("start"))
        ms = p.pop("ms")
        row = {
            "ended_at": start + timedelta(milliseconds=ms), "started_at": start, "ms_played": ms,
            "track_id": f"t{i}", "track_name": f"faixa {i}", "artist_name": "a", "album_name": "al",
            "reason_start": "trackdone", "reason_end": "trackdone", "shuffle": False,
            "skipped_raw": None, "offline": False, "incognito_mode": False,
            "platform_raw": "android", "device_type": "mobile", "conn_country": "BR",
        }
        row.update(p)
        rows.append(row)

    path = tmp_path / "plays.parquet"
    con = duckdb.connect()
    cols = ", ".join(f"{c} {t}" for c, t in SILVER_COLUMNS.items())
    con.execute(f"CREATE TABLE silver ({cols})")
    placeholders = ", ".join("?" for _ in SILVER_COLUMNS)
    con.executemany(
        f"INSERT INTO silver VALUES ({placeholders})",
        [[r[c] for c in SILVER_COLUMNS] for r in rows],
    )
    con.execute(f"COPY silver TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.close()
    return path


def run(tmp_path: Path, plays: list[dict]) -> list[dict]:
    """Roda a gold sobre as reproduções sintéticas e devolve as linhas ordenadas por início."""
    path = make_silver(tmp_path, plays)
    con = duckdb.connect()
    rel = build_training_set(con, path)
    cols = rel.columns
    out = [dict(zip(cols, r)) for r in rel.fetchall()]
    return sorted(out, key=lambda r: (r["started_at"], r["play_id"]))
