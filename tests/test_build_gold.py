"""Testes da camada gold sobre reproduções sintéticas.

Os casos de vazamento (sobreposição, tolerância, o próprio resultado) são o ponto principal:
cada feature só pode usar o que se sabia quando a faixa começou.
"""
import math

import pytest

from conftest import run


# --- Tarefa 1: rótulo, sessões, horário local e split -------------------------------------

def test_label_rule(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=29_000, reason_end="fwdbtn"),      # 1
        dict(start="2024-03-01T12:01:00", ms=31_000, reason_end="fwdbtn"),      # excluído
        dict(start="2024-03-01T12:02:00", ms=10_000, reason_end="backbtn"),     # 1
        dict(start="2024-03-01T12:03:00", ms=200_000, reason_end="trackdone"),  # 0
        dict(start="2024-03-01T12:07:00", ms=5_000, reason_end="endplay"),      # excluído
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
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=200_000),
        dict(start="2024-03-01T12:00:00", ms=200_000, platform_raw="ios"),
        dict(start="2024-03-01T12:10:00", ms=1_000, reason_end="logout"),
    ])
    assert len(rows) == 2 and len({r["play_id"] for r in rows}) == 2
