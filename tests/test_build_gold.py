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


# --- Tarefa 2: features de sessão ----------------------------------------------------------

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


def test_prev_context_by_start_order(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=200_000, artist_name="x", album_name="ab"),
        dict(start="2024-03-01T12:03:30", ms=200_000, artist_name="x", album_name="ab"),
        dict(start="2024-03-01T12:07:00", ms=200_000, artist_name="y", album_name="ab"),
    ])
    assert rows[1]["same_artist_prev"] is True and rows[1]["gap_prev_seconds"] == pytest.approx(10.0)
    assert rows[2]["same_artist_prev"] is False and rows[2]["same_album_prev"] is True
    assert rows[1]["session_minutes"] == pytest.approx(3.5)
    assert rows[1]["prev_ms_played_log"] == pytest.approx(math.log1p(200_000))
    assert rows[1]["prev_reason_end"] == "trackdone"


# --- Tarefa 3: afinidade e estado ----------------------------------------------------------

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
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=200_000),
        dict(start="2024-03-01T12:00:00", ms=200_000, platform_raw="ios"),
    ])
    assert all(r["artist_first_time"] is True and r["user_plays_24h"] == 0 for r in rows)


def test_smoothing_and_windows(tmp_path):
    plays = [dict(start=f"2024-03-{d:02d}T12:00:00", ms=3_000, reason_end="fwdbtn") for d in (1, 2)]
    plays.append(dict(start="2024-03-20T12:00:00", ms=200_000))
    r = run(tmp_path, plays)[-1]
    assert r["user_skip_rate_30d"] == pytest.approx(1.0)
    assert r["user_skip_rate_7d"] is None                      # nada nos últimos 7 dias
    assert r["artist_skip_rate_smooth"] == pytest.approx((2 + 20 * 1.0) / (2 + 20))
    assert r["artist_plays_30d"] == 2


def test_track_history_is_per_track(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=3_000, reason_end="fwdbtn", track_id="same"),
        dict(start="2024-03-01T12:00:03", ms=200_000, track_id="other"),
        dict(start="2024-03-03T12:00:00", ms=200_000, track_id="same"),
    ])
    r = rows[-1]
    assert r["track_prior_plays_log"] == pytest.approx(math.log1p(1)) and r["track_prior_labeled"] == 1
    assert r["track_days_since_last"] == pytest.approx(2.0)
    # p_ref = taxa do usuário em 30 dias = 1 skip / 2 rotulados
    assert r["track_skip_rate_smooth"] == pytest.approx((1 + 20 * 0.5) / (1 + 20))


# --- Revisão final: empates e faixa anterior ainda tocando ---------------------------------

def test_same_start_ties_are_not_each_others_previous(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=200_000, artist_name="x"),
        dict(start="2024-03-01T12:00:00", ms=250_000, artist_name="x", platform_raw="ios"),
    ])
    for r in rows:
        assert r["same_artist_prev"] is None and r["gap_prev_seconds"] is None


@pytest.mark.parametrize("ms_a, end_a", [(20_000, "fwdbtn"), (200_000, "trackdone")])
def test_gap_does_not_reveal_unfinished_previous(tmp_path, ms_a, end_a):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=ms_a, reason_end=end_a),
        dict(start="2024-03-01T12:00:10", ms=200_000, platform_raw="ios"),   # A ainda tocando
    ])
    assert rows[-1]["gap_prev_seconds"] is None and rows[-1]["same_artist_prev"] is True


def test_gap_is_whole_seconds(tmp_path):
    # a fração de segundo de started_at vem do próprio ms_played: não pode virar feature
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=200_000),                        # termina 12:03:20
        dict(start="2024-03-01T12:03:23.400", ms=200_000),
    ])
    assert rows[1]["gap_prev_seconds"] == 3.0


def test_tied_events_resolve_by_latest_end(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=0, reason_end="fwdbtn"),
        dict(start="2024-03-01T12:00:00", ms=3_000, platform_raw="ios"),      # trackdone, termina por último
        dict(start="2024-03-01T12:00:04", ms=200_000),
    ])
    last = rows[-1]
    assert last["prev_skip"] == 0 and last["skip_run_length"] == 0 and last["session_labeled"] == 2


def test_same_second_browsing_skips_count_in_run(tmp_path):
    rows = run(tmp_path, [
        dict(start="2024-03-01T12:00:00", ms=0, reason_end="fwdbtn"),
        dict(start="2024-03-01T12:00:00", ms=0, reason_end="fwdbtn", platform_raw="ios"),
        dict(start="2024-03-01T12:00:01", ms=200_000),
    ])
    assert rows[-1]["prev_skip"] == 1 and rows[-1]["skip_run_length"] == 2


def test_build_is_deterministic_across_threads(tmp_path):
    import duckdb
    from conftest import make_silver
    from build_gold import build_training_set
    plays = []
    for i in range(60):
        base = f"2024-03-01T{10 + i // 30:02d}:{(i % 30) * 2:02d}:00"
        plays += [dict(start=base, ms=0, reason_end="fwdbtn"),
                  dict(start=base, ms=1_000, reason_end="trackdone", platform_raw="ios"),
                  dict(start=base, ms=2_000, reason_end="backbtn", platform_raw="web")]
    path = make_silver(tmp_path, plays)
    results = []
    for threads in (1, 8):
        con = duckdb.connect()
        con.execute(f"SET threads = {threads}")
        results.append(sorted(build_training_set(con, path).fetchall(), key=lambda r: r[0]))
    assert results[0] == results[1]
