"""Verify bit-for-bit inventory parity between Python reference engine and Rust mira_fast."""

from __future__ import annotations

from pathlib import Path
import pytest
import zstandard as zstd

from mira.inventory import find_rust_binary, run_inventory_python, run_inventory_rust

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"


@pytest.mark.skipif(find_rust_binary() is None, reason="mira_fast binary not built")
def test_rust_python_inventory_exact_parity(tmp_path: Path):
    py_rep = run_inventory_python(FIXTURE)
    rs_rep = run_inventory_rust(FIXTURE)

    assert rs_rep.total_records_read == py_rep.total_records_read
    assert rs_rep.header_eligible_games == py_rep.header_eligible_games
    assert rs_rep.replay_verified_games == py_rep.replay_verified_games
    assert rs_rep.exclusions == py_rep.exclusions
    assert len(rs_rep.cells) == len(py_rep.cells)

    for py_c, rs_c in zip(py_rep.cells, rs_rep.cells):
        assert rs_c.month == py_c.month
        assert rs_c.speed == py_c.speed
        assert rs_c.rating_band == py_c.rating_band
        assert rs_c.observed_min_elo == py_c.observed_min_elo
        assert rs_c.observed_max_elo == py_c.observed_max_elo
        assert rs_c.header_games == py_c.header_games
        assert rs_c.replay_verified_games == py_c.replay_verified_games
        assert rs_c.total_plies == py_c.total_plies
        assert rs_c.forced_plies == py_c.forced_plies
        assert rs_c.decisions == py_c.decisions
        assert rs_c.unique_movers == py_c.unique_movers
        assert pytest.approx(rs_c.top5_mover_share, abs=1e-12) == py_c.top5_mover_share
        assert pytest.approx(rs_c.max_mover_share, abs=1e-12) == py_c.max_mover_share
        assert rs_c.titled_movers == py_c.titled_movers
        assert rs_c.titled_decisions == py_c.titled_decisions
        assert rs_c.decisions_missing_post_clk == py_c.decisions_missing_post_clk
        assert rs_c.decisions_with_prior_clk == py_c.decisions_with_prior_clk
        assert rs_c.decisions_with_usable_duration == py_c.decisions_with_usable_duration
        assert rs_c.complete_clock_games == py_c.complete_clock_games

    # Also test .pgn.zst input through Rust binary
    zst_path = tmp_path / "fixture.pgn.zst"
    zst_path.write_bytes(zstd.ZstdCompressor().compress(FIXTURE.read_bytes()))
    rs_zst = run_inventory_rust(zst_path)
    assert rs_zst.telemetry.decompressed_bytes == FIXTURE.stat().st_size
    assert rs_zst.replay_verified_games == py_rep.replay_verified_games
    assert rs_zst.exclusions == py_rep.exclusions
    assert rs_zst.cells == rs_rep.cells
