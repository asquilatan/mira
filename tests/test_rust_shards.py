"""Verify bit-for-bit tensor, label, and sampling parity between Rust encode-shards and Python."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import zstandard as zstd

from mira.compact_inputs import encode_compact_input
from mira.compact_model import CompactLegalMoveModel, CompactModelConfig, ContextScaler
from mira.inventory import find_rust_binary
from mira.pgn_stream import compute_record_fingerprint, iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import extract_game_decisions, replay_pgn_game
from mira.scorer import evaluate_per_decision, validate_predictions
from mira.schema import ALL_BAND_NAMES, TARGET_SPEEDS
from mira.shards import (
    PackedShardDataset,
    actions_to_legal_uci,
    encode_pgn_to_shards,
    fit_compact_model_on_shards,
    predict_on_shards,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"


def _python_reference_all_plies():
    seen_ids: set[str] = set()
    seen_fps: set[str] = set()
    rows = []
    with open_pgn_stream(FIXTURE) as stream:
        for headers, movetext in iter_raw_pgn_games(stream):
            hc = screen_headers(headers)
            if not hc.eligible:
                continue
            assert hc.game_id is not None
            if hc.game_id in seen_ids:
                continue
            game = replay_pgn_game(headers, movetext, hc)
            if game is None:
                continue
            fp = compute_record_fingerprint(headers, [m.san for m in game.moves])
            if fp in seen_fps:
                continue
            seen_ids.add(hc.game_id)
            seen_fps.add(fp)
            inps, lbls = extract_game_decisions(game, split="train", include_forced=False)
            for inp, lbl in zip(inps, lbls, strict=True):
                enc = encode_compact_input(inp)
                rows.append((inp, lbl, enc))
    return rows


@pytest.mark.skipif(find_rust_binary() is None, reason="mira_fast binary not built")
def test_rust_python_all_plies_tensor_exact_parity(tmp_path: Path):
    ref_rows = _python_reference_all_plies()

    zst_path = tmp_path / "fixture.pgn.zst"
    zst_path.write_bytes(zstd.ZstdCompressor().compress(FIXTURE.read_bytes()))

    shard_dir = tmp_path / "shards_all"
    manifest = encode_pgn_to_shards(zst_path, shard_dir, mode="all-plies", write_meta=True)
    assert manifest["total_decisions"] == len(ref_rows)

    ds = PackedShardDataset(shard_dir)
    assert len(ds) == len(ref_rows)
    sh_inps, sh_lbls = ds.load_scorer_inputs_and_labels()
    assert len(sh_inps) == len(ref_rows)

    batch = ds.get_batch(range(len(ds)), ContextScaler.identity(), include_legal_uci=True)
    for idx, (py_inp, py_lbl, py_enc) in enumerate(ref_rows):
        assert sh_inps[idx]["decision_id"] == py_inp.decision_id
        assert sh_inps[idx]["speed"] == py_inp.speed
        assert sh_inps[idx]["rating_band"] == py_inp.rating_band
        assert sh_lbls[idx]["human_uci"] == py_lbl.human_uci
        assert sh_lbls[idx]["duration_status"] == py_lbl.duration_status
        if py_lbl.duration_status == "ok":
            assert sh_lbls[idx]["target_duration_sec"] == pytest.approx(py_lbl.target_duration_sec, abs=1e-4)
        else:
            assert sh_lbls[idx]["target_duration_sec"] is None

        np.testing.assert_array_equal(batch.squares[idx], py_enc.squares)
        np.testing.assert_allclose(batch.context[idx], py_enc.context, rtol=1e-6, atol=1e-6)

        m = len(py_enc.legal_uci)
        assert batch.action_mask[idx, :m].all()
        assert not batch.action_mask[idx, m:].any()
        np.testing.assert_array_equal(batch.actions[idx, :m], py_enc.actions)
        assert batch.legal_uci[idx] == py_enc.legal_uci
        assert actions_to_legal_uci(batch.actions[idx, :m].astype(np.uint8)) == py_enc.legal_uci
        if m > 0:
            assert batch.target_action_idx[idx] == py_enc.legal_uci.index(py_lbl.human_uci)
        else:
            assert batch.target_action_idx[idx] == -1


@pytest.mark.skipif(find_rust_binary() is None, reason="mira_fast binary not built")
def test_rust_bounded_sampling_parity_and_training(tmp_path: Path):
    shard_dir = tmp_path / "shards_sampled"
    encode_pgn_to_shards(FIXTURE, shard_dir, mode="one-per-game", seed=17, max_games=5, write_meta=True)
    ds = PackedShardDataset(shard_dir)
    assert len(ds) == 5
    sh_inps, sh_lbls = ds.load_scorer_inputs_and_labels()

    # Check exact deterministic selection matching SHA-256(17:game_id) and SHA-256(17:game_id:ply)
    all_rows = _python_reference_all_plies()
    by_gid: dict[str, list] = {}
    for inp, lbl, _ in all_rows:
        by_gid.setdefault(inp.game_id, []).append((inp, lbl))
    expected_gids = sorted(by_gid.keys(), key=lambda g: sha256(f"17:{g}".encode()).hexdigest())[:5]
    assert [r["game_id"] for r in sh_inps] == expected_gids
    for row, gid in zip(sh_inps, expected_gids, strict=True):
        expected_ply = min(
            (inp.ply for inp, _ in by_gid[gid]),
            key=lambda p: sha256(f"17:{gid}:{p}".encode()).hexdigest(),
        )
        assert row["ply"] == expected_ply

    # Verify training + scoring directly from shards
    cfg = CompactModelConfig(d_model=16, n_layers=2, n_heads=2, d_ff=32, d_policy=8, d_time_hidden=16)
    model = CompactLegalMoveModel(cfg)
    hist = fit_compact_model_on_shards(model, ds, epochs=6, batch_size=2, lr=5e-3)
    assert hist[-1]["policy_loss"] < hist[0]["policy_loss"]

    preds = predict_on_shards(model, ds, [r["decision_id"] for r in sh_inps])
    validate_predictions(sh_inps, preds)
    scores = evaluate_per_decision(sh_inps, sh_lbls, preds)
    assert len(scores) == 5
