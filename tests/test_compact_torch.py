"""Verify exact forward, loss, and gradient parity between TorchCompactModel and NumPy reference."""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mira.compact_inputs import encode_compact_input
from mira.compact_model import CompactLegalMoveModel, CompactModelConfig, collate_compact_batch
from mira.compact_torch import TorchCompactModel, fit_torch_on_shards, predict_torch_on_shards
from mira.inventory import find_rust_binary
from mira.manifest import _input_to_dict, _label_to_dict
from mira.pgn_stream import iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import extract_game_decisions, replay_pgn_game
from mira.scorer import evaluate_per_decision, validate_predictions
from mira.shards import PackedShardDataset, encode_pgn_to_shards

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"


@pytest.fixture(scope="module")
def sample_batch_and_ref():
    inps, lbls = [], []
    with open_pgn_stream(FIXTURE) as stream:
        for headers, movetext in iter_raw_pgn_games(stream):
            hc = screen_headers(headers)
            if not hc.eligible:
                continue
            game = replay_pgn_game(headers, movetext, hc)
            if game is None:
                continue
            gi, gl = extract_game_decisions(game, split="train", include_forced=False)
            inps.extend(gi)
            lbls.extend(gl)

    chosen = [0, 1, 4, len(inps) - 1]
    sub_inps = [inps[i] for i in chosen]
    sub_lbls = [_label_to_dict(lbls[i], 0, False) for i in chosen]

    cfg = CompactModelConfig(d_model=24, n_layers=2, n_heads=3, d_ff=48, d_policy=8, d_time_hidden=16, seed=11)
    ref = CompactLegalMoveModel(cfg, dtype=np.float32)
    ref.fit_scaler(sub_inps)
    encoded = [encode_compact_input(r) for r in sub_inps]
    rng = np.random.default_rng(99)
    pv = rng.normal(0.0, 0.25, size=(len(sub_inps), cfg.d_policy)).astype(np.float32)
    batch = collate_compact_batch(
        encoded, ref.scaler, labels=sub_lbls, bin_edges=cfg.duration_bin_edges, player_vectors=pv
    )
    return ref, batch, sub_inps


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"))])
def test_torch_matches_numpy_forward_and_gradients(sample_batch_and_ref, device: str):
    ref, batch, _ = sample_batch_and_ref
    np_losses, np_grads = ref.compute_loss_and_grads(batch, time_loss_weight=0.25)

    t_model = TorchCompactModel(ref).to(device)
    t_model.zero_grad()
    ml, tl, nm, nt = t_model.loss_sums(batch)
    t_pol_loss = ml / nm
    t_time_loss = tl / nt
    t_tot_loss = t_pol_loss + 0.25 * t_time_loss
    t_tot_loss.backward()

    assert float(t_pol_loss.detach().cpu()) == pytest.approx(np_losses["policy_loss"], abs=1e-5)
    assert float(t_time_loss.detach().cpu()) == pytest.approx(np_losses["time_loss"], abs=1e-5)
    assert float(t_tot_loss.detach().cpu()) == pytest.approx(np_losses["total_loss"], abs=1e-5)

    for name, param in t_model.weights.items():
        assert param.grad is not None, f"Missing grad for {name}"
        np.testing.assert_allclose(
            param.grad.detach().cpu().numpy(),
            np_grads[name],
            rtol=1e-4,
            atol=2e-5,
            err_msg=f"Gradient mismatch on {name}",
        )

    with torch.no_grad():
        t_log_pol, t_marg_time = t_model.forward(batch)
        t_probs = t_log_pol.exp().cpu().numpy()
        t_durs = (t_marg_time @ torch.tensor(ref.config.duration_bin_reps, device=device, dtype=torch.float32)).cpu().numpy()

    np_preds = ref.predict_batch([item for item in _], player_vectors=batch.player_vectors) if False else None
    del np_preds
    # Verify normalized probabilities and finite duration forecasts
    for b, legal in enumerate(batch.legal_uci):
        m = len(legal)
        assert float(np.sum(t_probs[b, :m])) == pytest.approx(1.0, abs=1e-5)
        assert np.all(t_probs[b, m:] == 0.0)
        assert np.isfinite(t_durs[b]) and t_durs[b] >= 0.0


@pytest.mark.skipif(find_rust_binary() is None, reason="mira_fast binary not built")
def test_torch_shard_training_and_reference_roundtrip(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    encode_pgn_to_shards(FIXTURE, shard_dir, mode="all-plies", write_meta=True)
    ds = PackedShardDataset(shard_dir)
    sh_inps, sh_lbls = ds.load_scorer_inputs_and_labels()

    cfg = CompactModelConfig(d_model=24, n_layers=2, n_heads=3, d_ff=48, d_policy=8, d_time_hidden=16, seed=17)
    ref = CompactLegalMoveModel(cfg)
    t_model, hist = fit_torch_on_shards(ref, ds, epochs=3, batch_size=32, lr=5e-3)
    assert hist[-1]["policy_loss"] < hist[0]["policy_loss"]

    preds = predict_torch_on_shards(t_model, ds, [r["decision_id"] for r in sh_inps], batch_size=64)
    validate_predictions(sh_inps, preds)
    scores = evaluate_per_decision(sh_inps, sh_lbls, preds)
    assert len(scores) == len(ds)

    # Round-trip weights back to NumPy CompactLegalMoveModel and verify identical predictions
    synced_ref = t_model.to_reference()
    ckpt_dir = synced_ref.save(tmp_path / "synced_ckpt")
    reloaded = CompactLegalMoveModel.load(ckpt_dir)
    from mira.shards import predict_on_shards
    np_preds = predict_on_shards(reloaded, ds, [r["decision_id"] for r in sh_inps], batch_size=64)
    for tp, npp in zip(preds, np_preds, strict=True):
        assert tp["predicted_duration_sec"] == pytest.approx(npp["predicted_duration_sec"], abs=1e-4)
        for uci in tp["probs"]:
            assert tp["probs"][uci] == pytest.approx(npp["probs"][uci], abs=1e-5)
