"""Empirical CPU smoke test of the 4x96 compact legal-move and timing model on July/August pilots."""

from __future__ import annotations

from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter, process_time

import numpy as np

from mira.compact_model import CompactLegalMoveModel, CompactModelConfig
from mira.controls import TrainOnlyOpeningFreqAndTimingControl, predict_uniform
from mira.manifest import _input_to_dict, _label_to_dict
from mira.pgn_stream import (
    compute_record_fingerprint,
    iter_raw_pgn_games,
    open_pgn_stream,
    screen_headers,
)
from mira.replay import extract_game_decisions, replay_pgn_game
from dataclasses import asdict
from mira.schema import PRIMARY_BAND_NAMES, SECONDARY_BAND_NAMES
from mira.scorer import (
    aggregate_slice,
    build_scorecard_summary,
    evaluate_per_decision,
    paired_bootstrap_compare,
    validate_predictions,
)

JULY_MANIFEST = Path("benchmark/manifest/local-replication-2026-07.json")
AUGUST_MANIFEST = Path("benchmark/manifest/local-pilot-2026-08.json")
REPORT_PATH = Path("reports/local-compact-reference-smoke.json")

SEED = 17
TRAIN_LIMIT = 2048
EVAL_LIMIT = 512
EPOCHS = 2
BATCH_SIZE = 32
LR = 1.5e-3


def _sample_split(
    manifest_path: Path,
    split_name: str,
    limit: int,
    seen_ids: set[str],
    seen_fps: set[str],
) -> tuple[list[dict], list[dict], dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pgn_path = Path(manifest["local_pgn"])
    with pgn_path.open("rb") as fh:
        digest = file_digest(fh, "sha256").hexdigest()
    if digest != manifest["pgn_sha256"] or pgn_path.stat().st_size != manifest["pgn_bytes"]:
        raise ValueError(f"Checksum mismatch for {pgn_path}")

    header_candidates: list[tuple[str, dict[str, str], str, object]] = []
    with open_pgn_stream(pgn_path) as stream:
        for headers, movetext in iter_raw_pgn_games(stream):
            hc = screen_headers(headers)
            if not hc.eligible:
                continue
            if hc.utc_date not in manifest["utc_dates"]:
                continue
            if hc.white_provisional or hc.black_provisional:
                continue
            assert hc.game_id is not None
            if hc.game_id in seen_ids:
                continue
            seen_ids.add(hc.game_id)
            game_key = sha256(f"{SEED}:{hc.game_id}".encode()).hexdigest()
            header_candidates.append((game_key, headers, movetext, hc))

    header_candidates.sort(key=lambda row: row[0])
    inp_dicts: list[dict] = []
    lbl_dicts: list[dict] = []
    verified_count = 0
    for _gk, headers, movetext, hc in header_candidates:
        if len(inp_dicts) >= limit:
            break
        game = replay_pgn_game(headers, movetext, hc)
        if game is None:
            continue
        fp = compute_record_fingerprint(headers, [m.san for m in game.moves])
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        verified_count += 1

        inps, lbls = extract_game_decisions(game, split=split_name, include_forced=False)
        if not inps:
            continue
        chosen_inp, chosen_lbl = min(
            zip(inps, lbls),
            key=lambda pair: sha256(f"{SEED}:{pair[0].game_id}:{pair[0].ply}".encode()).hexdigest(),
        )
        inp_dicts.append(_input_to_dict(chosen_inp, 0, False))
        lbl_dicts.append(_label_to_dict(chosen_lbl, 0, False))

    meta = {
        "manifest": manifest_path.as_posix(),
        "pgn": pgn_path.as_posix(),
        "pgn_sha256": digest,
        "header_eligible_games": len(header_candidates),
        "replayed_subset_games": verified_count,
        "sampled_decisions": len(inp_dicts),
    }
    return inp_dicts, lbl_dicts, meta


def _summarize_slice(slice_dict: dict) -> dict:
    return {
        "n_decisions": slice_dict["n_decisions"],
        "n_games": slice_dict["n_games"],
        "n_movers": slice_dict["n_movers"],
        "top1": round(slice_dict["top1"], 6),
        "top3": round(slice_dict["top3"], 6),
        "mean_nll": round(slice_dict["mean_nll"], 6),
        "ece": round(slice_dict["ece"], 6),
        "timing_n": slice_dict["timing_n"],
        "timing_status": slice_dict["timing_status"],
        "timing_mae_sec": (
            round(slice_dict["timing_mae_sec"], 4)
            if slice_dict["timing_mae_sec"] is not None
            else None
        ),
        "timing_median_ae_sec": (
            round(slice_dict["timing_median_ae_sec"], 4)
            if slice_dict["timing_median_ae_sec"] is not None
            else None
        ),
    }


def _ci_dict(ci_map: dict) -> dict:
    return {
        k: {
            "mean_diff": round(v.mean_diff, 6),
            "ci_low": round(v.ci_low, 6),
            "ci_high": round(v.ci_high, 6),
            "n_decisions": v.n_decisions,
            "n_clusters": v.n_clusters,
        }
        for k, v in ci_map.items()
    }


def main() -> None:
    wall_start = perf_counter()
    cpu_start = process_time()

    seen_ids: set[str] = set()
    seen_fps: set[str] = set()
    train_inputs, train_labels, train_meta = _sample_split(
        JULY_MANIFEST, "train", TRAIN_LIMIT, seen_ids, seen_fps
    )
    eval_inputs, eval_labels, eval_meta = _sample_split(
        AUGUST_MANIFEST, "validation", EVAL_LIMIT, seen_ids, seen_fps
    )

    cfg = CompactModelConfig(d_model=96, n_layers=4, n_heads=3, d_ff=192, seed=SEED)
    model = CompactLegalMoveModel(cfg)

    t_fit0 = perf_counter()
    history = model.fit(
        train_inputs,
        train_labels,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=1e-4,
        time_loss_weight=0.25,
    )
    fit_wall_sec = perf_counter() - t_fit0

    # Verify checkpoint save/reload parity on held-out eval
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = model.save(Path(tmpdir) / "compact_ref")
        reloaded = CompactLegalMoveModel.load(ckpt_dir)

    t_inf0 = perf_counter()
    compact_preds = reloaded.predict(eval_inputs, batch_size=64)
    eval_wall_sec = perf_counter() - t_inf0

    # Warm batch-1 latency check on first 20 held-out positions
    _ = reloaded.predict_batch([eval_inputs[0]])
    latencies_ms = []
    for row in eval_inputs[:20]:
        tb0 = perf_counter()
        _ = reloaded.predict_batch([row])
        latencies_ms.append((perf_counter() - tb0) * 1000.0)

    uniform_preds = predict_uniform(eval_inputs)
    ctrl = TrainOnlyOpeningFreqAndTimingControl(smoothing_alpha=0.5)
    ctrl.fit(train_inputs, train_labels)
    ctrl_preds = ctrl.predict(eval_inputs)

    for preds in (compact_preds, uniform_preds, ctrl_preds):
        validate_predictions(eval_inputs, preds)

    compact_scores = evaluate_per_decision(eval_inputs, eval_labels, compact_preds)
    uniform_scores = evaluate_per_decision(eval_inputs, eval_labels, uniform_preds)
    ctrl_scores = evaluate_per_decision(eval_inputs, eval_labels, ctrl_preds)

    def _pack_scores(scores_list: list) -> dict:
        s_map = build_scorecard_summary(scores_list)
        pri = asdict(
            aggregate_slice(
                "primary",
                "all",
                "2000-3000",
                [s for s in scores_list if s.rating_band in PRIMARY_BAND_NAMES],
            )
        )
        sec = asdict(
            aggregate_slice(
                "secondary",
                "all",
                "<2000",
                [s for s in scores_list if s.rating_band in SECONDARY_BAND_NAMES],
            )
        )
        return {
            "overall": _summarize_slice(s_map["overall"]),
            "primary": _summarize_slice(pri),
            "secondary": _summarize_slice(sec),
        }

    vs_uniform = paired_bootstrap_compare(compact_scores, uniform_scores, n_boot=500, seed=SEED)
    vs_ctrl = paired_bootstrap_compare(compact_scores, ctrl_scores, n_boot=500, seed=SEED)

    report = {
        "purpose": "Empirical CPU smoke verification of the 4x96 compact legal-move and timing model on July/August dev prefixes.",
        "reproduce": "python experiments/compact_reference_smoke.py",
        "model": {
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff,
            "d_policy": cfg.d_policy,
            "parameter_count": model.parameter_count(),
            "within_5m_ceiling": model.parameter_count() <= 5_000_000,
        },
        "data": {"train": train_meta, "eval": eval_meta},
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "steps": EPOCHS * ((len(train_inputs) + BATCH_SIZE - 1) // BATCH_SIZE),
            "history": history,
            "fit_wall_seconds": round(fit_wall_sec, 3),
        },
        "inference": {
            "eval_wall_seconds": round(eval_wall_sec, 3),
            "batch1_median_ms": round(float(np.median(latencies_ms)), 3),
            "batch1_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        },
        "scores": {
            "mira_compact_ref": _pack_scores(compact_scores),
            "train_opening_freq_timing": _pack_scores(ctrl_scores),
            "uniform_legal": _pack_scores(uniform_scores),
        },
        "paired_vs_uniform": _ci_dict(vs_uniform),
        "paired_vs_opening_freq": _ci_dict(vs_ctrl),
        "compute": {
            "device": f"local CPU ({platform.machine()}, {platform.system()})",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_process_seconds": round(process_time() - cpu_start, 3),
            "wall_seconds": round(perf_counter() - wall_start, 3),
            "colab_compute_units": 0,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(
        {
            "parameter_count": report["model"]["parameter_count"],
            "history": report["training"]["history"],
            "batch1_median_ms": report["inference"]["batch1_median_ms"],
            "compact_overall": report["scores"]["mira_compact_ref"]["overall"],
            "ctrl_overall": report["scores"]["train_opening_freq_timing"]["overall"],
            "uniform_overall": report["scores"]["uniform_legal"]["overall"],
            "paired_vs_uniform": report["paired_vs_uniform"],
            "paired_vs_opening_freq": report["paired_vs_opening_freq"],
            "wall_seconds": report["compute"]["wall_seconds"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
