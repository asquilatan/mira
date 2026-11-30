"""Command-line interface for MIRA Phase 1 benchmark workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

from mira.controls import TrainOnlyOpeningFreqAndTimingControl, predict_uniform
from mira.inventory import render_inventory_markdown, run_inventory, save_inventory_outputs
from mira.manifest import (
    SplitConfig,
    atomic_write_jsonl,
    atomic_write_text,
    build_benchmark_manifest,
    load_jsonl,
)
from mira.scorer import (
    build_scorecard_summary,
    evaluate_per_decision,
    paired_bootstrap_compare,
    render_benchmark_markdown,
)


def _cmd_inventory(args: argparse.Namespace) -> int:
    report = run_inventory(
        pgn_path=args.pgn_path,
        source_sha256=args.sha256,
        default_month=args.default_month,
        include_forced=args.include_forced,
        backend=args.backend,
    )
    if args.json_out and args.md_out:
        save_inventory_outputs(report, args.json_out, args.md_out)
    elif args.md_out:
        atomic_write_text(Path(args.md_out), render_inventory_markdown(report))
    elif args.json_out:
        atomic_write_text(Path(args.json_out), json.dumps(report.to_dict(), indent=2))
    else:
        print(render_inventory_markdown(report))
    return 0


def _cmd_build_manifest(args: argparse.Namespace) -> int:
    cfg = SplitConfig(
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        val_start_timestamp=args.val_start_ts,
        test_start_timestamp=args.test_start_ts,
        max_eval_games_per_cell=args.max_eval_per_cell,
        min_eval_ply=args.min_eval_ply,
        include_forced=args.include_forced,
    )
    manifest = build_benchmark_manifest(args.pgn_paths, args.out_dir, cfg=cfg)
    print(json.dumps(manifest["split_decision_counts"], indent=2))
    return 0


def _cmd_score_controls(args: argparse.Namespace) -> int:
    mdir = Path(args.manifest_dir)
    split = args.split
    train_inputs = load_jsonl(mdir / "inputs_train.jsonl")
    train_labels = load_jsonl(mdir / "labels_train.jsonl")
    eval_inputs = load_jsonl(mdir / f"inputs_{split}.jsonl")
    eval_labels = load_jsonl(mdir / f"labels_{split}.jsonl")

    uniform_preds = predict_uniform(eval_inputs)
    freq_ctrl = TrainOnlyOpeningFreqAndTimingControl(smoothing_alpha=args.alpha)
    freq_ctrl.fit(train_inputs, train_labels)
    freq_preds = freq_ctrl.predict(eval_inputs)

    pred_dir = Path(args.pred_out_dir) if args.pred_out_dir else (mdir / "control_predictions")
    atomic_write_jsonl(pred_dir / f"uniform_{split}.jsonl", uniform_preds)
    atomic_write_jsonl(pred_dir / f"opening_freq_timing_{split}.jsonl", freq_preds)

    u_scores = evaluate_per_decision(eval_inputs, eval_labels, uniform_preds)
    f_scores = evaluate_per_decision(eval_inputs, eval_labels, freq_preds)

    u_summary = build_scorecard_summary(u_scores)
    f_summary = build_scorecard_summary(f_scores)

    game_ci = paired_bootstrap_compare(
        f_scores, u_scores, n_boot=args.n_boot, seed=args.seed, cluster_by="game_id"
    )
    mover_ci = paired_bootstrap_compare(
        f_scores, u_scores, n_boot=args.n_boot, seed=args.seed, cluster_by="mover"
    )

    md = render_benchmark_markdown(
        model_results=[
            ("uniform_legal", u_summary),
            (f"train_opening_freq_timing(alpha={args.alpha})", f_summary),
        ],
        paired_comparisons=[
            ("train_opening_freq_timing", "uniform_legal", game_ci, mover_ci),
        ],
        split_name=split,
    )
    if args.md_out:
        atomic_write_text(Path(args.md_out), md)
    else:
        print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mira", description="MIRA human chess benchmark tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inv = sub.add_parser("inventory", help="Inventory a compressed or plain PGN archive")
    p_inv.add_argument("pgn_path", help="Path to .pgn, .pgn.zst, or .pgn.gz archive")
    p_inv.add_argument("--json-out", help="Optional JSON output path")
    p_inv.add_argument("--md-out", help="Optional Markdown report path")
    p_inv.add_argument("--sha256", help="Optional verified SHA-256 hex digest")
    p_inv.add_argument("--default-month", default="unknown", help="Fallback month if missing")
    p_inv.add_argument("--include-forced", action="store_true", help="Include 1-legal-move positions")
    p_inv.add_argument("--backend", default="auto", choices=["auto", "python", "rust"], help="Parser backend")
    p_inv.set_defaults(func=_cmd_inventory)

    p_man = sub.add_parser("build-manifest", help="Build chronological split manifest and separated input/label JSONL")
    p_man.add_argument("pgn_paths", nargs="+", help="Input PGN file(s)")
    p_man.add_argument("--out-dir", required=True, help="Output manifest directory")
    p_man.add_argument("--seed", type=int, default=17)
    p_man.add_argument("--train-frac", type=float, default=0.6)
    p_man.add_argument("--val-frac", type=float, default=0.2)
    p_man.add_argument("--test-frac", type=float, default=0.2)
    p_man.add_argument("--val-start-ts", type=int, default=None)
    p_man.add_argument("--test-start-ts", type=int, default=None)
    p_man.add_argument("--max-eval-per-cell", type=int, default=5000)
    p_man.add_argument("--min-eval-ply", type=int, default=0)
    p_man.add_argument("--include-forced", action="store_true")
    p_man.set_defaults(func=_cmd_build_manifest)

    p_ctrl = sub.add_parser("score-controls", help="Run uniform and train-only opening-freq/timing controls")
    p_ctrl.add_argument("--manifest-dir", required=True)
    p_ctrl.add_argument("--split", default="validation", choices=["validation", "test"])
    p_ctrl.add_argument("--alpha", type=float, default=0.5)
    p_ctrl.add_argument("--n-boot", type=int, default=1000)
    p_ctrl.add_argument("--seed", type=int, default=17)
    p_ctrl.add_argument("--pred-out-dir", help="Optional directory to save control prediction JSONLs")
    p_ctrl.add_argument("--md-out", help="Optional Markdown scorecard output path")
    p_ctrl.set_defaults(func=_cmd_score_controls)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
