"""Deterministic chronological splitting, decision sampling, and atomic manifest export."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Optional

from mira import __version__
from mira.pgn_stream import (
    compute_record_fingerprint,
    iter_raw_pgn_games,
    open_pgn_stream,
    screen_headers,
)
from mira.replay import DecisionInput, DecisionLabel, ReplayedGame, extract_game_decisions, replay_pgn_game
from mira.schema import TARGET_SPEEDS, ALL_BAND_NAMES, ExclusionReason


def file_sha256(path: Path | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text via a temporary file and atomic rename (TEST-101)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> tuple[int, str]:
    """Stream JSONL records to a temporary file, return (row_count, sha256), and rename atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    h = hashlib.sha256()
    count = 0
    with open(tmp, "wb") as f:
        for rec in records:
            line = (json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            f.write(line)
            h.update(line)
            count += 1
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return count, h.hexdigest()


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_key_hex(*parts: object) -> str:
    payload = ":".join(str(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceArchiveEntry:
    archive_id: str
    url: str
    month: str
    local_path: str
    compressed_bytes: int
    sha256: str
    checksum_verified: bool
    retention_policy: str
    baseline_cutoffs: dict[str, str]
    post_all_baseline_cutoffs: bool


def build_source_manifest_entry(
    archive_id: str,
    url: str,
    month: str,
    local_path: Path | str,
    expected_sha256: Optional[str] = None,
    retention_policy: str = "pending_owner_confirmation",
    compute_hash: bool = True,
) -> SourceArchiveEntry:
    p = Path(local_path)
    size = p.stat().st_size if p.exists() else 0
    actual_sha = file_sha256(p) if (compute_hash and p.exists()) else (expected_sha256 or "")
    verified = bool(expected_sha256 and actual_sha and actual_sha.lower() == expected_sha256.lower())
    baseline_cutoffs = {
        "maia3": "2025-07",
        "marvin": "2025-12",
        "allie_2_1": "2026-08",
    }
    post_cutoffs = bool(re.fullmatch(r"\d{4}-\d{2}", month)) and month > max(baseline_cutoffs.values())
    return SourceArchiveEntry(
        archive_id=archive_id,
        url=url,
        month=month,
        local_path=str(p),
        compressed_bytes=size,
        sha256=actual_sha,
        checksum_verified=verified,
        retention_policy=retention_policy,
        baseline_cutoffs=baseline_cutoffs,
        post_all_baseline_cutoffs=post_cutoffs,
    )


@dataclass(frozen=True)
class SplitConfig:
    """Chronological splitting and deterministic sampling settings."""

    seed: int = 17
    train_frac: float = 0.6
    val_frac: float = 0.2
    test_frac: float = 0.2
    val_start_timestamp: Optional[int] = None
    test_start_timestamp: Optional[int] = None
    max_eval_games_per_cell: int = 5000
    min_eval_ply: int = 0
    include_forced: bool = False


def _assign_splits(
    games: list[tuple[ReplayedGame, str]],
    cfg: SplitConfig,
) -> dict[str, list[ReplayedGame]]:
    """Assign deduplicated games chronologically to train, validation, and test."""
    # Sort chronologically by (utc_timestamp, game_id) for complete order invariance
    ordered = sorted(
        games,
        key=lambda item: (item[0].header.utc_timestamp or 0, item[0].header.game_id or ""),
    )

    splits: dict[str, list[ReplayedGame]] = {"train": [], "validation": [], "test": []}
    if cfg.val_start_timestamp is not None and cfg.test_start_timestamp is not None:
        if cfg.val_start_timestamp > cfg.test_start_timestamp:
            raise ValueError("val_start_timestamp must not exceed test_start_timestamp")
        for g, _fp in ordered:
            ts = g.header.utc_timestamp or 0
            if ts >= cfg.test_start_timestamp:
                splits["test"].append(g)
            elif ts >= cfg.val_start_timestamp:
                splits["validation"].append(g)
            else:
                splits["train"].append(g)
    else:
        n = len(ordered)
        if abs((cfg.train_frac + cfg.val_frac + cfg.test_frac) - 1.0) > 1e-6:
            raise ValueError("Split fractions must sum to 1.0")
        n_train = int(round(n * cfg.train_frac))
        n_val = int(round(n * cfg.val_frac))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        for idx, (g, _fp) in enumerate(ordered):
            if idx < n_train:
                splits["train"].append(g)
            elif idx < n_train + n_val:
                splits["validation"].append(g)
            else:
                splits["test"].append(g)

    # Strict disjointness check (TEST-101)
    seen: dict[str, str] = {}
    for sname, slist in splits.items():
        for g in slist:
            gid = g.header.game_id
            assert gid is not None
            if gid in seen:
                raise AssertionError(f"Game ID {gid} duplicated across splits {seen[gid]} and {sname}")
            seen[gid] = sname
    return splits


def _input_to_dict(
    inp: DecisionInput,
    train_position_freq: int,
    mover_seen_in_train: bool,
) -> dict[str, Any]:
    return {
        "decision_id": inp.decision_id,
        "game_id": inp.game_id,
        "split": inp.split,
        "ply": inp.ply,
        "side_to_move": inp.side_to_move,
        "speed": inp.speed,
        "time_control": inp.time_control,
        "base_seconds": inp.base_seconds,
        "increment_seconds": inp.increment_seconds,
        "white_elo": inp.white_elo,
        "black_elo": inp.black_elo,
        "mover_elo": inp.mover_elo,
        "opponent_elo": inp.opponent_elo,
        "rating_band": inp.rating_band,
        "fen": inp.fen,
        "epd_key": inp.epd_key,
        "prefix_uci": list(inp.prefix_uci),
        "prefix_san": list(inp.prefix_san),
        "prefix_post_clocks": list(inp.prefix_post_clocks),
        "mover_last_clk": inp.mover_last_clk,
        "opp_last_clk": inp.opp_last_clk,
        "mover_pre_clk_est": inp.mover_pre_clk_est,
        "has_complete_prefix_clocks": inp.has_complete_prefix_clocks,
        "legal_uci": list(inp.legal_uci),
        "num_legal_moves": inp.num_legal_moves,
        "train_position_freq": train_position_freq,
        "mover_seen_in_train": mover_seen_in_train,
    }


def _label_to_dict(
    lbl: DecisionLabel,
    train_position_freq: int,
    mover_seen_in_train: bool,
) -> dict[str, Any]:
    return {
        "decision_id": lbl.decision_id,
        "game_id": lbl.game_id,
        "split": lbl.split,
        "ply": lbl.ply,
        "speed": lbl.speed,
        "rating_band": lbl.rating_band,
        "mover": lbl.mover,
        "mover_elo": lbl.mover_elo,
        "human_uci": lbl.human_uci,
        "human_san": lbl.human_san,
        "post_clk": lbl.post_clk,
        "target_duration_sec": lbl.target_duration_sec,
        "duration_status": lbl.duration_status,
        "mover_pre_clk_est": lbl.mover_pre_clk_est,
        "has_complete_game_clocks": lbl.has_complete_game_clocks,
        "is_capture": lbl.is_capture,
        "is_check": lbl.is_check,
        "is_promotion": lbl.is_promotion,
        "num_legal_moves": lbl.num_legal_moves,
        "train_position_freq": train_position_freq,
        "mover_seen_in_train": mover_seen_in_train,
    }


def build_benchmark_manifest(
    pgn_paths: list[Path | str],
    output_dir: Path | str,
    cfg: Optional[SplitConfig] = None,
    source_entries: Optional[list[SourceArchiveEntry]] = None,
) -> dict[str, Any]:
    """Ingest PGN archive(s), deduplicate, split chronologically, and export manifest files."""
    if cfg is None:
        cfg = SplitConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    exclusions: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_fps: set[str] = set()
    unique_games: list[tuple[ReplayedGame, str]] = []

    for p in pgn_paths:
        with open_pgn_stream(p) as stream:
            for headers, movetext in iter_raw_pgn_games(stream):
                hc = screen_headers(headers)
                if not hc.eligible:
                    assert hc.exclusion_reason is not None
                    exclusions[hc.exclusion_reason.value] += 1
                    continue
                assert hc.game_id is not None
                if hc.game_id in seen_ids:
                    exclusions[ExclusionReason.DUPLICATE_GAME_ID.value] += 1
                    continue
                replayed = replay_pgn_game(headers, movetext, hc)
                if replayed is None:
                    exclusions[ExclusionReason.MALFORMED_OR_ILLEGAL_MOVETEXT.value] += 1
                    continue
                fp = compute_record_fingerprint(headers, [m.san for m in replayed.moves])
                if fp in seen_fps:
                    exclusions[ExclusionReason.DUPLICATE_RECORD.value] += 1
                    continue
                seen_ids.add(hc.game_id)
                seen_fps.add(fp)
                unique_games.append((replayed, fp))

    splits = _assign_splits(unique_games, cfg)

    # First extract all train decisions to compute train-only position familiarity and seen movers
    train_inputs: list[DecisionInput] = []
    train_labels: list[DecisionLabel] = []
    train_pos_counts: Counter[tuple[str, str]] = Counter()
    train_movers: set[str] = set()

    for g in splits["train"]:
        g_inps, g_lbls = extract_game_decisions(g, split="train", include_forced=cfg.include_forced)
        for inp, lbl in zip(g_inps, g_lbls):
            train_inputs.append(inp)
            train_labels.append(lbl)
            train_pos_counts[(inp.speed, inp.epd_key)] += 1
            train_movers.add(lbl.mover)

    # Sample evaluation splits: 1 decision per game by lowest SHA-256(seed:game_id:ply),
    # then cap per (speed, rating_band) cell in SHA-256(seed:game_id) order (TASK-003).
    split_records: dict[str, tuple[list[DecisionInput], list[DecisionLabel]]] = {
        "train": (train_inputs, train_labels)
    }

    for eval_split in ("validation", "test"):
        candidates_by_cell: dict[tuple[str, str], list[tuple[str, DecisionInput, DecisionLabel]]] = defaultdict(list)
        for g in splits[eval_split]:
            g_inps, g_lbls = extract_game_decisions(g, split=eval_split, include_forced=cfg.include_forced)
            filtered = [
                (inp, lbl) for inp, lbl in zip(g_inps, g_lbls) if inp.ply >= cfg.min_eval_ply
            ]
            if not filtered:
                continue
            chosen_inp, chosen_lbl = min(
                filtered,
                key=lambda pair: sha256_key_hex(cfg.seed, pair[0].game_id, pair[0].ply),
            )
            game_hash = sha256_key_hex(cfg.seed, chosen_inp.game_id)
            candidates_by_cell[(chosen_inp.speed, chosen_inp.rating_band)].append(
                (game_hash, chosen_inp, chosen_lbl)
            )

        selected_pairs: list[tuple[DecisionInput, DecisionLabel]] = []
        for (_spd, _band), items in sorted(candidates_by_cell.items()):
            items.sort(key=lambda x: x[0])
            for _gh, inp, lbl in items[: cfg.max_eval_games_per_cell]:
                selected_pairs.append((inp, lbl))

        selected_pairs.sort(key=lambda pair: (pair[0].speed, pair[0].rating_band, pair[0].decision_id))
        split_records[eval_split] = (
            [p[0] for p in selected_pairs],
            [p[1] for p in selected_pairs],
        )

    files_meta: dict[str, dict[str, Any]] = {}
    cell_summary: dict[str, dict[str, int]] = {}
    split_decision_counts: dict[str, int] = {}

    for sname in ("train", "validation", "test"):
        inps, lbls = split_records[sname]
        split_decision_counts[sname] = len(inps)

        cell_counts: Counter[str] = Counter()
        input_dicts = []
        label_dicts = []
        for inp, lbl in zip(inps, lbls):
            freq = train_pos_counts.get((inp.speed, inp.epd_key), 0)
            seen_mover = lbl.mover in train_movers
            input_dicts.append(_input_to_dict(inp, freq, seen_mover))
            label_dicts.append(_label_to_dict(lbl, freq, seen_mover))
            cell_counts[f"{inp.speed}:{inp.rating_band}"] += 1

        cell_summary[sname] = dict(sorted(cell_counts.items()))

        inp_path = out / f"inputs_{sname}.jsonl"
        lbl_path = out / f"labels_{sname}.jsonl"
        inp_n, inp_sha = atomic_write_jsonl(inp_path, input_dicts)
        lbl_n, lbl_sha = atomic_write_jsonl(lbl_path, label_dicts)

        files_meta[f"inputs_{sname}"] = {
            "path": str(inp_path),
            "rows": inp_n,
            "sha256": inp_sha,
        }
        files_meta[f"labels_{sname}"] = {
            "path": str(lbl_path),
            "rows": lbl_n,
            "sha256": lbl_sha,
        }

    if source_entries is None:
        source_entries = [
            build_source_manifest_entry(
                archive_id=Path(p).name,
                url="local",
                month="unknown",
                local_path=p,
            )
            for p in pgn_paths
        ]

    manifest = {
        "schema_version": 1,
        "parser_version": __version__,
        "split_config": asdict(cfg),
        "source_archives": [asdict(e) for e in source_entries],
        "exclusions": dict(sorted(exclusions.items())),
        "split_game_counts": {k: len(v) for k, v in splits.items()},
        "split_decision_counts": split_decision_counts,
        "cell_summary": cell_summary,
        "files": files_meta,
    }
    atomic_write_text(out / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
