"""Dataset inventory across compressed Lichess PGN archives (TASK-102, TASK-103)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import heapq
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Optional

import chess
import psutil

from mira.pgn_stream import (
    compute_record_fingerprint,
    iter_raw_pgn_games,
    open_pgn_stream,
    screen_headers,
)
from mira.replay import extract_game_decisions, replay_pgn_game
from mira.schema import (
    ALL_BAND_NAMES,
    PRIMARY_BAND_NAMES,
    SECONDARY_BAND_NAMES,
    TARGET_SPEEDS,
    TITLED_CODES,
    ExclusionReason,
    classify_rating_band,
)


@dataclass
class CellInventory:
    month: str
    speed: str
    rating_band: str
    tier: str
    observed_min_elo: Optional[int] = None
    observed_max_elo: Optional[int] = None
    header_games: int = 0
    replay_verified_games: int = 0
    total_plies: int = 0
    forced_plies: int = 0
    decisions: int = 0
    unique_movers: int = 0
    top5_mover_share: float = 0.0
    max_mover_share: float = 0.0
    titled_movers: int = 0
    titled_decisions: int = 0
    decisions_missing_post_clk: int = 0
    decisions_with_prior_clk: int = 0
    decisions_with_usable_duration: int = 0
    complete_clock_games: int = 0
    is_sample_estimate: bool = False
    coverage_screen_ok: bool = False  # >= 500 games and >= 50 movers (TASK-004)


@dataclass
class InventoryTelemetry:
    input_bytes: int
    decompressed_bytes: int
    retained_bytes: int
    peak_disk_bytes: int
    peak_ram_bytes: int
    elapsed_cpu_seconds: float
    elapsed_wall_seconds: float
    parser_backend: str


@dataclass
class InventoryReport:
    source_path: str
    source_sha256: Optional[str]
    total_records_read: int
    header_eligible_games: int
    replay_verified_games: int
    replay_mode: str
    exclusions: dict[str, int]
    cells: list[CellInventory]
    telemetry: InventoryTelemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "total_records_read": self.total_records_read,
            "header_eligible_games": self.header_eligible_games,
            "replay_verified_games": self.replay_verified_games,
            "replay_mode": self.replay_mode,
            "exclusions": self.exclusions,
            "cells": [asdict(c) for c in self.cells],
            "telemetry": asdict(self.telemetry),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InventoryReport":
        return cls(
            source_path=data["source_path"],
            source_sha256=data.get("source_sha256"),
            total_records_read=data["total_records_read"],
            header_eligible_games=data["header_eligible_games"],
            replay_verified_games=data["replay_verified_games"],
            replay_mode=data["replay_mode"],
            exclusions=dict(data["exclusions"]),
            cells=[CellInventory(**c) for c in data["cells"]],
            telemetry=InventoryTelemetry(**data["telemetry"]),
        )


class _CellAccumulator:
    def __init__(self, month: str, speed: str, band: str) -> None:
        self.month = month
        self.speed = speed
        self.band = band
        if band in PRIMARY_BAND_NAMES:
            self.tier = "primary"
        elif band in SECONDARY_BAND_NAMES:
            self.tier = "secondary"
        else:
            self.tier = "overflow"
        self.min_elo: Optional[int] = None
        self.max_elo: Optional[int] = None
        self.header_games = 0
        self.replay_verified_games = 0
        self.total_plies = 0
        self.forced_plies = 0
        self.decisions = 0
        self.mover_decision_counts: Counter[str] = Counter()
        self.titled_movers: set[str] = set()
        self.titled_decisions = 0
        self.decisions_missing_post_clk = 0
        self.decisions_with_prior_clk = 0
        self.decisions_with_usable_duration = 0
        self.complete_clock_games = 0

    def observe_elo(self, elo: int) -> None:
        if self.min_elo is None or elo < self.min_elo:
            self.min_elo = elo
        if self.max_elo is None or elo > self.max_elo:
            self.max_elo = elo

    def finalize(self) -> CellInventory:
        n_dec = self.decisions
        top5 = 0
        top1 = 0
        if n_dec > 0 and self.mover_decision_counts:
            largest = heapq.nlargest(5, self.mover_decision_counts.values())
            top5 = sum(largest)
            top1 = largest[0]
        return CellInventory(
            month=self.month,
            speed=self.speed,
            rating_band=self.band,
            tier=self.tier,
            observed_min_elo=self.min_elo,
            observed_max_elo=self.max_elo,
            header_games=self.header_games,
            replay_verified_games=self.replay_verified_games,
            total_plies=self.total_plies,
            forced_plies=self.forced_plies,
            decisions=n_dec,
            unique_movers=len(self.mover_decision_counts),
            top5_mover_share=(top5 / n_dec) if n_dec > 0 else 0.0,
            max_mover_share=(top1 / n_dec) if n_dec > 0 else 0.0,
            titled_movers=len(self.titled_movers),
            titled_decisions=self.titled_decisions,
            decisions_missing_post_clk=self.decisions_missing_post_clk,
            decisions_with_prior_clk=self.decisions_with_prior_clk,
            decisions_with_usable_duration=self.decisions_with_usable_duration,
            complete_clock_games=self.complete_clock_games,
            is_sample_estimate=False,
            coverage_screen_ok=(
                self.replay_verified_games >= 500 and len(self.mover_decision_counts) >= 50
            ),
        )


def run_inventory_python(
    pgn_path: Path | str,
    source_sha256: Optional[str] = None,
    default_month: str = "unknown",
    include_forced: bool = False,
) -> InventoryReport:
    """Run full sequential PGN inventory (header screening + full chess replay)."""
    path = Path(pgn_path)
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    input_bytes = path.stat().st_size

    exclusions: Counter[str] = Counter()
    seen_game_ids: set[str] = set()
    seen_fingerprints: set[str] = set()
    cells: dict[tuple[str, str, str], _CellAccumulator] = {}

    total_records = 0
    header_eligible = 0
    replay_verified = 0
    decompressed_bytes = 0

    def _get_cell(month: str, speed: str, band: str) -> _CellAccumulator:
        key = (month, speed, band)
        acc = cells.get(key)
        if acc is None:
            acc = _CellAccumulator(month, speed, band)
            cells[key] = acc
        return acc

    with open_pgn_stream(path) as stream:
        for headers, movetext in iter_raw_pgn_games(stream):
            total_records += 1
            decompressed_bytes += len(movetext.encode("utf-8", errors="ignore")) + sum(
                len(k) + len(v) + 6 for k, v in headers.items()
            )
            hc = screen_headers(headers)
            if not hc.eligible:
                assert hc.exclusion_reason is not None
                exclusions[hc.exclusion_reason.value] += 1
                continue

            assert hc.game_id is not None
            assert hc.white_elo is not None and hc.black_elo is not None

            if hc.game_id in seen_game_ids:
                exclusions[ExclusionReason.DUPLICATE_GAME_ID.value] += 1
                continue

            month = hc.utc_date[:7].replace(".", "-") if len(hc.utc_date) >= 7 else default_month
            header_eligible += 1

            w_band = classify_rating_band(hc.white_elo)
            b_band = classify_rating_band(hc.black_elo)
            _get_cell(month, hc.speed, w_band).header_games += 1
            if b_band != w_band:
                _get_cell(month, hc.speed, b_band).header_games += 1

            replayed = replay_pgn_game(headers, movetext, hc)
            if replayed is None:
                exclusions[ExclusionReason.MALFORMED_OR_ILLEGAL_MOVETEXT.value] += 1
                continue

            fp = compute_record_fingerprint(headers, [m.san for m in replayed.moves])
            if fp in seen_fingerprints:
                exclusions[ExclusionReason.DUPLICATE_RECORD.value] += 1
                continue

            seen_game_ids.add(hc.game_id)
            seen_fingerprints.add(fp)
            replay_verified += 1

            w_acc = _get_cell(month, hc.speed, w_band)
            b_acc = _get_cell(month, hc.speed, b_band)
            w_acc.replay_verified_games += 1
            w_acc.observe_elo(hc.white_elo)
            if replayed.has_complete_game_clocks:
                w_acc.complete_clock_games += 1
            if b_band != w_band:
                b_acc.replay_verified_games += 1
                if replayed.has_complete_game_clocks:
                    b_acc.complete_clock_games += 1
            b_acc.observe_elo(hc.black_elo)

            # Extract decisions to count exact legal-move >= 2 eligibility & forced moves
            inputs, labels = extract_game_decisions(replayed, split="inventory", include_forced=True)
            for inp, lbl in zip(inputs, labels):
                acc = _get_cell(month, hc.speed, inp.rating_band)
                acc.total_plies += 1
                if inp.num_legal_moves < 2:
                    acc.forced_plies += 1
                    if not include_forced:
                        continue
                acc.decisions += 1
                acc.mover_decision_counts[lbl.mover] += 1

                title = hc.white_title if inp.side_to_move == "w" else hc.black_title
                if title.upper() in TITLED_CODES:
                    acc.titled_movers.add(lbl.mover)
                    acc.titled_decisions += 1

                if lbl.post_clk is None:
                    acc.decisions_missing_post_clk += 1
                if inp.ply >= 2 and inp.mover_last_clk is not None:
                    acc.decisions_with_prior_clk += 1
                if lbl.duration_status == "ok":
                    acc.decisions_with_usable_duration += 1

    # Order cells consistently by month, speed, rating band
    speed_order = {s: idx for idx, s in enumerate(TARGET_SPEEDS)}
    band_order = {b: idx for idx, b in enumerate(ALL_BAND_NAMES)}
    sorted_cells = [
        acc.finalize()
        for (_, _, _), acc in sorted(
            cells.items(),
            key=lambda kv: (kv[0][0], speed_order.get(kv[0][1], 99), band_order.get(kv[0][2], 99)),
        )
    ]

    wall_elapsed = time.perf_counter() - wall_start
    cpu_elapsed = time.process_time() - cpu_start
    proc = psutil.Process(os.getpid())
    mem_info = proc.memory_info()
    peak_ram = getattr(mem_info, "peak_wset", mem_info.rss)

    telemetry = InventoryTelemetry(
        input_bytes=input_bytes,
        decompressed_bytes=decompressed_bytes,
        retained_bytes=0,
        peak_disk_bytes=input_bytes,
        peak_ram_bytes=peak_ram,
        elapsed_cpu_seconds=round(cpu_elapsed, 4),
        elapsed_wall_seconds=round(wall_elapsed, 4),
        parser_backend="python-chess",
    )

    return InventoryReport(
        source_path=str(path),
        source_sha256=source_sha256,
        total_records_read=total_records,
        header_eligible_games=header_eligible,
        replay_verified_games=replay_verified,
        replay_mode="full",
        exclusions=dict(sorted(exclusions.items())),
        cells=sorted_cells,
        telemetry=telemetry,
    )


def render_inventory_markdown(report: InventoryReport) -> str:
    """Render TASK-103 / TASK-001 Markdown inventory report."""
    lines: list[str] = []
    lines.append("# MIRA Data Inventory Report")
    lines.append("")
    lines.append(f"- **Source**: `{report.source_path}`")
    lines.append(f"- **SHA-256**: `{report.source_sha256 or 'unverified'}`")
    lines.append(f"- **Parser backend**: `{report.telemetry.parser_backend}` (`replay_mode={report.replay_mode}`)")
    lines.append(f"- **Total PGN records read**: {report.total_records_read:,}")
    lines.append(f"- **Header-eligible games**: {report.header_eligible_games:,}")
    lines.append(f"- **Replay-verified unique games**: {report.replay_verified_games:,}")
    lines.append("")
    lines.append("## Processing Telemetry")
    lines.append("")
    t = report.telemetry
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Input bytes (compressed) | {t.input_bytes:,} |")
    lines.append(f"| Decompressed PGN bytes | {t.decompressed_bytes:,} |")
    lines.append(f"| Retained shard bytes | {t.retained_bytes:,} |")
    lines.append(f"| Peak disk bytes | {t.peak_disk_bytes:,} |")
    lines.append(f"| Peak RAM bytes | {t.peak_ram_bytes:,} |")
    lines.append(f"| Elapsed CPU seconds | {t.elapsed_cpu_seconds:.2f} |")
    lines.append(f"| Elapsed wall seconds | {t.elapsed_wall_seconds:.2f} |")
    lines.append("")

    lines.append("## Coverage by Month, Speed, and Mover Rating Band")
    lines.append("")
    lines.append(
        "> Each game counts once per represented mover band. Clock coverage uses replayed decisions "
        "as its denominator. The coverage screen applies the proposed thresholds of `>= 500` replay games "
        "and `>= 50` distinct movers (`TASK-004`)."
    )
    lines.append("")
    lines.append(
        "| Month | Speed | Band | Tier | Obs Elo | Header Games | Replay Games | Decisions | Forced | "
        "Unique Movers | Top-5 Share | Titled Movers | Missing Post-Clk | Prior-Clk % | "
        "Usable Durations | Usable Dur % | Complete-Clk Games | Screen |"
    )
    lines.append(
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )
    for c in report.cells:
        elo_range = (
            f"{c.observed_min_elo}–{c.observed_max_elo}"
            if c.observed_min_elo is not None and c.observed_max_elo is not None
            else "—"
        )
        prior_pct = (100.0 * c.decisions_with_prior_clk / c.decisions) if c.decisions else 0.0
        dur_pct = (100.0 * c.decisions_with_usable_duration / c.decisions) if c.decisions else 0.0
        top5_pct = 100.0 * c.top5_mover_share
        screen = "OK" if c.coverage_screen_ok else "SPARSE"
        lines.append(
            f"| {c.month} | {c.speed} | {c.rating_band} | {c.tier} | {elo_range} | "
            f"{c.header_games:,} | {c.replay_verified_games:,} | {c.decisions:,} | {c.forced_plies:,} | "
            f"{c.unique_movers:,} | {top5_pct:.1f}% | {c.titled_movers:,} | "
            f"{c.decisions_missing_post_clk:,} | {prior_pct:.1f}% | "
            f"{c.decisions_with_usable_duration:,} | {dur_pct:.1f}% | {c.complete_clock_games:,} | {screen} |"
        )
    lines.append("")

    lines.append("## Exclusion Breakdown")
    lines.append("")
    if report.exclusions:
        lines.append("| Exclusion Reason | Count |")
        lines.append("|---|---:|")
        for reason, cnt in sorted(report.exclusions.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{reason}` | {cnt:,} |")
    else:
        lines.append("No excluded records.")
    lines.append("")
    return "\n".join(lines)


def save_inventory_outputs(
    report: InventoryReport,
    json_path: Path | str,
    md_path: Path | str,
) -> None:
    """Write inventory JSON and Markdown report atomically."""
    jp = Path(json_path)
    mp = Path(md_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    tmp_j = jp.with_suffix(jp.suffix + ".tmp")
    tmp_j.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp_j, jp)

    tmp_m = mp.with_suffix(mp.suffix + ".tmp")
    tmp_m.write_text(render_inventory_markdown(report), encoding="utf-8")
    os.replace(tmp_m, mp)


def find_rust_binary() -> Optional[Path]:
    """Locate compiled mira_fast release binary if available."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "rust" / "mira_fast" / "target" / "release" / "mira_fast.exe",
        repo_root / "rust" / "mira_fast" / "target" / "release" / "mira_fast",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def run_inventory_rust(
    pgn_path: Path | str,
    source_sha256: Optional[str] = None,
    default_month: str = "unknown",
    include_forced: bool = False,
    binary_path: Optional[Path | str] = None,
) -> InventoryReport:
    """Run Rust-accelerated sequential PGN inventory (mira_fast) and parse into InventoryReport."""
    bin_path = Path(binary_path) if binary_path else find_rust_binary()
    if bin_path is None or not bin_path.exists():
        raise FileNotFoundError("Compiled mira_fast binary not found; build rust/mira_fast first")

    tmp_dir = Path(__file__).resolve().parents[2] / ".pytest_tmp"
    if not tmp_dir.exists():
        tmp_dir = Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(prefix="mira_inv_", dir=tmp_dir) as run_dir:
        tmp_json_path = Path(run_dir) / "report.json"
        log_path = Path(run_dir) / "mira_fast.log"
        cmd = [str(bin_path), "inventory", str(pgn_path), "--json-out", str(tmp_json_path), "--default-month", default_month]
        if source_sha256:
            cmd.extend(["--sha256", source_sha256])
        if include_forced:
            cmd.append("--include-forced")

        wall_start = time.perf_counter()
        peak_ram = 0
        cpu_elapsed = 0.0
        # A full archive can emit more progress output than an unread pipe can hold.
        with log_path.open("wb") as log, subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT
        ) as proc:
            try:
                ps_proc = psutil.Process(proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                ps_proc = None

            try:
                while proc.poll() is None:
                    if ps_proc is not None:
                        try:
                            mi = ps_proc.memory_info()
                            peak_ram = max(peak_ram, getattr(mi, "peak_wset", mi.rss))
                            cpu = ps_proc.cpu_times()
                            cpu_elapsed = cpu.user + cpu.system
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    time.sleep(0.05)
            finally:
                if proc.poll() is None:
                    proc.kill()

        wall_elapsed = time.perf_counter() - wall_start
        if proc.returncode != 0:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"mira_fast failed (rc={proc.returncode}): {log_text}")

        data = json.loads(tmp_json_path.read_text(encoding="utf-8"))
        rep = InventoryReport.from_dict(data)
        rep.telemetry.peak_ram_bytes = peak_ram
        rep.telemetry.elapsed_cpu_seconds = round(cpu_elapsed, 4)
        rep.telemetry.elapsed_wall_seconds = round(wall_elapsed, 4)
        return rep


def run_inventory(
    pgn_path: Path | str,
    source_sha256: Optional[str] = None,
    default_month: str = "unknown",
    include_forced: bool = False,
    backend: str = "auto",
) -> InventoryReport:
    """Dispatch inventory to Rust fast engine when available or Python reference engine."""
    if backend == "python":
        return run_inventory_python(
            pgn_path=pgn_path,
            source_sha256=source_sha256,
            default_month=default_month,
            include_forced=include_forced,
        )
    if backend == "rust":
        return run_inventory_rust(
            pgn_path=pgn_path,
            source_sha256=source_sha256,
            default_month=default_month,
            include_forced=include_forced,
        )
    if backend == "auto":
        if find_rust_binary() is not None:
            return run_inventory_rust(
                pgn_path=pgn_path,
                source_sha256=source_sha256,
                default_month=default_month,
                include_forced=include_forced,
            )
        return run_inventory_python(
            pgn_path=pgn_path,
            source_sha256=source_sha256,
            default_month=default_month,
            include_forced=include_forced,
        )
    raise ValueError(f"Unknown backend: {backend!r}")
