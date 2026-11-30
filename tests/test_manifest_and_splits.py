"""Tests for inventory repeatability, zstd streaming, deduplication, and disjoint splits (TEST-101)."""

from __future__ import annotations

from pathlib import Path
import zstandard as zstd

from mira.inventory import render_inventory_markdown, run_inventory_python
from mira.manifest import SplitConfig, build_benchmark_manifest, build_source_manifest_entry, load_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"


def test_inventory_deterministic_and_zstd_equivalent(tmp_path: Path):
    """TEST-101: Second pass and .pgn.zst pass reproduce identical counts and exclusions."""
    rep1 = run_inventory_python(FIXTURE)
    rep2 = run_inventory_python(FIXTURE)

    assert rep1.total_records_read == 23
    assert rep1.header_eligible_games == 14  # 12 unique + 1 dup record (dup_id_diff); dup game_id skipped early
    assert rep1.replay_verified_games == 12
    assert rep1.exclusions["duplicate_game_id"] == 1
    assert rep1.exclusions["duplicate_record"] == 1
    assert rep1.exclusions["malformed_or_illegal_movetext"] == 1

    assert rep1.cells == rep2.cells
    assert rep1.exclusions == rep2.exclusions

    # Compress fixture to .pgn.zst and verify exact streaming parity
    zst_path = tmp_path / "sample.pgn.zst"
    cctx = zstd.ZstdCompressor()
    with open(FIXTURE, "rb") as src, open(zst_path, "wb") as dst:
        dst.write(cctx.compress(src.read()))

    rep_zst = run_inventory_python(zst_path)
    assert rep_zst.total_records_read == rep1.total_records_read
    assert rep_zst.replay_verified_games == rep1.replay_verified_games
    assert rep_zst.exclusions == rep1.exclusions
    assert rep_zst.cells == rep1.cells

    md = render_inventory_markdown(rep_zst)
    assert "MIRA Data Inventory Report" in md
    assert "duplicate_record" in md
    assert "2026-10" in md


def test_manifest_repeatability_disjoint_splits_and_atomic_retry(tmp_path: Path):
    """TEST-101: Reproducible IDs/hashes, zero split overlap, clean atomic retry over stale .tmp."""
    cfg = SplitConfig(seed=17, train_frac=0.5, val_frac=0.25, test_frac=0.25)

    out1 = tmp_path / "manifest1"
    m1 = build_benchmark_manifest([FIXTURE], out1, cfg=cfg)

    # Simulate an interrupted write leaving stale .tmp files behind before retry
    out2 = tmp_path / "manifest2"
    out2.mkdir(parents=True, exist_ok=True)
    (out2 / "inputs_validation.jsonl.tmp").write_text("CORRUPT PARTIAL SHARD\n", encoding="utf-8")
    (out2 / "manifest.json.tmp").write_text("{corrupt", encoding="utf-8")

    m2 = build_benchmark_manifest([FIXTURE], out2, cfg=cfg)

    assert m1["split_game_counts"] == m2["split_game_counts"]
    assert m1["split_decision_counts"] == m2["split_decision_counts"]
    assert m1["cell_summary"] == m2["cell_summary"]
    for key in m1["files"]:
        assert m1["files"][key]["sha256"] == m2["files"][key]["sha256"]
        assert m1["files"][key]["rows"] == m2["files"][key]["rows"]

    # Zero game overlap across splits
    split_game_ids = {}
    for sp in ("train", "validation", "test"):
        inps = load_jsonl(out2 / f"inputs_{sp}.jsonl")
        lbls = load_jsonl(out2 / f"labels_{sp}.jsonl")
        assert [r["decision_id"] for r in inps] == [r["decision_id"] for r in lbls]
        # Verify strictly separated schema: human_uci & target_duration_sec NOT in inputs!
        for r in inps:
            assert "human_uci" not in r
            assert "target_duration_sec" not in r
            assert "post_clk" not in r
        split_game_ids[sp] = {r["game_id"] for r in inps}

    assert split_game_ids["train"].isdisjoint(split_game_ids["validation"])
    assert split_game_ids["train"].isdisjoint(split_game_ids["test"])
    assert split_game_ids["validation"].isdisjoint(split_game_ids["test"])
    assert sum(len(v) for v in split_game_ids.values()) == 12


def test_source_manifest_cutoff_check():
    e_unk = build_source_manifest_entry("id1", "local", "unknown", FIXTURE, compute_hash=False)
    e_aug = build_source_manifest_entry("id2", "url", "2026-08", FIXTURE, compute_hash=False)
    e_oct = build_source_manifest_entry("id3", "url", "2026-10", FIXTURE, compute_hash=False)
    assert e_unk.post_all_baseline_cutoffs is False
    assert e_aug.post_all_baseline_cutoffs is False
    assert e_oct.post_all_baseline_cutoffs is True
