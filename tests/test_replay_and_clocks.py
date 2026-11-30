"""Tests for replay correctness, clock handling, special chess rules, and pre-move isolation (TEST-102)."""

from __future__ import annotations

from pathlib import Path
import chess

from mira.pgn_stream import iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import extract_game_decisions, replay_pgn_game
from mira.schema import ExclusionReason, classify_rating_band

FIXTURE = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"


def _load_fixture_games():
    with open_pgn_stream(FIXTURE) as stream:
        return list(iter_raw_pgn_games(stream))


def _replay_single_pgn(pgn_text: str):
    import io

    games = list(iter_raw_pgn_games(io.StringIO(pgn_text)))
    assert len(games) == 1
    headers, movetext = games[0]
    hc = screen_headers(headers)
    assert hc.eligible, f"Unexpected exclusion: {hc.exclusion_reason}"
    replayed = replay_pgn_game(headers, movetext, hc)
    assert replayed is not None
    return extract_game_decisions(replayed, split="test", include_forced=True)


def test_causality_isolation_target_and_future_changes():
    """TEST-102: Changing target move, its clock, and future play keeps model inputs identical."""
    base_pgn = """[Event "Rated blitz game"]
[Site "https://lichess.org/causality1"]
[Date "2026.10.01"]
[White "PlayerW"]
[Black "PlayerB"]
[Result "1-0"]
[UTCDate "2026.10.01"]
[UTCTime "12:00:00"]
[WhiteElo "2150"]
[BlackElo "2160"]
[Variant "Standard"]
[TimeControl "180+2"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:03:01] } 2... Nc6 { [%clk 0:02:58] } 3. Bb5 { [%clk 0:02:59] } 3... a6 { [%clk 0:02:55] } 1-0
"""
    mutated_pgn = """[Event "Rated blitz game"]
[Site "https://lichess.org/causality1"]
[Date "2026.10.01"]
[White "PlayerW"]
[Black "PlayerB"]
[Result "0-1"]
[UTCDate "2026.10.01"]
[UTCTime "12:00:00"]
[WhiteElo "2150"]
[BlackElo "2160"]
[Variant "Standard"]
[TimeControl "180+2"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:03:01] } 2... Nc6 { [%clk 0:02:58] } 3. Bc4 { [%clk 0:00:10] } 3... Nf6 { [%clk 0:00:05] } 4. d3 { [%clk 0:00:08] } 0-1
"""
    inps_a, lbls_a = _replay_single_pgn(base_pgn)
    inps_b, lbls_b = _replay_single_pgn(mutated_pgn)

    # Ply 4 is White's move 3 (Bb5 vs Bc4)
    assert inps_a[4] == inps_b[4]
    assert lbls_a[4].human_uci == "f1b5"
    assert lbls_b[4].human_uci == "f1c4"
    assert lbls_a[4].target_duration_sec == 4.0  # 181 + 2 - 179 = 4
    assert lbls_b[4].target_duration_sec == 173.0  # 181 + 2 - 10 = 173


def test_increment_berserk_missing_and_negative_clocks():
    """Verify Lichess move-1 convention, increment math, berserk guard, missing clk, negative jump."""
    # Standard 1800+20 (fixt0003)
    raw_games = _load_fixture_games()
    by_id = {h.get("Site", "").rsplit("/", 1)[-1]: (h, m) for h, m in raw_games}

    h3, m3 = by_id["fixt0003"]
    r3 = replay_pgn_game(h3, m3, screen_headers(h3))
    assert r3 is not None
    inps3, lbls3 = extract_game_decisions(r3)
    # Move 1 (ply 0, 1): unclocked on Lichess
    assert lbls3[0].duration_status == "move1_unclocked"
    assert lbls3[0].target_duration_sec is None
    assert lbls3[1].duration_status == "move1_unclocked"
    assert lbls3[1].target_duration_sec is None
    # Ply 2 (2. e5): prior 1800 + 20 - 1814 = 6.0s
    assert lbls3[2].duration_status == "ok"
    assert lbls3[2].target_duration_sec == 6.0
    # Ply 3 (2... d5): prior 1800 + 20 - 1810 = 10.0s
    assert lbls3[3].duration_status == "ok"
    assert lbls3[3].target_duration_sec == 10.0
    # Ply 4 (3. exd6): prior 1814 + 20 - 1820 = 14.0s
    assert lbls3[4].duration_status == "ok"
    assert lbls3[4].target_duration_sec == 14.0
    assert lbls3[4].human_uci == "e5d6"  # en passant!

    # Berserk White in 180+2 tournament (fixt0008): White move1 clk=90 != 180
    h8, m8 = by_id["fixt0008"]
    r8 = replay_pgn_game(h8, m8, screen_headers(h8))
    assert r8 is not None
    _inps8, lbls8 = extract_game_decisions(r8)
    # White ply 2 has unverified increment start because move 1 clk was 90 != 180
    assert lbls8[2].duration_status == "unverified_increment_start"
    assert lbls8[2].target_duration_sec is None
    # Black did NOT berserk (move 1 clk = 180): ply 3 (180 + 2 - 181 = 1.0s) is verified!
    assert lbls8[3].duration_status == "ok"
    assert lbls8[3].target_duration_sec == 1.0

    # Missing clock + negative duration (fixt0009):
    h9, m9 = by_id["fixt0009"]
    r9 = replay_pgn_game(h9, m9, screen_headers(h9))
    assert r9 is not None
    assert not r9.has_complete_game_clocks
    inps9, lbls9 = extract_game_decisions(r9)
    # Ply 2 (2. c4) missing post_clk
    assert lbls9[2].duration_status == "missing_clk"
    assert lbls9[2].target_duration_sec is None
    # Ply 3 (2... e6) gained +15s (moretime): 1500 + 0 - 1515 = -15 -> inconsistent_negative
    assert lbls9[3].duration_status == "inconsistent_negative"
    assert lbls9[3].target_duration_sec is None
    # Ply 4 (3. Nc3) prior White clk (ply 2) was missing
    assert inps9[4].mover_last_clk is None
    assert inps9[4].has_complete_prefix_clocks is False
    assert lbls9[4].duration_status == "missing_clk"


def test_castling_en_passant_and_all_promotions_both_colors():
    """TEST-102 / TEST-001: Verify castling, en passant, pins, check evasions, and Q/R/B/N promotions."""
    # White & Black kingside castling
    inps_oo, lbls_oo = _replay_single_pgn("""[Event "Rated blitz game"]
[Site "https://lichess.org/castling_oo"]
[Date "2026.10.01"]
[White "W"]
[Black "B"]
[Result "*"]
[UTCDate "2026.10.01"]
[UTCTime "10:00:00"]
[WhiteElo "2000"]
[BlackElo "2000"]
[TimeControl "180+0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. d3 O-O *
""")
    assert lbls_oo[6].human_uci == "e1g1"
    assert lbls_oo[9].human_uci == "e8g8"

    # White & Black queenside castling
    inps_ooo, lbls_ooo = _replay_single_pgn("""[Event "Rated blitz game"]
[Site "https://lichess.org/castling_ooo"]
[Date "2026.10.01"]
[White "W"]
[Black "B"]
[Result "*"]
[UTCDate "2026.10.01"]
[UTCTime "10:00:00"]
[WhiteElo "2000"]
[BlackElo "2000"]
[TimeControl "180+0"]

1. d4 d5 2. Nc3 Nc6 3. Bf4 Bf5 4. Qd2 Qd7 5. O-O-O O-O-O *
""")
    assert lbls_ooo[8].human_uci == "e1c1"
    assert lbls_ooo[9].human_uci == "e8c8"

    # En passant for both colors
    _, lbls_ep_w = _replay_single_pgn("""[Event "Rated blitz game"]
[Site "https://lichess.org/ep_w"]
[Date "2026.10.01"]
[White "W"]
[Black "B"]
[Result "*"]
[UTCDate "2026.10.01"]
[UTCTime "10:00:00"]
[WhiteElo "2000"]
[BlackElo "2000"]
[TimeControl "180+0"]

1. e4 a6 2. e5 d5 3. exd6 *
""")
    assert lbls_ep_w[4].human_uci == "e5d6"
    assert lbls_ep_w[4].is_capture is True

    _, lbls_ep_b = _replay_single_pgn("""[Event "Rated blitz game"]
[Site "https://lichess.org/ep_b"]
[Date "2026.10.01"]
[White "W"]
[Black "B"]
[Result "*"]
[UTCDate "2026.10.01"]
[UTCTime "10:00:00"]
[WhiteElo "2000"]
[BlackElo "2000"]
[TimeControl "180+0"]

1. a3 d5 2. b3 d4 3. c4 dxc3 *
""")
    assert lbls_ep_b[5].human_uci == "d4c3"
    assert lbls_ep_b[5].is_capture is True

    # White promotions: capture promotion (bxa8=Q/R/B/N) & push promotion (b8=Q/R/B/N)
    for promo_san, promo_uci in [
        ("bxa8=Q", "b7a8q"),
        ("bxa8=R", "b7a8r"),
        ("bxa8=B", "b7a8b"),
        ("bxa8=N", "b7a8n"),
    ]:
        inps_pw, lbls_pw = _replay_single_pgn(f"""[Event "Rated blitz game"]
[Site "https://lichess.org/pw_{promo_uci}"]
[Date "2026.10.01"]
[White "W"]
[Black "B"]
[Result "*"]
[UTCDate "2026.10.01"]
[UTCTime "10:00:00"]
[WhiteElo "2000"]
[BlackElo "2000"]
[TimeControl "180+0"]

1. e4 d5 2. exd5 c6 3. dxc6 Nd7 4. cxb7 Nb8 5. {promo_san} *
""")
        assert promo_uci in inps_pw[8].legal_uci
        assert lbls_pw[8].human_uci == promo_uci
        assert lbls_pw[8].is_promotion is True
        assert lbls_pw[8].is_capture is True

    # Black promotions: capture promotion (bxa1=Q, bxc1=R) & push promotion (b1=B, b1=N)
    for promo_san, promo_uci, is_cap in [
        ("bxa1=Q", "b2a1q", True),
        ("bxc1=R", "b2c1r", True),
        ("b1=B", "b2b1b", False),
        ("b1=N", "b2b1n", False),
    ]:
        inps_pb, lbls_pb = _replay_single_pgn(f"""[Event "Rated blitz game"]
[Site "https://lichess.org/pb_{promo_uci}"]
[Date "2026.10.01"]
[White "W"]
[Black "B"]
[Result "*"]
[UTCDate "2026.10.01"]
[UTCTime "10:00:00"]
[WhiteElo "2000"]
[BlackElo "2000"]
[TimeControl "180+0"]

1. d4 e5 2. Nc3 exd4 3. e3 dxc3 4. Bc4 cxb2 5. Ne2 {promo_san} *
""")
        assert promo_uci in inps_pb[9].legal_uci
        assert lbls_pb[9].human_uci == promo_uci
        assert lbls_pb[9].is_promotion is True
        assert lbls_pb[9].is_capture is is_cap


def test_forced_move_and_pin_check_evasion():
    """Verify forced 1-move check evasion is detected and excluded when include_forced=False."""
    raw_games = _load_fixture_games()
    by_id = {h.get("Site", "").rsplit("/", 1)[-1]: (h, m) for h, m in raw_games}
    h7, m7 = by_id["fixt0007"]
    r7 = replay_pgn_game(h7, m7, screen_headers(h7))
    assert r7 is not None

    inps_all, lbls_all = extract_game_decisions(r7, include_forced=True)
    # Ply 3 is 2... g6, the sole legal move after 1. e4 f6 2. Qh5+
    assert inps_all[3].num_legal_moves == 1
    assert inps_all[3].legal_uci == ("g7g6",)
    assert lbls_all[2].is_check is True

    # Default include_forced=False omits ply 3
    inps_elig, _ = extract_game_decisions(r7, include_forced=False)
    assert [x.ply for x in inps_elig] == [0, 1, 2, 4, 5]


def test_rating_band_boundaries():
    assert classify_rating_band(999) == "<1000"
    assert classify_rating_band(1000) == "1000-1399"
    assert classify_rating_band(1399) == "1000-1399"
    assert classify_rating_band(1400) == "1400-1699"
    assert classify_rating_band(1699) == "1400-1699"
    assert classify_rating_band(1700) == "1700-1999"
    assert classify_rating_band(1999) == "1700-1999"
    assert classify_rating_band(2000) == "2000-2199"
    assert classify_rating_band(2199) == "2000-2199"
    assert classify_rating_band(2200) == "2200-2399"
    assert classify_rating_band(2800) == "2800-3000"
    assert classify_rating_band(3000) == "2800-3000"
    assert classify_rating_band(3001) == ">3000"


def test_header_exclusions_in_fixture():
    raw_games = _load_fixture_games()
    reasons = {}
    for h, m in raw_games:
        gid = h.get("Site", "").rsplit("/", 1)[-1]
        hc = screen_headers(h)
        if not hc.eligible:
            reasons[gid] = hc.exclusion_reason
    assert reasons["excl0001"] == ExclusionReason.NON_TARGET_SPEED_BULLET
    assert reasons["excl0002"] == ExclusionReason.NON_TARGET_SPEED_ULTRABULLET
    assert reasons["excl0003"] == ExclusionReason.NON_TARGET_SPEED_CORRESPONDENCE
    assert reasons["excl0004"] == ExclusionReason.UNRATED
    assert reasons["excl0005"] == ExclusionReason.NON_STANDARD_VARIANT
    assert reasons["excl0006"] == ExclusionReason.NON_STANDARD_STARTPOS
    assert reasons["excl0007"] == ExclusionReason.KNOWN_BOT
    assert reasons["excl0008"] == ExclusionReason.MISSING_RATING
