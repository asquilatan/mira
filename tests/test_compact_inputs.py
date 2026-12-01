import json
from pathlib import Path

import chess
import numpy as np
import pytest

from mira.compact_inputs import CONTEXT_COLUMNS, PROMOTION_CHOICES, encode_compact_input
from mira.manifest import _input_to_dict
from mira.pgn_stream import iter_raw_pgn_games, open_pgn_stream, screen_headers
from mira.replay import extract_game_decisions, replay_pgn_game


@pytest.fixture(scope="module")
def games():
    path = Path(__file__).parent / "fixtures" / "sample_lichess.pgn"
    with open_pgn_stream(path) as stream:
        by_id = {}
        for headers, movetext in iter_raw_pgn_games(stream):
            checked = screen_headers(headers)
            if checked.eligible:
                by_id.setdefault(checked.game_id, (headers, movetext, checked))
    return by_id


def _decisions(game):
    replayed = replay_pgn_game(*game)
    assert replayed is not None
    return extract_game_decisions(replayed, include_forced=True)


def _context(encoded):
    return dict(zip(CONTEXT_COLUMNS, encoded.context, strict=True))


def _action(encoded, uci):
    return tuple(encoded.actions[encoded.legal_uci.index(uci)])


def _assert_same_encoding(left, right):
    assert left.legal_uci == right.legal_uci
    np.testing.assert_array_equal(left.squares, right.squares)
    np.testing.assert_array_equal(left.context, right.context)
    np.testing.assert_array_equal(left.actions, right.actions)


def test_replay_and_manifest_encode_same_absolute_board(games):
    records, _ = _decisions(games["fixt0001"])
    start = encode_compact_input(records[0])
    assert start.squares.shape == (64, 5)
    assert start.squares[chess.A1].tolist() == [chess.ROOK, 0, 0, 0, 0]
    assert start.squares[chess.H8].tolist() == [6 + chess.ROOK, 7, 7, 0, 0]
    assert not start.squares[:, 3:].any()
    assert start.legal_uci == records[0].legal_uci

    record = records[1]
    black = encode_compact_input(record)
    row = json.loads(json.dumps(_input_to_dict(record, 0, False)))
    _assert_same_encoding(black, encode_compact_input(row))
    assert black.squares[chess.E2].tolist() == [0, 4, 1, 1, 0]
    assert black.squares[chess.E4].tolist() == [chess.PAWN, 4, 3, 0, 1]
    assert _action(black, "e7e5") == (chess.E7, chess.E5, 0)
    context = _context(black)
    assert context["black_to_move"] == 1
    assert context["mover_elo"] == 2240
    assert context["opponent_elo"] == 2120
    assert context["speed_blitz"] == 1
    assert context["log_base_seconds"] == pytest.approx(np.log1p(180))
    assert context["log_increment_seconds"] == pytest.approx(np.log1p(2))
    assert context["log_mover_clock"] == context["mover_clock_valid"] == 0
    assert context["opponent_clock_valid"] == 1
    assert context["log_opponent_clock"] == pytest.approx(np.log1p(180))
    row["mover_last_clk"] = 0.0
    assert _context(encode_compact_input(row))["mover_clock_valid"] == 1
    assert _context(encode_compact_input(row))["log_mover_clock"] == 0


def test_castling_en_passant_and_all_promotions(games):
    records, _ = _decisions(games["fixt0001"])
    castle = encode_compact_input(records[9])
    assert _action(castle, "e8g8") == (chess.E8, chess.G8, 0)
    assert _context(castle)["white_kingside"] == 0
    assert _context(castle)["white_queenside"] == 0
    assert _context(castle)["black_kingside"] == 1
    assert _context(castle)["black_queenside"] == 1

    records, _ = _decisions(games["fixt0003"])
    en_passant = encode_compact_input(records[4])
    assert _action(en_passant, "e5d6") == (chess.E5, chess.D6, 0)
    assert _context(en_passant)["ep_d"] == 1
    assert _context(en_passant)["ep_absent"] == 0

    records, _ = _decisions(games["fixt0005"])
    promotion = encode_compact_input(records[-1])
    assert promotion.legal_uci == records[-1].legal_uci
    for suffix, piece in zip("qrbn", PROMOTION_CHOICES[1:], strict=True):
        assert chess.PIECE_SYMBOLS[piece] == suffix
        assert _action(promotion, f"b7a8{suffix}") == (
            chess.B7, chess.A8, PROMOTION_CHOICES.index(piece)
        )


def test_terminal_positions_emit_empty_actions(games):
    records, _ = _decisions(games["fixt0001"])
    row = _input_to_dict(records[0], 0, False)
    for cycle in (
        ["f2f3", "e7e5", "g2g4", "d8h4"],
        ["g1f3", "g8f6", "f3g1", "f6g8"] * 4,
    ):
        board = chess.Board()
        for uci in cycle:
            board.push_uci(uci)
        assert board.is_game_over()
        row.update(fen=board.fen(), prefix_uci=cycle, legal_uci=[m.uci() for m in board.legal_moves])
        encoded = encode_compact_input(row)
        assert encoded.legal_uci == ()
        assert encoded.actions.shape == (0, 3)


def test_target_clock_and_later_moves_do_not_affect_encoding(games):
    headers, movetext, checked = games["fixt0001"]
    alternate = movetext.partition("3. Bc4")[0] + "3. Bb5 { [%clk 0:01:00] } Nf6 0-1"
    original, original_labels = _decisions((headers, movetext, checked))
    changed, changed_labels = _decisions((headers, alternate, checked))
    assert original_labels[4].human_uci != changed_labels[4].human_uci
    assert original_labels[4].target_duration_sec != changed_labels[4].target_duration_sec
    _assert_same_encoding(encode_compact_input(original[4]), encode_compact_input(changed[4]))
