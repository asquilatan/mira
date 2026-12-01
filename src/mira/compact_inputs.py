"""Convert pre-move decision records to the compact model's NumPy inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import log1p
from typing import Any

import chess
import numpy as np
from numpy.typing import NDArray

from mira.replay import DecisionInput
from mira.schema import ALL_SPEEDS

SQUARE_COLUMNS = ("piece", "file", "rank", "previous_source", "previous_destination")
CONTEXT_COLUMNS = (
    "black_to_move",
    "white_kingside",
    "white_queenside",
    "black_kingside",
    "black_queenside",
    *(f"ep_{file}" for file in chess.FILE_NAMES),
    "ep_absent",
    *(f"speed_{speed}" for speed in ALL_SPEEDS),
    "mover_elo",
    "opponent_elo",
    "log_base_seconds",
    "log_increment_seconds",
    "log_mover_clock",
    "log_opponent_clock",
    "mover_clock_valid",
    "opponent_clock_valid",
)
ACTION_COLUMNS = ("source", "destination", "promotion")
PROMOTION_CHOICES = (None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)

_SQUARE_COORDINATES = np.array(
    [(chess.square_file(sq), chess.square_rank(sq)) for sq in chess.SQUARES],
    dtype=np.int64,
)


@dataclass(frozen=True)
class CompactInput:
    """Integer square/action categories and a float context before train-fit scaling.

    Squares follow a1 through h8. Piece IDs are 0 for empty, 1–6 for White
    and 7–12 for Black, in python-chess piece order. Action row i encodes
    legal_uci[i] with its promotion indexed by PROMOTION_CHOICES.
    """

    squares: NDArray[np.int64]
    context: NDArray[np.float32]
    actions: NDArray[np.int64]
    legal_uci: tuple[str, ...]


def _is_terminal(board: chess.Board, prefix: tuple[str, ...]) -> bool:
    if board.is_game_over():
        return True
    # Four repetitions of a position take at least 16 reversible plies. FEN
    # holds the halfmove clock but omits the history needed to detect them.
    if min(board.halfmove_clock, len(prefix)) < 16:
        return False
    replayed = chess.Board()
    for uci in prefix:
        replayed.push_uci(uci)
    return replayed.is_fivefold_repetition()


def encode_compact_input(record: DecisionInput | Mapping[str, Any]) -> CompactInput:
    """Encode a replay or manifest input with one row for each supplied legal UCI."""
    row = vars(record) if isinstance(record, DecisionInput) else record
    board = chess.Board(row["fen"])
    prefix = tuple(row["prefix_uci"])

    squares = np.zeros((64, len(SQUARE_COLUMNS)), dtype=np.int64)
    squares[:, 1:3] = _SQUARE_COORDINATES
    for square, piece in board.piece_map().items():
        squares[square, 0] = piece.piece_type + (0 if piece.color else 6)
    if prefix:
        previous = chess.Move.from_uci(prefix[-1])
        squares[previous.from_square, 3] = 1
        squares[previous.to_square, 4] = 1

    ep_file = chess.square_file(board.ep_square) if board.ep_square is not None else 8
    mover_clock = row["mover_last_clk"]
    opponent_clock = row["opp_last_clk"]
    context = np.array(
        (
            board.turn == chess.BLACK,
            board.has_kingside_castling_rights(chess.WHITE),
            board.has_queenside_castling_rights(chess.WHITE),
            board.has_kingside_castling_rights(chess.BLACK),
            board.has_queenside_castling_rights(chess.BLACK),
            *(i == ep_file for i in range(9)),
            *(speed == row["speed"] for speed in ALL_SPEEDS),
            row["mover_elo"],
            row["opponent_elo"],
            log1p(row["base_seconds"]),
            log1p(row["increment_seconds"]),
            log1p(mover_clock) if mover_clock is not None else 0.0,
            log1p(opponent_clock) if opponent_clock is not None else 0.0,
            mover_clock is not None,
            opponent_clock is not None,
        ),
        dtype=np.float32,
    )

    legal_uci = () if _is_terminal(board, prefix) else tuple(row["legal_uci"])
    actions = np.empty((len(legal_uci), len(ACTION_COLUMNS)), dtype=np.int64)
    for index, uci in enumerate(legal_uci):
        move = chess.Move.from_uci(uci)
        actions[index] = (move.from_square, move.to_square, PROMOTION_CHOICES.index(move.promotion))
    return CompactInput(squares, context, actions, legal_uci)
