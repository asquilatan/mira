"""PGN movetext parser, deterministic chess replay, and pre-move/label extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional

import chess

from mira.schema import (
    HeaderCheckResult,
    classify_rating_band,
    derive_move_duration,
    parse_clk_comment,
)

_RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
_MOVE_NUM_RE = re.compile(r"^\d+\.+$")


@dataclass(frozen=True)
class ParsedMove:
    san: str
    uci: str
    post_clk: Optional[float]


@dataclass(frozen=True)
class DecisionInput:
    """Strictly pre-decision features. Must never depend on target move or future play."""

    decision_id: str
    game_id: str
    split: str
    ply: int
    side_to_move: str
    speed: str
    time_control: str
    base_seconds: int
    increment_seconds: int
    white_elo: int
    black_elo: int
    mover_elo: int
    opponent_elo: int
    rating_band: str
    fen: str
    epd_key: str
    prefix_uci: tuple[str, ...]
    prefix_san: tuple[str, ...]
    prefix_post_clocks: tuple[Optional[float], ...]
    mover_last_clk: Optional[float]
    opp_last_clk: Optional[float]
    mover_pre_clk_est: Optional[float]
    has_complete_prefix_clocks: bool
    legal_uci: tuple[str, ...]
    num_legal_moves: int


@dataclass(frozen=True)
class DecisionLabel:
    """Held-out target labels kept separate from model-input records (REQ-102)."""

    decision_id: str
    game_id: str
    split: str
    ply: int
    speed: str
    rating_band: str
    mover: str
    mover_elo: int
    human_uci: str
    human_san: str
    post_clk: Optional[float]
    target_duration_sec: Optional[float]
    duration_status: str
    mover_pre_clk_est: Optional[float]
    has_complete_game_clocks: bool
    is_capture: bool
    is_check: bool
    is_promotion: bool
    num_legal_moves: int


@dataclass(frozen=True)
class ReplayedGame:
    header: HeaderCheckResult
    raw_headers: dict[str, str]
    result: str
    moves: tuple[ParsedMove, ...]
    has_complete_game_clocks: bool
    has_any_clock: bool


def _tokenize_mainline(movetext: str) -> Optional[tuple[list[tuple[str, Optional[float]]], str]]:
    """Extract mainline (san_token, post_move_clk) pairs and game result token.

    Returns None if the movetext is empty, unbalanced in comments/variations,
    or contains zero mainline moves.
    """
    n = len(movetext)
    i = 0
    raw_moves: list[tuple[str, Optional[float]]] = []
    result_token: Optional[str] = None

    while i < n:
        ch = movetext[i]
        if ch.isspace():
            i += 1
            continue

        # Comment { ... } attaches clock annotation to the most recent mainline move
        if ch == "{":
            end = movetext.find("}", i + 1)
            if end == -1:
                return None
            comment = movetext[i + 1 : end]
            clk = parse_clk_comment(comment)
            if clk is not None and raw_moves and raw_moves[-1][1] is None:
                prev_san, _ = raw_moves[-1]
                raw_moves[-1] = (prev_san, clk)
            i = end + 1
            continue

        # Variation ( ... ) - skip recursively, ignoring nested comments inside parens
        if ch == "(":
            depth = 1
            i += 1
            while i < n and depth > 0:
                c = movetext[i]
                if c == "{":
                    end = movetext.find("}", i + 1)
                    if end == -1:
                        return None
                    i = end + 1
                    continue
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                i += 1
            if depth != 0:
                return None
            continue

        if ch == ";":
            end = movetext.find("\n", i + 1)
            i = n if end == -1 else end + 1
            continue

        # Read contiguous non-whitespace token stopping before comment/variation delimiters
        start = i
        while i < n and not movetext[i].isspace() and movetext[i] not in "{}()":
            i += 1
        tok = movetext[start:i]

        if not tok:
            i += 1
            continue

        if tok in _RESULT_TOKENS:
            result_token = tok
            break

        # Skip NAGs ($1, $12) and move numbers ("1.", "12...")
        if tok.startswith("$"):
            continue
        if _MOVE_NUM_RE.match(tok):
            continue
        # Handle move numbers directly attached to SAN like "1.e4" or "1...e5"
        if "." in tok and tok[0].isdigit():
            dot_idx = tok.rfind(".")
            prefix = tok[: dot_idx + 1]
            if _MOVE_NUM_RE.match(prefix):
                tok = tok[dot_idx + 1 :]
                if not tok:
                    continue

        if tok in _RESULT_TOKENS:
            result_token = tok
            break

        # Strip annotation glyphs like !, ?, !?, !!
        cleaned = tok.replace("!", "").replace("?", "")
        if not cleaned:
            continue
        raw_moves.append((cleaned, None))

    if not raw_moves:
        return None
    return raw_moves, (result_token or "*")


def replay_pgn_game(
    headers: dict[str, str],
    movetext: str,
    header_check: HeaderCheckResult,
) -> Optional[ReplayedGame]:
    """Replay mainline moves from standard startpos, returning None on malformed/illegal play."""
    parsed = _tokenize_mainline(movetext)
    if parsed is None:
        return None
    raw_moves, result_tok = parsed

    board = chess.Board()
    verified_moves: list[ParsedMove] = []
    any_clk = False
    all_clk = True

    for san_tok, clk in raw_moves:
        try:
            move = board.parse_san(san_tok)
        except ValueError:
            return None
        canonical_san = board.san(move)
        board.push(move)
        if clk is not None:
            any_clk = True
        else:
            all_clk = False
        verified_moves.append(ParsedMove(san=canonical_san, uci=move.uci(), post_clk=clk))

    if not verified_moves:
        return None

    return ReplayedGame(
        header=header_check,
        raw_headers=headers,
        result=result_tok,
        moves=tuple(verified_moves),
        has_complete_game_clocks=all_clk,
        has_any_clock=any_clk,
    )


def extract_game_decisions(
    game: ReplayedGame,
    split: str = "unassigned",
    include_forced: bool = False,
) -> tuple[list[DecisionInput], list[DecisionLabel]]:
    """Extract strictly pre-move decision inputs and separate held-out labels for a game."""
    hdr = game.header
    assert hdr.game_id is not None
    assert hdr.white_elo is not None and hdr.black_elo is not None

    board = chess.Board()
    prefix_uci: list[str] = []
    prefix_san: list[str] = []
    prefix_clks: list[Optional[float]] = []

    inputs: list[DecisionInput] = []
    labels: list[DecisionLabel] = []
    tc_str = f"{hdr.base_seconds}+{hdr.increment_seconds}"

    white_move1_clk = game.moves[0].post_clk if len(game.moves) > 0 else None
    black_move1_clk = game.moves[1].post_clk if len(game.moves) > 1 else None

    for ply, pm in enumerate(game.moves):
        legal_uci = tuple(sorted(m.uci() for m in board.legal_moves))
        n_legal = len(legal_uci)
        is_white = board.turn == chess.WHITE
        mover = hdr.white if is_white else hdr.black
        mover_elo = hdr.white_elo if is_white else hdr.black_elo
        opp_elo = hdr.black_elo if is_white else hdr.white_elo
        band = classify_rating_band(mover_elo)

        mover_last_clk = prefix_clks[ply - 2] if ply >= 2 else None
        opp_last_clk = prefix_clks[ply - 1] if ply >= 1 else None
        mover_pre_est = mover_last_clk if ply >= 2 else float(hdr.base_seconds)
        has_complete_prefix = all(c is not None for c in prefix_clks)

        move = chess.Move.from_uci(pm.uci)
        is_capture = board.is_capture(move)
        is_promotion = move.promotion is not None

        if include_forced or n_legal >= 2:
            decision_id = f"{hdr.game_id}:{ply}"
            inputs.append(
                DecisionInput(
                    decision_id=decision_id,
                    game_id=hdr.game_id,
                    split=split,
                    ply=ply,
                    side_to_move="w" if is_white else "b",
                    speed=hdr.speed,
                    time_control=tc_str,
                    base_seconds=hdr.base_seconds,
                    increment_seconds=hdr.increment_seconds,
                    white_elo=hdr.white_elo,
                    black_elo=hdr.black_elo,
                    mover_elo=mover_elo,
                    opponent_elo=opp_elo,
                    rating_band=band,
                    fen=board.fen(),
                    epd_key=board.epd(),
                    prefix_uci=tuple(prefix_uci),
                    prefix_san=tuple(prefix_san),
                    prefix_post_clocks=tuple(prefix_clks),
                    mover_last_clk=mover_last_clk,
                    opp_last_clk=opp_last_clk,
                    mover_pre_clk_est=mover_pre_est,
                    has_complete_prefix_clocks=has_complete_prefix,
                    legal_uci=legal_uci,
                    num_legal_moves=n_legal,
                )
            )

            mover_move1_clk = white_move1_clk if is_white else black_move1_clk
            dur, dur_status = derive_move_duration(
                ply=ply,
                base_seconds=hdr.base_seconds,
                increment_seconds=hdr.increment_seconds,
                prior_mover_clk=mover_last_clk,
                post_mover_clk=pm.post_clk,
                mover_move1_clk=mover_move1_clk,
            )

            board.push(move)
            is_check = board.is_check()

            labels.append(
                DecisionLabel(
                    decision_id=decision_id,
                    game_id=hdr.game_id,
                    split=split,
                    ply=ply,
                    speed=hdr.speed,
                    rating_band=band,
                    mover=mover,
                    mover_elo=mover_elo,
                    human_uci=pm.uci,
                    human_san=pm.san,
                    post_clk=pm.post_clk,
                    target_duration_sec=dur,
                    duration_status=dur_status,
                    mover_pre_clk_est=mover_pre_est,
                    has_complete_game_clocks=game.has_complete_game_clocks,
                    is_capture=is_capture,
                    is_check=is_check,
                    is_promotion=is_promotion,
                    num_legal_moves=n_legal,
                )
            )
        else:
            board.push(move)

        prefix_uci.append(pm.uci)
        prefix_san.append(pm.san)
        prefix_clks.append(pm.post_clk)

    return inputs, labels
