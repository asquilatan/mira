"""Streaming compressed PGN reader, header screener, and record deduplication."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import io
from pathlib import Path
import re
from typing import BinaryIO, Iterator, Optional, TextIO, Tuple

from mira.schema import (
    STANDARD_START_FEN,
    TARGET_SPEEDS,
    ExclusionReason,
    HeaderCheckResult,
    classify_event_speed,
    classify_speed_from_tc,
    extract_game_id,
    parse_elo,
    parse_time_control,
)

_HEADER_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:[^"\\]|\\.)*)"\]\s*$')
_RATED_RE = re.compile(r"\brated\b", re.IGNORECASE)
_UNRATED_RE = re.compile(r"\b(?:casual|unrated)\b", re.IGNORECASE)


def _open_zstd_binary(path: Path) -> BinaryIO:
    """Open a .zst file for streaming binary read across Python 3.12 and 3.14+."""
    try:
        from compression import zstd  # Python 3.14+ stdlib

        return zstd.open(path, "rb")
    except ImportError:
        import zstandard

        fh = open(path, "rb")
        dctx = zstandard.ZstdDecompressor()
        reader = dctx.stream_reader(fh, closefd=True)
        return reader  # type: ignore[return-value]


@contextmanager
def open_pgn_stream(path: Path | str) -> Iterator[TextIO]:
    """Open a .pgn, .pgn.zst, or .pgn.gz file as a streaming UTF-8 text stream."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".zst":
        raw = _open_zstd_binary(p)
        text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
        try:
            yield text
        finally:
            text.close()
    elif suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace", newline="") as text:
            yield text
    else:
        with open(p, "rt", encoding="utf-8", errors="replace", newline="") as text:
            yield text


def _unescape_header_value(val: str) -> str:
    if "\\" not in val:
        return val
    return val.replace('\\"', '"').replace("\\\\", "\\")


def iter_raw_pgn_games(stream: TextIO) -> Iterator[Tuple[dict[str, str], str]]:
    """Yield (headers, movetext) tuples from a sequential PGN text stream.

    Tracks brace-delimited PGN comments so wrapped comment lines beginning with
    '[' (such as '[%clk ...]') do not prematurely start a new game record.
    """
    headers: dict[str, str] = {}
    movetext_lines: list[str] = []
    in_movetext = False
    brace_depth = 0

    for raw_line in stream:
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()

        if not stripped:
            if in_movetext and brace_depth == 0:
                if headers or movetext_lines:
                    yield headers, "\n".join(movetext_lines)
                headers = {}
                movetext_lines = []
                in_movetext = False
            elif in_movetext and brace_depth > 0:
                movetext_lines.append(line)
            continue

        if brace_depth == 0 and stripped.startswith("["):
            m = _HEADER_RE.match(stripped)
            if m:
                if in_movetext:
                    yield headers, "\n".join(movetext_lines)
                    headers = {}
                    movetext_lines = []
                    in_movetext = False
                headers[m.group(1)] = _unescape_header_value(m.group(2))
                continue

        # Otherwise this line belongs to movetext (or malformed record without headers)
        in_movetext = True
        movetext_lines.append(line)
        # Update brace depth cleanly
        opens = line.count("{")
        closes = line.count("}")
        if opens or closes:
            brace_depth = max(0, brace_depth + opens - closes)

    if headers or movetext_lines:
        yield headers, "\n".join(movetext_lines)


def parse_utc_timestamp(headers: dict[str, str]) -> Tuple[Optional[int], str]:
    """Parse UTCDate/UTCTime (falling back to Date) into integer Unix seconds."""
    date_str = (headers.get("UTCDate") or headers.get("Date") or "").strip()
    time_str = (headers.get("UTCTime") or "00:00:00").strip()
    if not date_str or "?" in date_str:
        return None, ""
    if "?" in time_str:
        time_str = "00:00:00"
    try:
        dt = datetime.strptime(f"{date_str} {time_str}", "%Y.%m.%d %H:%M:%S")
        return int(dt.replace(tzinfo=timezone.utc).timestamp()), date_str
    except ValueError:
        return None, ""


def screen_headers(headers: dict[str, str]) -> HeaderCheckResult:
    """Screen PGN headers for eligibility BEFORE doing board replay (TASK-102)."""
    event = headers.get("Event", "")
    white = (headers.get("White") or "").strip()
    black = (headers.get("Black") or "").strip()
    white_title = (headers.get("WhiteTitle") or "").strip()
    black_title = (headers.get("BlackTitle") or "").strip()
    white_elo, white_prov = parse_elo(headers.get("WhiteElo"))
    black_elo, black_prov = parse_elo(headers.get("BlackElo"))
    game_id = extract_game_id(headers)
    utc_ts, utc_date = parse_utc_timestamp(headers)

    def _reject(reason: ExclusionReason, speed: str = "unknown", base: int = 0, inc: int = 0) -> HeaderCheckResult:
        return HeaderCheckResult(
            eligible=False,
            exclusion_reason=reason,
            game_id=game_id,
            speed=speed,
            base_seconds=base,
            increment_seconds=inc,
            utc_timestamp=utc_ts,
            utc_date=utc_date,
            white=white,
            black=black,
            white_elo=white_elo,
            black_elo=black_elo,
            white_title=white_title,
            black_title=black_title,
            white_provisional=white_prov,
            black_provisional=black_prov,
        )

    # 1. Standard chess variant & normal starting position (REQ-002)
    variant = (headers.get("Variant") or "Standard").strip()
    if variant.lower() != "standard":
        return _reject(ExclusionReason.NON_STANDARD_VARIANT)

    setup = (headers.get("SetUp") or "").strip()
    fen = (headers.get("FEN") or "").strip()
    if setup == "1" or (fen and fen != STANDARD_START_FEN):
        return _reject(ExclusionReason.NON_STANDARD_STARTPOS)

    # 2. Rated game check
    if not _RATED_RE.search(event) or _UNRATED_RE.search(event):
        return _reject(ExclusionReason.UNRATED)

    # 3. Speed classification from TimeControl and Event
    tc_raw = (headers.get("TimeControl") or "").strip()
    ev_speed = classify_event_speed(event)
    tc_parsed = parse_time_control(tc_raw)

    if tc_raw == "-" or ev_speed == "correspondence":
        return _reject(ExclusionReason.NON_TARGET_SPEED_CORRESPONDENCE, speed="correspondence")

    if tc_parsed is None:
        return _reject(ExclusionReason.UNKNOWN_SPEED, speed="unknown")

    base_sec, inc_sec = tc_parsed
    tc_speed = classify_speed_from_tc(base_sec, inc_sec)
    if ev_speed is not None and ev_speed != tc_speed:
        return _reject(ExclusionReason.SPEED_MISMATCH, speed=tc_speed, base=base_sec, inc=inc_sec)

    if tc_speed == "ultrabullet":
        return _reject(ExclusionReason.NON_TARGET_SPEED_ULTRABULLET, speed=tc_speed, base=base_sec, inc=inc_sec)
    if tc_speed == "bullet":
        return _reject(ExclusionReason.NON_TARGET_SPEED_BULLET, speed=tc_speed, base=base_sec, inc=inc_sec)
    if tc_speed not in TARGET_SPEEDS:
        return _reject(ExclusionReason.UNKNOWN_SPEED, speed=tc_speed, base=base_sec, inc=inc_sec)

    # 4. Known bots (exclude human-vs-bot or bot-vs-bot from human benchmark)
    if white_title.upper() == "BOT" or black_title.upper() == "BOT":
        return _reject(ExclusionReason.KNOWN_BOT, speed=tc_speed, base=base_sec, inc=inc_sec)

    # 5. Player identity and ratings
    if not white or white in {"?", "Anonymous"} or not black or black in {"?", "Anonymous"}:
        return _reject(ExclusionReason.MISSING_PLAYER, speed=tc_speed, base=base_sec, inc=inc_sec)

    if white_elo is None or black_elo is None:
        return _reject(ExclusionReason.MISSING_RATING, speed=tc_speed, base=base_sec, inc=inc_sec)

    # 6. Game ID & Timestamp
    if not game_id:
        return _reject(ExclusionReason.MISSING_GAME_ID, speed=tc_speed, base=base_sec, inc=inc_sec)

    if utc_ts is None:
        return _reject(ExclusionReason.MISSING_OR_INVALID_DATE, speed=tc_speed, base=base_sec, inc=inc_sec)

    return HeaderCheckResult(
        eligible=True,
        exclusion_reason=None,
        game_id=game_id,
        speed=tc_speed,
        base_seconds=base_sec,
        increment_seconds=inc_sec,
        utc_timestamp=utc_ts,
        utc_date=utc_date,
        white=white,
        black=black,
        white_elo=white_elo,
        black_elo=black_elo,
        white_title=white_title,
        black_title=black_title,
        white_provisional=white_prov,
        black_provisional=black_prov,
    )


def compute_record_fingerprint(headers: dict[str, str], san_moves: list[str]) -> str:
    """Compute a deterministic SHA-256 fingerprint of a game record excluding Site/GameId."""
    payload = "|".join(
        [
            (headers.get("White") or "").strip(),
            (headers.get("Black") or "").strip(),
            (headers.get("WhiteElo") or "").strip(),
            (headers.get("BlackElo") or "").strip(),
            (headers.get("TimeControl") or "").strip(),
            (headers.get("UTCDate") or headers.get("Date") or "").strip(),
            (headers.get("UTCTime") or "").strip(),
            (headers.get("Result") or "").strip(),
            " ".join(san_moves),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
