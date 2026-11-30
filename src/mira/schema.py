"""Core schemas, rating bands, speed classification, and clock/duration rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import re
from typing import Optional, Tuple

STANDARD_START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

TARGET_SPEEDS = ("blitz", "rapid", "classical")
ALL_SPEEDS = (
    "ultrabullet",
    "bullet",
    "blitz",
    "rapid",
    "classical",
    "correspondence",
    "unknown",
)

# REQ-003: Primary and secondary mover rating bands.
# Above-3000 is preserved explicitly as an overflow bucket so sparse extreme
# ratings are neither silently dropped nor merged into 2800-3000.
RATING_BANDS: tuple[tuple[str, Optional[int], Optional[int], str], ...] = (
    ("<1000", None, 999, "secondary"),
    ("1000-1399", 1000, 1399, "secondary"),
    ("1400-1699", 1400, 1699, "secondary"),
    ("1700-1999", 1700, 1999, "secondary"),
    ("2000-2199", 2000, 2199, "primary"),
    ("2200-2399", 2200, 2399, "primary"),
    ("2400-2599", 2400, 2599, "primary"),
    ("2600-2799", 2600, 2799, "primary"),
    ("2800-3000", 2800, 3000, "primary"),
    (">3000", 3001, None, "overflow"),
)

PRIMARY_BAND_NAMES = tuple(b[0] for b in RATING_BANDS if b[3] == "primary")
SECONDARY_BAND_NAMES = tuple(b[0] for b in RATING_BANDS if b[3] == "secondary")
ALL_BAND_NAMES = tuple(b[0] for b in RATING_BANDS)

# Clock bands for train-only median timing control (TASK-107).
CLOCK_BANDS: tuple[tuple[str, float, float], ...] = (
    ("critical_<15s", -math.inf, 15.0),
    ("low_15-59s", 15.0, 60.0),
    ("mid_60-299s", 60.0, 300.0),
    ("high_>=300s", 300.0, math.inf),
)

TITLED_CODES = frozenset({"GM", "IM", "FM", "CM", "NM", "WGM", "WIM", "WFM", "WCM", "LM"})

_TC_RE = re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*$")
_CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d{2}):(\d{2}(?:\.\d+)?)\]")
_EVENT_SPEED_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ultrabullet", "ultrabullet"),
    ("bullet", "bullet"),
    ("blitz", "blitz"),
    ("rapid", "rapid"),
    ("classical", "classical"),
    ("correspondence", "correspondence"),
)


class ExclusionReason(str, Enum):
    NON_STANDARD_VARIANT = "non_standard_variant"
    NON_STANDARD_STARTPOS = "non_standard_startpos"
    UNRATED = "unrated"
    NON_TARGET_SPEED_ULTRABULLET = "non_target_speed_ultrabullet"
    NON_TARGET_SPEED_BULLET = "non_target_speed_bullet"
    NON_TARGET_SPEED_CORRESPONDENCE = "non_target_speed_correspondence"
    UNKNOWN_SPEED = "unknown_speed"
    SPEED_MISMATCH = "speed_mismatch"
    KNOWN_BOT = "known_bot"
    MISSING_RATING = "missing_rating"
    MISSING_GAME_ID = "missing_game_id"
    MISSING_OR_INVALID_DATE = "missing_or_invalid_date"
    MISSING_PLAYER = "missing_player"
    DUPLICATE_GAME_ID = "duplicate_game_id"
    DUPLICATE_RECORD = "duplicate_record"
    MALFORMED_OR_ILLEGAL_MOVETEXT = "malformed_or_illegal_movetext"


def classify_rating_band(elo: int) -> str:
    """Map an integer rating to its REQ-003 band name."""
    for name, lo, hi, _tier in RATING_BANDS:
        if (lo is None or elo >= lo) and (hi is None or elo <= hi):
            return name
    raise ValueError(f"Unable to classify rating {elo}")


def classify_clock_band(clock_seconds: Optional[float]) -> str:
    """Map a pre-move clock reading in seconds to a discrete clock band."""
    if clock_seconds is None or math.isnan(clock_seconds):
        return "missing"
    for name, lo, hi in CLOCK_BANDS:
        if lo <= clock_seconds < hi:
            return name
    return "high_>=300s"


def parse_time_control(tc_str: str) -> Optional[Tuple[int, int]]:
    """Parse standard Lichess 'base+increment' time control string (seconds)."""
    if not tc_str:
        return None
    m = _TC_RE.match(tc_str)
    if not m:
        return None
    base = int(m.group(1))
    inc = int(m.group(2))
    if base < 0 or inc < 0:
        return None
    return base, inc


def classify_speed_from_tc(base: int, inc: int) -> str:
    """Lichess standard speed classification from base + 40 * increment (seconds)."""
    est_total = base + 40 * inc
    if est_total < 30:
        return "ultrabullet"
    if est_total < 180:
        return "bullet"
    if est_total < 480:
        return "blitz"
    if est_total < 1500:
        return "rapid"
    return "classical"


def classify_event_speed(event: str) -> Optional[str]:
    """Extract speed label from Lichess Event header when present."""
    ev = (event or "").lower()
    for token, speed in _EVENT_SPEED_PATTERNS:
        if token in ev:
            return speed
    return None


def parse_elo(raw: Optional[str]) -> Tuple[Optional[int], bool]:
    """Parse an Elo header, returning (int_elo_or_None, is_provisional_flag)."""
    if raw is None:
        return None, False
    text = raw.strip()
    if not text or text == "?":
        return None, False
    provisional = text.endswith("?")
    if provisional:
        text = text[:-1].strip()
    if not text.isdigit():
        return None, provisional
    val = int(text)
    if val <= 0:
        return None, provisional
    return val, provisional


def parse_clk_comment(comment: str) -> Optional[float]:
    """Extract remaining clock in seconds from a PGN move comment ({ [%clk H:MM:SS] })."""
    if not comment:
        return None
    m = _CLK_RE.search(comment)
    if not m:
        return None
    hours = int(m.group(1))
    minutes = int(m.group(2))
    seconds = float(m.group(3))
    if minutes >= 60 or seconds >= 60.0:
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


def extract_game_id(headers: dict[str, str]) -> Optional[str]:
    """Extract canonical Lichess game ID from GameId or Site header."""
    gid = (headers.get("GameId") or "").strip()
    if gid and gid != "?":
        return gid
    site = (headers.get("Site") or "").strip()
    if not site or site == "?":
        return None
    tail = site.rstrip("/").rsplit("/", 1)[-1].strip()
    if not tail or tail == "?":
        return None
    return tail


def derive_move_duration(
    ply: int,
    base_seconds: int,
    increment_seconds: int,
    prior_mover_clk: Optional[float],
    post_mover_clk: Optional[float],
    mover_move1_clk: Optional[float],
) -> Tuple[Optional[float], str]:
    """Derive observed human move think duration (seconds) strictly where verified.

    Lichess convention:
      - Move 1 (ply 0 for White, ply 1 for Black): game clock does not tick and
        increment is not awarded on move 1; post-move clk normally equals base_seconds
        (or base//2 if berserked). Duration is unclocked -> (None, "move1_unclocked").
      - Ply >= 2: mover starts with prior_mover_clk (from ply-2), earns increment_seconds,
        and ends with post_mover_clk. If increment > 0 and mover's move-1 clock did not
        equal base_seconds (e.g. tournament berserk disables increment), increment
        convention is unverified -> (None, "unverified_increment_start").
      - Negative derived durations (e.g. opponent +15s or anomalous jump) are flagged
        and masked out -> (None, "inconsistent_negative").
    """
    if ply < 2:
        return None, "move1_unclocked"
    if prior_mover_clk is None or post_mover_clk is None:
        return None, "missing_clk"
    if increment_seconds > 0:
        if mover_move1_clk is None or abs(mover_move1_clk - float(base_seconds)) > 1e-6:
            return None, "unverified_increment_start"
    raw = prior_mover_clk + float(increment_seconds) - post_mover_clk
    if raw < -1e-6:
        return None, "inconsistent_negative"
    return max(0.0, round(raw, 3)), "ok"


@dataclass(frozen=True)
class HeaderCheckResult:
    eligible: bool
    exclusion_reason: Optional[ExclusionReason]
    game_id: Optional[str]
    speed: str
    base_seconds: int
    increment_seconds: int
    utc_timestamp: Optional[int]
    utc_date: str
    white: str
    black: str
    white_elo: Optional[int]
    black_elo: Optional[int]
    white_title: str
    black_title: str
    white_provisional: bool
    black_provisional: bool
