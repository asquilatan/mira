use std::borrow::Cow;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

use flate2::read::GzDecoder;
use memchr::{memchr, memchr2, memmem, memrchr};
use sha2::{Digest, Sha256};
use shakmaty::{attacks, Chess, Color, Position};

pub const STANDARD_START_FEN: &[u8] =
    b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub const TARGET_SPEEDS: [&str; 3] = ["blitz", "rapid", "classical"];
pub const ALL_BANDS: [&str; 10] = [
    "<1000",
    "1000-1399",
    "1400-1699",
    "1700-1999",
    "2000-2199",
    "2200-2399",
    "2400-2599",
    "2600-2799",
    "2800-3000",
    ">3000",
];
pub const TITLED_CODES: [&[u8]; 10] = [
    b"GM", b"IM", b"FM", b"CM", b"NM", b"WGM", b"WIM", b"WFM", b"WCM", b"LM",
];

pub const CHUNK_TARGET_BYTES: usize = 2 * 1024 * 1024;
pub const READ_BLOCK_BYTES: usize = 4 * 1024 * 1024;

#[repr(u8)]
#[derive(Copy, Clone)]
pub enum Excl {
    NonStandardVariant = 0,
    NonStandardStartpos = 1,
    Unrated = 2,
    NonTargetSpeedCorrespondence = 3,
    UnknownSpeed = 4,
    SpeedMismatch = 5,
    NonTargetSpeedUltrabullet = 6,
    NonTargetSpeedBullet = 7,
    KnownBot = 8,
    MissingPlayer = 9,
    MissingRating = 10,
    MissingGameId = 11,
    MissingOrInvalidDate = 12,
    DuplicateGameId = 13,
    MalformedOrIllegalMovetext = 14,
    DuplicateRecord = 15,
}

pub const EXCL_NAMES: [&str; 16] = [
    "non_standard_variant",
    "non_standard_startpos",
    "unrated",
    "non_target_speed_correspondence",
    "unknown_speed",
    "speed_mismatch",
    "non_target_speed_ultrabullet",
    "non_target_speed_bullet",
    "known_bot",
    "missing_player",
    "missing_rating",
    "missing_game_id",
    "missing_or_invalid_date",
    "duplicate_game_id",
    "malformed_or_illegal_movetext",
    "duplicate_record",
];

#[derive(Copy, Clone)]
pub struct MonthKey {
    pub bytes: [u8; 16],
    pub len: u8,
}

impl MonthKey {
    pub fn from_slice(s: &[u8]) -> Self {
        let mut bytes = [0u8; 16];
        let len = s.len().min(16);
        bytes[..len].copy_from_slice(&s[..len]);
        Self {
            bytes,
            len: len as u8,
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

#[inline]
pub fn hash_u128(bytes: &[u8]) -> u128 {
    let digest = Sha256::digest(bytes);
    let mut arr = [0u8; 16];
    arr.copy_from_slice(&digest[..16]);
    u128::from_le_bytes(arr)
}

#[inline]
pub fn trim_ascii_ws(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if matches!(first, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if matches!(last, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

#[inline]
pub fn trim_start_ascii_ws(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if matches!(first, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            b = &b[1..];
        } else {
            break;
        }
    }
    b
}

#[inline]
pub fn strip_cr(b: &[u8]) -> &[u8] {
    b.strip_suffix(b"\r").unwrap_or(b)
}

#[inline]
pub fn parse_header_bytes(trimmed: &[u8]) -> Option<(&[u8], &[u8])> {
    let inner = trimmed.strip_prefix(b"[")?.strip_suffix(b"]")?;
    let space_idx = inner
        .iter()
        .position(|&c| matches!(c, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c))?;
    let key = &inner[..space_idx];
    if key.is_empty()
        || !key
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    let rest = trim_start_ascii_ws(&inner[space_idx..]);
    let val_inner = rest.strip_prefix(b"\"")?.strip_suffix(b"\"")?;
    Some((key, val_inner))
}

#[inline]
pub fn unescape_header_val<'a>(raw: &'a [u8], scratch: &'a mut Vec<u8>) -> Cow<'a, [u8]> {
    if memchr(b'\\', raw).is_none() {
        return Cow::Borrowed(raw);
    }
    scratch.clear();
    scratch.reserve(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' && i + 1 < raw.len() && (raw[i + 1] == b'"' || raw[i + 1] == b'\\') {
            scratch.push(raw[i + 1]);
            i += 2;
        } else {
            scratch.push(raw[i]);
            i += 1;
        }
    }
    Cow::Borrowed(scratch.as_slice())
}

#[derive(Default)]
pub struct RawHeaders<'a> {
    pub event: &'a [u8],
    pub site: &'a [u8],
    pub game_id: &'a [u8],
    pub white: &'a [u8],
    pub black: &'a [u8],
    pub white_title: &'a [u8],
    pub black_title: &'a [u8],
    pub white_elo: &'a [u8],
    pub black_elo: &'a [u8],
    pub variant: Option<&'a [u8]>,
    pub setup: &'a [u8],
    pub fen: &'a [u8],
    pub tc: &'a [u8],
    pub utc_date: &'a [u8],
    pub date: &'a [u8],
    pub utc_time: &'a [u8],
    pub result: &'a [u8],
}

impl<'a> RawHeaders<'a> {
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    pub fn set(&mut self, key: &[u8], val: &'a [u8]) {
        match key {
            b"Event" => self.event = val,
            b"Site" => self.site = val,
            b"GameId" => self.game_id = val,
            b"White" => self.white = val,
            b"Black" => self.black = val,
            b"WhiteTitle" => self.white_title = val,
            b"BlackTitle" => self.black_title = val,
            b"WhiteElo" => self.white_elo = val,
            b"BlackElo" => self.black_elo = val,
            b"Variant" => self.variant = Some(val),
            b"SetUp" => self.setup = val,
            b"FEN" => self.fen = val,
            b"TimeControl" => self.tc = val,
            b"UTCDate" => self.utc_date = val,
            b"Date" => self.date = val,
            b"UTCTime" => self.utc_time = val,
            b"Result" => self.result = val,
            _ => {}
        }
    }
}

#[inline]
pub fn classify_band_idx(elo: i32) -> usize {
    if elo < 1000 {
        0
    } else if elo <= 1399 {
        1
    } else if elo <= 1699 {
        2
    } else if elo <= 1999 {
        3
    } else if elo <= 2199 {
        4
    } else if elo <= 2399 {
        5
    } else if elo <= 2599 {
        6
    } else if elo <= 2799 {
        7
    } else if elo <= 3000 {
        8
    } else {
        9
    }
}

#[inline]
fn parse_u32_ascii(b: &[u8]) -> Option<u32> {
    if b.is_empty() {
        return None;
    }
    let mut val: u32 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((c - b'0') as u32)?;
    }
    Some(val)
}

#[inline]
pub fn parse_elo_with_prov(raw: &[u8]) -> Option<(i32, bool)> {
    let mut s = trim_ascii_ws(raw);
    if s.is_empty() || s == b"?" {
        return None;
    }
    let mut prov = false;
    if let Some(stripped) = s.strip_suffix(b"?") {
        s = trim_ascii_ws(stripped);
        prov = true;
    }
    let val = parse_u32_ascii(s)? as i32;
    if val <= 0 {
        None
    } else {
        Some((val, prov))
    }
}

#[inline]
pub fn parse_elo_bytes(raw: &[u8]) -> Option<i32> {
    parse_elo_with_prov(raw).map(|(v, _)| v)
}

#[inline]
pub fn parse_tc_bytes(raw: &[u8]) -> Option<(i64, i64)> {
    let s = trim_ascii_ws(raw);
    let plus = memchr(b'+', s)?;
    let base = parse_u32_ascii(trim_ascii_ws(&s[..plus]))? as i64;
    let inc = parse_u32_ascii(trim_ascii_ws(&s[plus + 1..]))? as i64;
    Some((base, inc))
}

#[inline]
pub fn classify_speed_tc(base: i64, inc: i64) -> usize {
    // 0=blitz, 1=rapid, 2=classical, 3=ultrabullet, 4=bullet
    let est = base + 40 * inc;
    if est < 30 {
        3
    } else if est < 180 {
        4
    } else if est < 480 {
        0
    } else if est < 1500 {
        1
    } else {
        2
    }
}

#[inline]
fn find_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> Option<usize> {
    let nl = needle_lower.len();
    if nl == 0 {
        return Some(0);
    }
    if haystack.len() < nl {
        return None;
    }
    let first_l = needle_lower[0];
    let first_u = first_l.to_ascii_uppercase();
    let end = haystack.len() - nl + 1;
    let mut i = 0;
    while i < end {
        let b = haystack[i];
        if (b == first_l || b == first_u) && haystack[i..i + nl].eq_ignore_ascii_case(needle_lower)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
pub fn contains_ascii_word_ci(haystack: &[u8], word_lower: &[u8]) -> bool {
    let wlen = word_lower.len();
    if wlen > haystack.len() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = find_ascii_ci(&haystack[start..], word_lower) {
        let idx = start + pos;
        let left_ok = idx == 0 || !haystack[idx - 1].is_ascii_alphanumeric();
        let right_idx = idx + wlen;
        let right_ok = right_idx == haystack.len() || !haystack[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

#[inline]
pub fn classify_event_speed_ci(ev: &[u8]) -> Option<usize> {
    // 0=blitz, 1=rapid, 2=classical, 3=ultrabullet, 4=bullet, 5=correspondence
    const PATTERNS: [(&[u8], usize); 6] = [
        (b"ultrabullet", 3),
        (b"bullet", 4),
        (b"blitz", 0),
        (b"rapid", 1),
        (b"classical", 2),
        (b"correspondence", 5),
    ];
    for &(pat, code) in &PATTERNS {
        if find_ascii_ci(ev, pat).is_some() {
            return Some(code);
        }
    }
    None
}

#[inline]
pub fn is_valid_utc_date_bytes(date: &[u8], time: &[u8]) -> bool {
    let d = trim_ascii_ws(date);
    if d.len() != 10 || d[4] != b'.' || d[7] != b'.' || d.contains(&b'?') {
        return false;
    }
    let Some(y) = parse_u32_ascii(&d[0..4]) else {
        return false;
    };
    let Some(m) = parse_u32_ascii(&d[5..7]) else {
        return false;
    };
    let Some(day) = parse_u32_ascii(&d[8..10]) else {
        return false;
    };
    if !(1900..=2100).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return false;
    }
    let t_trimmed = trim_ascii_ws(time);
    let t: &[u8] = if t_trimmed.is_empty() || t_trimmed.contains(&b'?') {
        b"00:00:00"
    } else {
        t_trimmed
    };
    if t.len() != 8 || t[2] != b':' || t[5] != b':' {
        return false;
    }
    let Some(hh) = parse_u32_ascii(&t[0..2]) else {
        return false;
    };
    let Some(mm) = parse_u32_ascii(&t[3..5]) else {
        return false;
    };
    let Some(ss) = parse_u32_ascii(&t[6..8]) else {
        return false;
    };
    hh < 24 && mm < 60 && ss < 60
}

#[inline]
pub fn parse_clk_seconds_bytes(comment: &[u8]) -> Option<f64> {
    let idx = memmem::find(comment, b"[%clk ")?;
    let rest = trim_start_ascii_ws(&comment[idx + 6..]);
    let end = rest
        .iter()
        .position(|&c| matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | b']'))
        .unwrap_or(rest.len());
    let tok = &rest[..end];
    let c1 = memchr(b':', tok)?;
    let h = parse_u32_ascii(&tok[..c1])? as f64;
    let rem1 = &tok[c1 + 1..];
    let c2 = memchr(b':', rem1)?;
    let m = parse_u32_ascii(&rem1[..c2])? as f64;
    if m >= 60.0 {
        return None;
    }
    let s_bytes = &rem1[c2 + 1..];
    if s_bytes.is_empty() || memchr(b':', s_bytes).is_some() {
        return None;
    }
    let s_str = std::str::from_utf8(s_bytes).ok()?;
    let s: f64 = s_str.parse().ok()?;
    if !s.is_finite() || s < 0.0 || s >= 60.0 {
        return None;
    }
    Some(h * 3600.0 + m * 60.0 + s)
}

#[inline]
pub fn is_titled_bytes(title: &[u8]) -> bool {
    let t = trim_ascii_ws(title);
    !t.is_empty() && TITLED_CODES.iter().any(|&code| t.eq_ignore_ascii_case(code))
}

#[inline]
pub fn extract_game_id_bytes<'a>(h: &RawHeaders<'a>) -> Option<&'a [u8]> {
    let g_hdr = trim_ascii_ws(h.game_id);
    if !g_hdr.is_empty() && g_hdr != b"?" {
        return Some(g_hdr);
    }
    let mut s = trim_ascii_ws(h.site);
    while let Some(stripped) = s.strip_suffix(b"/") {
        s = stripped;
    }
    if s.is_empty() || s == b"?" {
        return None;
    }
    let tail = match s.iter().rposition(|&b| b == b'/') {
        Some(pos) => trim_ascii_ws(&s[pos + 1..]),
        None => s,
    };
    if tail.is_empty() || tail == b"?" {
        None
    } else {
        Some(tail)
    }
}

pub fn tokenize_mainline_bytes(
    movetext: &[u8],
    tokens: &mut Vec<(u32, u32, Option<f64>)>,
) -> bool {
    tokens.clear();
    let n = movetext.len();
    let mut i = 0usize;

    while i < n {
        let ch = movetext[i];
        if matches!(ch, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
            continue;
        }
        if ch == b'{' {
            let Some(rel_end) = memchr(b'}', &movetext[i + 1..]) else {
                return false;
            };
            let end = i + 1 + rel_end;
            let comment = &movetext[i + 1..end];
            if let Some(clk) = parse_clk_seconds_bytes(comment) {
                if let Some(last) = tokens.last_mut() {
                    if last.2.is_none() {
                        last.2 = Some(clk);
                    }
                }
            }
            i = end + 1;
            continue;
        }
        if ch == b'(' {
            let mut depth = 1usize;
            i += 1;
            while i < n && depth > 0 {
                let c = movetext[i];
                if c == b'{' {
                    let Some(rel_end) = memchr(b'}', &movetext[i + 1..]) else {
                        return false;
                    };
                    i = i + 1 + rel_end + 1;
                    continue;
                }
                if c == b'(' {
                    depth += 1;
                } else if c == b')' {
                    depth -= 1;
                }
                i += 1;
            }
            if depth != 0 {
                return false;
            }
            continue;
        }
        if ch == b';' {
            match memchr(b'\n', &movetext[i + 1..]) {
                Some(rel) => i = i + 1 + rel + 1,
                None => i = n,
            }
            continue;
        }

        let start = i;
        while i < n
            && !matches!(
                movetext[i],
                b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | b'{' | b'}' | b'(' | b')'
            )
        {
            i += 1;
        }
        let mut tok = &movetext[start..i];
        let mut tok_start = start;
        if tok.is_empty() {
            i += 1;
            continue;
        }
        if matches!(tok, b"1-0" | b"0-1" | b"1/2-1/2" | b"*") {
            break;
        }
        if tok[0] == b'$' {
            continue;
        }
        if tok.ends_with(b".")
            && tok
                .iter()
                .rev()
                .skip_while(|&&b| b == b'.')
                .all(|b| b.is_ascii_digit())
        {
            continue;
        }
        if tok[0].is_ascii_digit() {
            if let Some(dot) = tok.iter().rposition(|&b| b == b'.') {
                if tok[..dot].iter().all(|&b| b.is_ascii_digit() || b == b'.') {
                    tok_start += dot + 1;
                    tok = &tok[dot + 1..];
                    if tok.is_empty() {
                        continue;
                    }
                }
            }
        }
        if matches!(tok, b"1-0" | b"0-1" | b"1/2-1/2" | b"*") {
            break;
        }
        if tok.iter().any(|&b| b != b'!' && b != b'?') {
            tokens.push((tok_start as u32, i as u32, None));
        }
    }

    !tokens.is_empty()
}

#[inline]
pub fn normalize_san_token<'a>(raw: &'a [u8], stack_buf: &'a mut [u8; 32]) -> Option<&'a [u8]> {
    let needs_clean = raw.iter().any(|&b| b == b'!' || b == b'?') || raw.starts_with(b"0-0");
    if !needs_clean {
        return Some(raw);
    }
    let mut len = 0usize;
    let mut i = 0usize;
    if raw.starts_with(b"0-0-0") {
        stack_buf[..5].copy_from_slice(b"O-O-O");
        len = 5;
        i = 5;
    } else if raw.starts_with(b"0-0") {
        stack_buf[..3].copy_from_slice(b"O-O");
        len = 3;
        i = 3;
    }
    while i < raw.len() {
        let b = raw[i];
        if b != b'!' && b != b'?' {
            if len >= stack_buf.len() {
                return None;
            }
            stack_buf[len] = b;
            len += 1;
        }
        i += 1;
    }
    if len == 0 {
        None
    } else {
        Some(&stack_buf[..len])
    }
}

#[inline]
pub fn is_forced_position(pos: &Chess) -> bool {
    if pos.checkers().is_empty() {
        let board = pos.board();
        let turn = pos.turn();
        if let Some(king) = board.king_of(turn) {
            let us = board.by_color(turn);
            let occ = board.occupied();
            let king_rays = attacks::queen_attacks(king, occ);
            let unpinned = us & !king_rays;

            let mut count = 0u32;
            let unpinned_pawns = board.pawns() & unpinned;
            if unpinned_pawns.any() {
                let pushes = match turn {
                    Color::White => (unpinned_pawns.0 << 8) & !occ.0,
                    Color::Black => (unpinned_pawns.0 >> 8) & !occ.0,
                };
                count += pushes.count_ones();
                if count >= 2 {
                    return false;
                }
            }

            for sq in board.knights() & unpinned {
                count += (attacks::knight_attacks(sq) & !us).count() as u32;
                if count >= 2 {
                    return false;
                }
            }

            for sq in (board.bishops() | board.queens()) & unpinned {
                count += (attacks::bishop_attacks(sq, occ) & !us).count() as u32;
                if count >= 2 {
                    return false;
                }
            }

            for sq in (board.rooks() | board.queens()) & unpinned {
                count += (attacks::rook_attacks(sq, occ) & !us).count() as u32;
                if count >= 2 {
                    return false;
                }
            }
        }
    }
    pos.legal_moves().len() < 2
}

pub fn for_each_game_in_chunk<'a, F>(chunk: &'a [u8], mut on_game: F)
where
    F: FnMut(&RawHeaders<'a>, &'a [u8], &'a [u8]),
{
    let mut headers = RawHeaders::default();
    let mut has_headers = false;
    let mut in_movetext = false;
    let mut brace_depth: usize = 0;
    let mut game_start: usize = 0;
    let mut movetext_start: usize = 0;
    let mut movetext_end: usize = 0;

    let n = chunk.len();
    let mut pos = 0usize;
    while pos < n {
        let line_start = pos;
        let line_end_nl = match memchr(b'\n', &chunk[pos..]) {
            Some(rel) => pos + rel,
            None => n,
        };
        pos = if line_end_nl < n { line_end_nl + 1 } else { n };
        let line = strip_cr(&chunk[line_start..line_end_nl]);
        let stripped = trim_ascii_ws(line);

        if stripped.is_empty() {
            if in_movetext && brace_depth == 0 {
                let mt = &chunk[movetext_start..movetext_end];
                if has_headers || !mt.is_empty() {
                    on_game(&headers, mt, &chunk[game_start..movetext_end]);
                }
                headers.reset();
                has_headers = false;
                in_movetext = false;
                game_start = pos;
                movetext_start = 0;
                movetext_end = 0;
            } else if in_movetext && brace_depth > 0 {
                movetext_end = line_end_nl;
            }
            continue;
        }

        if brace_depth == 0 && stripped.starts_with(b"[") {
            if let Some((k, v)) = parse_header_bytes(stripped) {
                if in_movetext {
                    let mt = &chunk[movetext_start..movetext_end];
                    if has_headers || !mt.is_empty() {
                        on_game(&headers, mt, &chunk[game_start..movetext_end]);
                    }
                    headers.reset();
                    in_movetext = false;
                    game_start = line_start;
                    movetext_start = 0;
                    movetext_end = 0;
                } else if !has_headers {
                    game_start = line_start;
                }
                headers.set(k, v);
                has_headers = true;
                continue;
            }
        }

        if !in_movetext {
            if !has_headers {
                game_start = line_start;
            }
            in_movetext = true;
            movetext_start = line_start;
        }
        movetext_end = line_end_nl;
        for &b in line {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' && brace_depth > 0 {
                brace_depth -= 1;
            }
        }
    }

    if has_headers || in_movetext {
        let mt = if in_movetext {
            &chunk[movetext_start..movetext_end]
        } else {
            &[]
        };
        let end = if in_movetext { movetext_end } else { n };
        on_game(&headers, mt, &chunk[game_start..end]);
    }
}

pub fn open_reader(path: &Path) -> std::io::Result<Box<dyn Read + Send>> {
    let f = File::open(path)?;
    let buf_r = BufReader::with_capacity(4 * 1024 * 1024, f);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "zst" {
        let dec = zstd::stream::read::Decoder::with_buffer(buf_r)?;
        Ok(Box::new(dec))
    } else if ext == "gz" {
        let dec = GzDecoder::new(buf_r);
        Ok(Box::new(dec))
    } else {
        Ok(Box::new(buf_r))
    }
}

pub fn decompress_raw_blocks(
    mut reader: Box<dyn Read + Send>,
    raw_tx: mpsc::SyncSender<Vec<u8>>,
) -> (u64, f64) {
    let mut decompressed_bytes: u64 = 0;
    let mut read_secs: f64 = 0.0;
    loop {
        let mut block = vec![0u8; READ_BLOCK_BYTES];
        let tr0 = Instant::now();
        let mut filled = 0usize;
        while filled < READ_BLOCK_BYTES {
            let n = reader
                .read(&mut block[filled..])
                .expect("I/O error reading PGN");
            if n == 0 {
                break;
            }
            filled += n;
        }
        read_secs += tr0.elapsed().as_secs_f64();
        if filled == 0 {
            break;
        }
        decompressed_bytes += filled as u64;
        block.truncate(filled);
        if raw_tx.send(block).is_err() {
            break;
        }
    }
    (decompressed_bytes, read_secs)
}

pub fn split_raw_blocks_into_chunks(
    raw_rx: mpsc::Receiver<Vec<u8>>,
    chunk_tx: mpsc::SyncSender<(u64, Vec<u8>)>,
) -> f64 {
    let mut buf: Vec<u8> = Vec::with_capacity(READ_BLOCK_BYTES * 2);
    let mut scan_pos: usize = 0;
    let mut last_safe_end: usize = 0;
    let mut in_movetext = false;
    let mut brace_depth: usize = 0;
    let mut has_content = false;
    let mut chunk_idx: u64 = 0;
    let mut scan_secs: f64 = 0.0;

    while let Ok(block) = raw_rx.recv() {
        let ts0 = Instant::now();
        buf.extend_from_slice(&block);

        let complete_end = match memrchr(b'\n', &buf[scan_pos..]) {
            Some(rel) => scan_pos + rel + 1,
            None => scan_pos,
        };

        let mut line_start = scan_pos;
        while line_start < complete_end {
            let nl_pos = line_start + memchr(b'\n', &buf[line_start..complete_end]).unwrap();
            let line_end = nl_pos + 1;
            let line = strip_cr(&buf[line_start..nl_pos]);
            let stripped = trim_ascii_ws(line);

            if stripped.is_empty() {
                if in_movetext && brace_depth == 0 {
                    if has_content {
                        last_safe_end = line_end;
                        has_content = false;
                    }
                    in_movetext = false;
                } else if in_movetext && brace_depth > 0 {
                    has_content = true;
                }
                line_start = line_end;
                continue;
            }

            if brace_depth == 0
                && stripped.starts_with(b"[")
                && parse_header_bytes(stripped).is_some()
            {
                if in_movetext {
                    last_safe_end = line_start;
                    in_movetext = false;
                }
                has_content = true;
                line_start = line_end;
                continue;
            }

            in_movetext = true;
            has_content = true;
            let mut bpos = 0;
            while let Some(rel) = memchr2(b'{', b'}', &line[bpos..]) {
                let hit = bpos + rel;
                if line[hit] == b'{' {
                    brace_depth += 1;
                } else {
                    brace_depth = brace_depth.saturating_sub(1);
                }
                bpos = hit + 1;
            }
            line_start = line_end;
        }
        scan_pos = complete_end;

        if last_safe_end >= CHUNK_TARGET_BYTES {
            let chunk = buf[..last_safe_end].to_vec();
            scan_secs += ts0.elapsed().as_secs_f64();
            if chunk_tx.send((chunk_idx, chunk)).is_err() {
                return scan_secs;
            }
            chunk_idx += 1;
            let rem = buf.len() - last_safe_end;
            buf.copy_within(last_safe_end.., 0);
            buf.truncate(rem);
            scan_pos -= last_safe_end;
            last_safe_end = 0;
        } else {
            scan_secs += ts0.elapsed().as_secs_f64();
        }
    }

    if !buf.is_empty() {
        let _ = chunk_tx.send((chunk_idx, buf));
    }
    scan_secs
}

pub fn default_worker_count() -> usize {
    let hw_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let default_workers = hw_threads.saturating_sub(2).max(2);
    std::env::var("MIRA_WORKERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&w| w >= 1)
        .unwrap_or(default_workers)
}
