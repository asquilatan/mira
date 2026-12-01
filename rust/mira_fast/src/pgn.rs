use std::borrow::Cow;

use memchr::{memchr, memmem};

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
pub fn parse_elo_bytes(raw: &[u8]) -> Option<i32> {
    let mut s = trim_ascii_ws(raw);
    if s.is_empty() || s == b"?" {
        return None;
    }
    if let Some(stripped) = s.strip_suffix(b"?") {
        s = trim_ascii_ws(stripped);
    }
    let val = parse_u32_ascii(s)? as i32;
    if val <= 0 { None } else { Some(val) }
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
        if (b == first_l || b == first_u) && haystack[i..i + nl].eq_ignore_ascii_case(needle_lower) {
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
