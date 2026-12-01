use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use flate2::read::GzDecoder;
use memchr::{memchr, memchr2, memrchr};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use sha2::{Digest, Sha256};
use shakmaty::san::SanPlus;
use shakmaty::{attacks, Chess, Color, Position};

use crate::pgn::{
    classify_band_idx, classify_event_speed_ci, classify_speed_tc, contains_ascii_word_ci,
    is_titled_bytes, is_valid_utc_date_bytes, parse_clk_seconds_bytes, parse_elo_bytes,
    parse_header_bytes, parse_tc_bytes, strip_cr, trim_ascii_ws, unescape_header_val, RawHeaders,
    ALL_BANDS, STANDARD_START_FEN, TARGET_SPEEDS,
};

const CHUNK_TARGET_BYTES: usize = 2 * 1024 * 1024;
const READ_BLOCK_BYTES: usize = 4 * 1024 * 1024;

#[repr(u8)]
#[derive(Copy, Clone)]
enum Excl {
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

const EXCL_NAMES: [&str; 16] = [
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

#[derive(Serialize)]
struct CellInventory {
    month: String,
    speed: String,
    rating_band: String,
    tier: String,
    observed_min_elo: Option<i32>,
    observed_max_elo: Option<i32>,
    header_games: u64,
    replay_verified_games: u64,
    total_plies: u64,
    forced_plies: u64,
    decisions: u64,
    unique_movers: usize,
    top5_mover_share: f64,
    max_mover_share: f64,
    titled_movers: usize,
    titled_decisions: u64,
    decisions_missing_post_clk: u64,
    decisions_with_prior_clk: u64,
    decisions_with_usable_duration: u64,
    complete_clock_games: u64,
    is_sample_estimate: bool,
    coverage_screen_ok: bool,
}

#[derive(Serialize)]
struct InventoryTelemetry {
    input_bytes: u64,
    decompressed_bytes: u64,
    retained_bytes: u64,
    peak_disk_bytes: u64,
    peak_ram_bytes: u64,
    elapsed_cpu_seconds: f64,
    elapsed_wall_seconds: f64,
    parser_backend: String,
}

#[derive(Serialize)]
struct InventoryReport {
    source_path: String,
    source_sha256: Option<String>,
    total_records_read: u64,
    header_eligible_games: u64,
    replay_verified_games: u64,
    replay_mode: String,
    exclusions: HashMap<String, u64>,
    cells: Vec<CellInventory>,
    telemetry: InventoryTelemetry,
}

struct CellAcc {
    seen: bool,
    min_elo: Option<i32>,
    max_elo: Option<i32>,
    header_games: u64,
    replay_verified_games: u64,
    total_plies: u64,
    forced_plies: u64,
    decisions: u64,
    mover_counts: FxHashMap<u32, u64>,
    titled_movers: FxHashSet<u32>,
    titled_decisions: u64,
    decisions_missing_post_clk: u64,
    decisions_with_prior_clk: u64,
    decisions_with_usable_duration: u64,
    complete_clock_games: u64,
}

impl Default for CellAcc {
    fn default() -> Self {
        Self {
            seen: false,
            min_elo: None,
            max_elo: None,
            header_games: 0,
            replay_verified_games: 0,
            total_plies: 0,
            forced_plies: 0,
            decisions: 0,
            mover_counts: FxHashMap::default(),
            titled_movers: FxHashSet::default(),
            titled_decisions: 0,
            decisions_missing_post_clk: 0,
            decisions_with_prior_clk: 0,
            decisions_with_usable_duration: 0,
            complete_clock_games: 0,
        }
    }
}

impl CellAcc {
    #[inline]
    fn observe_elo(&mut self, elo: i32) {
        self.min_elo = Some(self.min_elo.map_or(elo, |m| m.min(elo)));
        self.max_elo = Some(self.max_elo.map_or(elo, |m| m.max(elo)));
    }

    fn finalize(self, month: &str, speed_idx: usize, band_idx: usize) -> CellInventory {
        let tier = if band_idx < 4 {
            "secondary"
        } else if band_idx < 9 {
            "primary"
        } else {
            "overflow"
        };
        let mut counts: Vec<u64> = self.mover_counts.values().copied().collect();
        let (top5_share, top1_share) = if self.decisions > 0 && !counts.is_empty() {
            counts.sort_unstable_by(|a, b| b.cmp(a));
            let top5: u64 = counts.iter().take(5).sum();
            let top1 = counts[0];
            (
                top5 as f64 / self.decisions as f64,
                top1 as f64 / self.decisions as f64,
            )
        } else {
            (0.0, 0.0)
        };
        let unique_movers = self.mover_counts.len();
        let coverage_ok = self.replay_verified_games >= 500 && unique_movers >= 50;
        CellInventory {
            month: month.to_string(),
            speed: TARGET_SPEEDS[speed_idx].to_string(),
            rating_band: ALL_BANDS[band_idx].to_string(),
            tier: tier.to_string(),
            observed_min_elo: self.min_elo,
            observed_max_elo: self.max_elo,
            header_games: self.header_games,
            replay_verified_games: self.replay_verified_games,
            total_plies: self.total_plies,
            forced_plies: self.forced_plies,
            decisions: self.decisions,
            unique_movers,
            top5_mover_share: top5_share,
            max_mover_share: top1_share,
            titled_movers: self.titled_movers.len(),
            titled_decisions: self.titled_decisions,
            decisions_missing_post_clk: self.decisions_missing_post_clk,
            decisions_with_prior_clk: self.decisions_with_prior_clk,
            decisions_with_usable_duration: self.decisions_with_usable_duration,
            complete_clock_games: self.complete_clock_games,
            is_sample_estimate: false,
            coverage_screen_ok: coverage_ok,
        }
    }
}

#[derive(Copy, Clone, Default)]
struct SideStats {
    total_plies: u32,
    forced_plies: u32,
    decisions: u32,
    missing_post_clk: u32,
    prior_clk: u32,
    usable_duration: u32,
}

#[derive(Copy, Clone)]
struct MonthKey {
    bytes: [u8; 16],
    len: u8,
}

impl MonthKey {
    fn from_slice(s: &[u8]) -> Self {
        let mut bytes = [0u8; 16];
        let len = s.len().min(16);
        bytes[..len].copy_from_slice(&s[..len]);
        Self {
            bytes,
            len: len as u8,
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

struct EligibleHdr {
    game_id_hash: u128,
    speed_idx: u8,
    base_seconds: i64,
    increment_seconds: i64,
    month: MonthKey,
    white_elo: i32,
    black_elo: i32,
    white_titled: bool,
    black_titled: bool,
    white_band_idx: u8,
    black_band_idx: u8,
    w_name_off: u32,
    w_name_len: u16,
    b_name_off: u32,
    b_name_len: u16,
}

enum GameOutcome {
    Rejected(Excl),
    Malformed {
        game_id_hash: u128,
        month: MonthKey,
        speed_idx: u8,
        white_band_idx: u8,
        black_band_idx: u8,
    },
    Verified {
        hdr: EligibleHdr,
        record_fp: u128,
        has_complete_game_clocks: bool,
        white_stats: SideStats,
        black_stats: SideStats,
    },
}

struct ChunkOutput {
    chunk_idx: u64,
    outcomes: Vec<GameOutcome>,
    name_arena: Vec<u8>,
}

#[inline]
fn hash_u128(bytes: &[u8]) -> u128 {
    let digest = Sha256::digest(bytes);
    let mut arr = [0u8; 16];
    arr.copy_from_slice(&digest[..16]);
    u128::from_le_bytes(arr)
}

#[derive(Default)]
struct WorkerScratch {
    ev_buf: Vec<u8>,
    w_buf: Vec<u8>,
    b_buf: Vec<u8>,
    res_buf: Vec<u8>,
    fp_buf: Vec<u8>,
    tokens: Vec<(u32, u32, Option<f64>)>,
    clks: Vec<Option<f64>>,
}

fn push_name_to_arena(arena: &mut Vec<u8>, name: &[u8]) -> (u32, u16) {
    let off = arena.len() as u32;
    let len = name.len().min(u16::MAX as usize) as u16;
    arena.extend_from_slice(&name[..len as usize]);
    (off, len)
}

fn screen_headers_into(
    h: &RawHeaders<'_>,
    default_month: &[u8],
    scratch: &mut WorkerScratch,
    name_arena: &mut Vec<u8>,
) -> Result<EligibleHdr, Excl> {
    let variant = trim_ascii_ws(h.variant.unwrap_or(b"Standard"));
    if !variant.eq_ignore_ascii_case(b"Standard") {
        return Err(Excl::NonStandardVariant);
    }
    let setup = trim_ascii_ws(h.setup);
    let fen = trim_ascii_ws(h.fen);
    if setup == b"1" || (!fen.is_empty() && fen != STANDARD_START_FEN) {
        return Err(Excl::NonStandardStartpos);
    }

    let ev = unescape_header_val(h.event, &mut scratch.ev_buf);
    if !contains_ascii_word_ci(&ev, b"rated")
        || contains_ascii_word_ci(&ev, b"casual")
        || contains_ascii_word_ci(&ev, b"unrated")
    {
        return Err(Excl::Unrated);
    }

    let ev_speed = classify_event_speed_ci(&ev);
    let tc_raw = trim_ascii_ws(h.tc);
    if tc_raw == b"-" || ev_speed == Some(5) {
        return Err(Excl::NonTargetSpeedCorrespondence);
    }
    let (base_sec, inc_sec) = parse_tc_bytes(tc_raw).ok_or(Excl::UnknownSpeed)?;
    let tc_speed = classify_speed_tc(base_sec, inc_sec);
    if let Some(es) = ev_speed {
        if es != tc_speed {
            return Err(Excl::SpeedMismatch);
        }
    }
    let speed_idx = match tc_speed {
        3 => return Err(Excl::NonTargetSpeedUltrabullet),
        4 => return Err(Excl::NonTargetSpeedBullet),
        0..=2 => tc_speed as u8,
        _ => return Err(Excl::UnknownSpeed),
    };

    let w_title = trim_ascii_ws(h.white_title);
    let b_title = trim_ascii_ws(h.black_title);
    if w_title.eq_ignore_ascii_case(b"BOT") || b_title.eq_ignore_ascii_case(b"BOT") {
        return Err(Excl::KnownBot);
    }

    let w_unesc = unescape_header_val(h.white, &mut scratch.w_buf);
    let b_unesc = unescape_header_val(h.black, &mut scratch.b_buf);
    let white = trim_ascii_ws(&w_unesc);
    let black = trim_ascii_ws(&b_unesc);
    if white.is_empty()
        || white == b"?"
        || white == b"Anonymous"
        || black.is_empty()
        || black == b"?"
        || black == b"Anonymous"
    {
        return Err(Excl::MissingPlayer);
    }

    let white_elo = parse_elo_bytes(h.white_elo).ok_or(Excl::MissingRating)?;
    let black_elo = parse_elo_bytes(h.black_elo).ok_or(Excl::MissingRating)?;

    let g_hdr = trim_ascii_ws(h.game_id);
    let game_id_bytes: &[u8] = if !g_hdr.is_empty() && g_hdr != b"?" {
        g_hdr
    } else {
        let mut s = trim_ascii_ws(h.site);
        while let Some(stripped) = s.strip_suffix(b"/") {
            s = stripped;
        }
        if s.is_empty() || s == b"?" {
            return Err(Excl::MissingGameId);
        }
        let tail = match s.iter().rposition(|&b| b == b'/') {
            Some(pos) => trim_ascii_ws(&s[pos + 1..]),
            None => s,
        };
        if tail.is_empty() || tail == b"?" {
            return Err(Excl::MissingGameId);
        }
        tail
    };

    let utc_date = trim_ascii_ws(h.utc_date);
    let date_chosen = if !utc_date.is_empty() {
        utc_date
    } else {
        trim_ascii_ws(h.date)
    };
    let utc_time = trim_ascii_ws(h.utc_time);
    if !is_valid_utc_date_bytes(date_chosen, utc_time) {
        return Err(Excl::MissingOrInvalidDate);
    }

    let month = if date_chosen.len() >= 7 {
        let mut mb = [0u8; 16];
        mb[..7].copy_from_slice(&date_chosen[..7]);
        for b in &mut mb[..7] {
            if *b == b'.' {
                *b = b'-';
            }
        }
        MonthKey { bytes: mb, len: 7 }
    } else {
        MonthKey::from_slice(default_month)
    };

    let w_titled = is_titled_bytes(w_title);
    let b_titled = is_titled_bytes(b_title);
    let gid_hash = hash_u128(game_id_bytes);

    let (w_name_off, w_name_len) = push_name_to_arena(name_arena, white);
    let (b_name_off, b_name_len) = push_name_to_arena(name_arena, black);

    // Pre-populate fingerprint prefix buffer: White|Black|WhiteElo|BlackElo|TC|Date|Time|Result|
    let res_unesc = unescape_header_val(h.result, &mut scratch.res_buf);
    let raw_result = trim_ascii_ws(&res_unesc);
    scratch.fp_buf.clear();
    scratch.fp_buf.extend_from_slice(white);
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(black);
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(trim_ascii_ws(h.white_elo));
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(trim_ascii_ws(h.black_elo));
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(tc_raw);
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(date_chosen);
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(utc_time);
    scratch.fp_buf.push(b'|');
    scratch.fp_buf.extend_from_slice(raw_result);
    scratch.fp_buf.push(b'|');

    Ok(EligibleHdr {
        game_id_hash: gid_hash,
        speed_idx,
        base_seconds: base_sec,
        increment_seconds: inc_sec,
        month,
        white_elo,
        black_elo,
        white_titled: w_titled,
        black_titled: b_titled,
        white_band_idx: classify_band_idx(white_elo) as u8,
        black_band_idx: classify_band_idx(black_elo) as u8,
        w_name_off,
        w_name_len,
        b_name_off,
        b_name_len,
    })
}

fn tokenize_mainline_bytes(movetext: &[u8], tokens: &mut Vec<(u32, u32, Option<f64>)>) -> bool {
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
        // Only skip empty token after stripping '!' and '?'
        if tok.iter().any(|&b| b != b'!' && b != b'?') {
            tokens.push((tok_start as u32, i as u32, None));
        }
    }

    !tokens.is_empty()
}

#[inline]
fn normalize_san_token<'a>(raw: &'a [u8], stack_buf: &'a mut [u8; 32]) -> Option<&'a [u8]> {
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
fn is_forced_position(pos: &Chess) -> bool {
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

fn replay_game_bytes(
    hdr: &EligibleHdr,
    movetext: &[u8],
    include_forced: bool,
    scratch: &mut WorkerScratch,
) -> Option<(u128, bool, SideStats, SideStats)> {
    if !tokenize_mainline_bytes(movetext, &mut scratch.tokens) {
        return None;
    }

    let mut pos = Chess::default();
    scratch.clks.clear();
    let mut all_clk = true;
    let mut w_stats = SideStats::default();
    let mut b_stats = SideStats::default();
    let mut san_stack = [0u8; 32];

    let n_tokens = scratch.tokens.len();
    for ply_idx in 0..n_tokens {
        let (s_off, e_off, clk) = scratch.tokens[ply_idx];
        let raw_tok = &movetext[s_off as usize..e_off as usize];
        let clean_tok = normalize_san_token(raw_tok, &mut san_stack)?;
        let san_plus = SanPlus::from_ascii(clean_tok).ok()?;
        let mv = san_plus.san.to_move(&pos).ok()?;
        let is_forced = is_forced_position(&pos);
        let is_white = (ply_idx & 1) == 0;
        let canonical = SanPlus::from_move_and_play_unchecked(&mut pos, mv);

        if ply_idx > 0 {
            scratch.fp_buf.push(b' ');
        }
        canonical.append_ascii_to(&mut scratch.fp_buf);

        if clk.is_none() {
            all_clk = false;
        }
        scratch.clks.push(clk);

        let stats = if is_white { &mut w_stats } else { &mut b_stats };
        stats.total_plies += 1;
        if is_forced {
            stats.forced_plies += 1;
            if !include_forced {
                continue;
            }
        }

        stats.decisions += 1;
        if clk.is_none() {
            stats.missing_post_clk += 1;
        }
        if ply_idx >= 2 {
            let prior_clk = scratch.clks[ply_idx - 2];
            if prior_clk.is_some() {
                stats.prior_clk += 1;
            }
            if let (Some(prior), Some(post)) = (prior_clk, clk) {
                let inc_ok = if hdr.increment_seconds > 0 {
                    let move1_clk = if is_white {
                        scratch.clks[0]
                    } else {
                        scratch.clks.get(1).copied().flatten()
                    };
                    move1_clk.is_some_and(|m1| (m1 - hdr.base_seconds as f64).abs() <= 1e-6)
                } else {
                    true
                };
                if inc_ok && (prior + hdr.increment_seconds as f64 - post) >= -1e-6 {
                    stats.usable_duration += 1;
                }
            }
        }
    }

    let record_fp = hash_u128(&scratch.fp_buf);
    Some((record_fp, all_clk, w_stats, b_stats))
}

fn process_chunk(
    chunk_idx: u64,
    chunk: &[u8],
    default_month: &[u8],
    include_forced: bool,
    scratch: &mut WorkerScratch,
) -> ChunkOutput {
    let mut outcomes: Vec<GameOutcome> = Vec::with_capacity(1024);
    let mut name_arena: Vec<u8> = Vec::with_capacity(32 * 1024);

    let mut headers = RawHeaders::default();
    let mut has_headers = false;
    let mut in_movetext = false;
    let mut brace_depth: usize = 0;
    let mut movetext_start: usize = 0;
    let mut movetext_end: usize = 0;

    let mut emit_game = |headers: &mut RawHeaders<'_>,
                         has_headers: &mut bool,
                         movetext_slice: &[u8]| {
        if !*has_headers && movetext_slice.is_empty() {
            return;
        }
        match screen_headers_into(headers, default_month, scratch, &mut name_arena) {
            Err(excl) => outcomes.push(GameOutcome::Rejected(excl)),
            Ok(hdr) => match replay_game_bytes(&hdr, movetext_slice, include_forced, scratch) {
                None => outcomes.push(GameOutcome::Malformed {
                    game_id_hash: hdr.game_id_hash,
                    month: hdr.month,
                    speed_idx: hdr.speed_idx,
                    white_band_idx: hdr.white_band_idx,
                    black_band_idx: hdr.black_band_idx,
                }),
                Some((record_fp, all_clk, white_stats, black_stats)) => {
                    outcomes.push(GameOutcome::Verified {
                        hdr,
                        record_fp,
                        has_complete_game_clocks: all_clk,
                        white_stats,
                        black_stats,
                    });
                }
            },
        }
        headers.reset();
        *has_headers = false;
    };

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
                emit_game(&mut headers, &mut has_headers, mt);
                in_movetext = false;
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
                    emit_game(&mut headers, &mut has_headers, mt);
                    in_movetext = false;
                    movetext_start = 0;
                    movetext_end = 0;
                }
                headers.set(k, v);
                has_headers = true;
                continue;
            }
        }

        if !in_movetext {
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
        emit_game(&mut headers, &mut has_headers, mt);
    }

    ChunkOutput {
        chunk_idx,
        outcomes,
        name_arena,
    }
}

fn open_reader(path: &Path) -> std::io::Result<Box<dyn Read + Send>> {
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

fn decompress_raw_blocks(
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

fn split_raw_blocks_into_chunks(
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

struct MonthTable {
    entries: Vec<(MonthKey, String, Vec<CellAcc>)>,
}

impl MonthTable {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn get_cell_mut(&mut self, month: MonthKey, speed_idx: usize, band_idx: usize) -> &mut CellAcc {
        let mb = month.as_bytes();
        let m_idx = match self.entries.iter().position(|(k, _, _)| k.as_bytes() == mb) {
            Some(i) => i,
            None => {
                let s = String::from_utf8_lossy(mb).into_owned();
                let mut cells = Vec::with_capacity(30);
                cells.resize_with(30, CellAcc::default);
                self.entries.push((month, s, cells));
                self.entries.len() - 1
            }
        };
        let cell = &mut self.entries[m_idx].2[speed_idx * 10 + band_idx];
        cell.seen = true;
        cell
    }
}

pub fn run_inventory_cmd(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: mira_fast inventory <pgn_path> [--json-out PATH] [--sha256 HEX] [--default-month YYYY-MM] [--include-forced]");
        std::process::exit(2);
    }

    let pgn_path = Path::new(&args[0]);
    let mut json_out: Option<String> = None;
    let mut source_sha256: Option<String> = None;
    let mut default_month = "unknown".to_string();
    let mut include_forced = false;

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--json-out" if idx + 1 < args.len() => {
                json_out = Some(args[idx + 1].clone());
                idx += 2;
            }
            "--sha256" if idx + 1 < args.len() => {
                source_sha256 = Some(args[idx + 1].clone());
                idx += 2;
            }
            "--default-month" if idx + 1 < args.len() => {
                default_month = args[idx + 1].clone();
                idx += 2;
            }
            "--include-forced" => {
                include_forced = true;
                idx += 1;
            }
            other => {
                eprintln!("Unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    let t_start = Instant::now();
    let input_bytes = std::fs::metadata(pgn_path).map(|m| m.len()).unwrap_or(0);
    let stream = open_reader(pgn_path).expect("Failed to open input PGN archive");

    let hw_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let default_workers = hw_threads.saturating_sub(2).max(2);
    let n_workers = std::env::var("MIRA_WORKERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&w| w >= 1)
        .unwrap_or(default_workers);

    let (raw_tx, raw_rx) = mpsc::sync_channel::<Vec<u8>>(8);
    let (chunk_tx, chunk_rx) = mpsc::sync_channel::<(u64, Vec<u8>)>(n_workers * 2);
    let (out_tx, out_rx) = mpsc::sync_channel::<ChunkOutput>(n_workers * 2);
    let shared_rx = Arc::new(Mutex::new(chunk_rx));

    let mut excl_counts = [0u64; 16];
    let mut seen_game_ids: FxHashSet<u128> = FxHashSet::default();
    let mut seen_fps: FxHashSet<u128> = FxHashSet::default();
    let mut player_intern: FxHashMap<Box<[u8]>, u32> = FxHashMap::default();
    let mut months = MonthTable::new();

    let mut total_records: u64 = 0;
    let mut header_eligible: u64 = 0;
    let mut replay_verified: u64 = 0;
    let mut next_log_records: u64 = 1_000_000;
    let mut decompressed_bytes: u64 = 0;
    let mut reader_read_secs: f64 = 0.0;
    let mut reader_scan_secs: f64 = 0.0;
    let mut worker_cpu_secs: f64 = 0.0;

    std::thread::scope(|s| {
        let reader_handle = s.spawn(move || decompress_raw_blocks(stream, raw_tx));
        let splitter_handle = s.spawn(move || split_raw_blocks_into_chunks(raw_rx, chunk_tx));

        let default_month_bytes = default_month.as_bytes();
        let mut worker_handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let rx = Arc::clone(&shared_rx);
            let tx = out_tx.clone();
            worker_handles.push(s.spawn(move || {
                let mut scratch = WorkerScratch::default();
                let mut w_busy = 0.0f64;
                loop {
                    let msg = {
                        let guard = rx.lock().unwrap();
                        guard.recv()
                    };
                    let Ok((chunk_idx, chunk)) = msg else {
                        break;
                    };
                    let tw0 = Instant::now();
                    let res = process_chunk(
                        chunk_idx,
                        &chunk,
                        default_month_bytes,
                        include_forced,
                        &mut scratch,
                    );
                    w_busy += tw0.elapsed().as_secs_f64();
                    if tx.send(res).is_err() {
                        break;
                    }
                }
                w_busy
            }));
        }
        drop(out_tx);

        let mut pending: BTreeMap<u64, ChunkOutput> = BTreeMap::new();
        let mut next_chunk_idx: u64 = 0;

        let apply_side = |acc: &mut CellAcc,
                          mover_id: u32,
                          is_titled: bool,
                          st: SideStats| {
            acc.total_plies += st.total_plies as u64;
            acc.forced_plies += st.forced_plies as u64;
            acc.decisions += st.decisions as u64;
            if st.decisions > 0 {
                *acc.mover_counts.entry(mover_id).or_insert(0) += st.decisions as u64;
                if is_titled {
                    acc.titled_movers.insert(mover_id);
                    acc.titled_decisions += st.decisions as u64;
                }
            }
            acc.decisions_missing_post_clk += st.missing_post_clk as u64;
            acc.decisions_with_prior_clk += st.prior_clk as u64;
            acc.decisions_with_usable_duration += st.usable_duration as u64;
        };

        let mut merge_chunk = |chunk_out: ChunkOutput| {
            let arena = &chunk_out.name_arena;
            for outcome in chunk_out.outcomes {
                total_records += 1;
                match outcome {
                    GameOutcome::Rejected(excl) => {
                        excl_counts[excl as usize] += 1;
                    }
                    GameOutcome::Malformed {
                        game_id_hash,
                        month,
                        speed_idx,
                        white_band_idx,
                        black_band_idx,
                    } => {
                        if seen_game_ids.contains(&game_id_hash) {
                            excl_counts[Excl::DuplicateGameId as usize] += 1;
                            continue;
                        }
                        header_eligible += 1;
                        months
                            .get_cell_mut(month, speed_idx as usize, white_band_idx as usize)
                            .header_games += 1;
                        if black_band_idx != white_band_idx {
                            months
                                .get_cell_mut(month, speed_idx as usize, black_band_idx as usize)
                                .header_games += 1;
                        }
                        excl_counts[Excl::MalformedOrIllegalMovetext as usize] += 1;
                    }
                    GameOutcome::Verified {
                        hdr,
                        record_fp,
                        has_complete_game_clocks,
                        white_stats,
                        black_stats,
                    } => {
                        if seen_game_ids.contains(&hdr.game_id_hash) {
                            excl_counts[Excl::DuplicateGameId as usize] += 1;
                            continue;
                        }
                        header_eligible += 1;
                        let s_idx = hdr.speed_idx as usize;
                        let wb_idx = hdr.white_band_idx as usize;
                        let bb_idx = hdr.black_band_idx as usize;
                        months.get_cell_mut(hdr.month, s_idx, wb_idx).header_games += 1;
                        if bb_idx != wb_idx {
                            months.get_cell_mut(hdr.month, s_idx, bb_idx).header_games += 1;
                        }

                        if seen_fps.contains(&record_fp) {
                            excl_counts[Excl::DuplicateRecord as usize] += 1;
                            continue;
                        }

                        seen_game_ids.insert(hdr.game_id_hash);
                        seen_fps.insert(record_fp);
                        replay_verified += 1;

                        let w_bytes = &arena
                            [hdr.w_name_off as usize..hdr.w_name_off as usize + hdr.w_name_len as usize];
                        let w_id = if let Some(&id) = player_intern.get(w_bytes) {
                            id
                        } else {
                            let id = player_intern.len() as u32;
                            player_intern.insert(w_bytes.to_vec().into_boxed_slice(), id);
                            id
                        };

                        let b_bytes = &arena
                            [hdr.b_name_off as usize..hdr.b_name_off as usize + hdr.b_name_len as usize];
                        let b_id = if let Some(&id) = player_intern.get(b_bytes) {
                            id
                        } else {
                            let id = player_intern.len() as u32;
                            player_intern.insert(b_bytes.to_vec().into_boxed_slice(), id);
                            id
                        };

                        {
                            let c_w = months.get_cell_mut(hdr.month, s_idx, wb_idx);
                            c_w.replay_verified_games += 1;
                            c_w.observe_elo(hdr.white_elo);
                            if has_complete_game_clocks {
                                c_w.complete_clock_games += 1;
                            }
                            apply_side(c_w, w_id, hdr.white_titled, white_stats);
                        }
                        {
                            let c_b = months.get_cell_mut(hdr.month, s_idx, bb_idx);
                            if bb_idx != wb_idx {
                                c_b.replay_verified_games += 1;
                                if has_complete_game_clocks {
                                    c_b.complete_clock_games += 1;
                                }
                            }
                            c_b.observe_elo(hdr.black_elo);
                            apply_side(c_b, b_id, hdr.black_titled, black_stats);
                        }
                    }
                }

                if total_records >= next_log_records {
                    let dt = t_start.elapsed().as_secs_f64();
                    eprintln!(
                        "[mira_fast] processed={}M verified={} rate={:.0} games/s elapsed={:.1}s",
                        total_records / 1_000_000,
                        replay_verified,
                        total_records as f64 / dt,
                        dt
                    );
                    next_log_records += 1_000_000;
                }
            }
        };

        while let Ok(chunk_out) = out_rx.recv() {
            if chunk_out.chunk_idx == next_chunk_idx {
                merge_chunk(chunk_out);
                next_chunk_idx += 1;
                while let Some(ready) = pending.remove(&next_chunk_idx) {
                    merge_chunk(ready);
                    next_chunk_idx += 1;
                }
            } else {
                pending.insert(chunk_out.chunk_idx, chunk_out);
            }
        }
        while let Some(ready) = pending.remove(&next_chunk_idx) {
            merge_chunk(ready);
            next_chunk_idx += 1;
        }

        let (db, r_secs) = reader_handle.join().expect("Reader thread panicked");
        let s_secs = splitter_handle.join().expect("Splitter thread panicked");
        decompressed_bytes = db;
        reader_read_secs = r_secs;
        reader_scan_secs = s_secs;
        for h in worker_handles {
            worker_cpu_secs += h.join().unwrap_or(0.0);
        }
    });

    if std::env::var_os("MIRA_PROFILE").is_some() {
        eprintln!(
            "[mira_fast profile] wall={:.3}s reader_read={:.3}s reader_scan={:.3}s worker_sum={:.3}s (avg_per_worker={:.3}s)",
            t_start.elapsed().as_secs_f64(),
            reader_read_secs,
            reader_scan_secs,
            worker_cpu_secs,
            worker_cpu_secs / n_workers as f64
        );
    }

    let mut exclusions = HashMap::new();
    for (i, &cnt) in excl_counts.iter().enumerate() {
        if cnt > 0 {
            exclusions.insert(EXCL_NAMES[i].to_string(), cnt);
        }
    }

    months.entries.sort_by(|a, b| a.1.cmp(&b.1));
    let mut finalized_cells = Vec::new();
    for (_, month_str, cells_vec) in months.entries {
        for (slot, acc) in cells_vec.into_iter().enumerate() {
            if acc.seen {
                let speed_idx = slot / 10;
                let band_idx = slot % 10;
                finalized_cells.push(acc.finalize(&month_str, speed_idx, band_idx));
            }
        }
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    let report = InventoryReport {
        source_path: pgn_path.to_string_lossy().to_string(),
        source_sha256,
        total_records_read: total_records,
        header_eligible_games: header_eligible,
        replay_verified_games: replay_verified,
        replay_mode: "full".to_string(),
        exclusions,
        cells: finalized_cells,
        telemetry: InventoryTelemetry {
            input_bytes,
            decompressed_bytes,
            retained_bytes: 0,
            peak_disk_bytes: input_bytes,
            peak_ram_bytes: 0,
            elapsed_cpu_seconds: elapsed,
            elapsed_wall_seconds: elapsed,
            parser_backend: "rust-shakmaty".to_string(),
        },
    };

    let json_str = serde_json::to_string_pretty(&report).expect("JSON serialize failed");
    if let Some(out_path) = json_out {
        let p = Path::new(&out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).expect("Failed to create output dir");
            }
        }
        let tmp_path = p.with_extension("json.tmp");
        std::fs::write(&tmp_path, json_str.as_bytes()).expect("Failed to write JSON tmp");
        std::fs::rename(&tmp_path, p).expect("Failed to rename JSON tmp");
    } else {
        println!("{json_str}");
    }
}
