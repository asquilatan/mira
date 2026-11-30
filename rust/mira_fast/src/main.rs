use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use flate2::read::GzDecoder;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use sha2::{Digest, Sha256};
use shakmaty::san::SanPlus;
use shakmaty::{Chess, Color, Position};

const STANDARD_START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const TARGET_SPEEDS: [&str; 3] = ["blitz", "rapid", "classical"];
const ALL_BANDS: [&str; 10] = [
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
const TITLED_CODES: [&str; 10] = ["GM", "IM", "FM", "CM", "NM", "WGM", "WIM", "WFM", "WCM", "LM"];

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

#[derive(Default)]
struct RawGame {
    headers: Vec<(String, String)>,
    movetext: String,
    decompressed_bytes: u64,
}

struct HeaderInfo {
    eligible: bool,
    exclusion_reason: Option<&'static str>,
    game_id_hash: u128,
    speed_idx: usize, // 0=blitz, 1=rapid, 2=classical
    base_seconds: i64,
    increment_seconds: i64,
    month: String,
    white: String,
    black: String,
    white_elo: i32,
    black_elo: i32,
    white_titled: bool,
    black_titled: bool,
    white_band_idx: usize,
    black_band_idx: usize,
    raw_tc: String,
    raw_welo: String,
    raw_belo: String,
    raw_date: String,
    raw_time: String,
    raw_result: String,
}

struct PlyStat {
    is_white: bool,
    is_forced: bool,
    missing_post_clk: bool,
    has_prior_clk: bool,
    usable_duration: bool,
}

struct WorkerGameResult {
    header: HeaderInfo,
    decompressed_bytes: u64,
    replay_ok: bool,
    record_fp: u128,
    has_complete_game_clocks: bool,
    plies: Vec<PlyStat>,
}

struct CellAcc {
    month: String,
    speed_idx: usize,
    band_idx: usize,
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

impl CellAcc {
    fn new(month: String, speed_idx: usize, band_idx: usize) -> Self {
        Self {
            month,
            speed_idx,
            band_idx,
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

    fn observe_elo(&mut self, elo: i32) {
        self.min_elo = Some(self.min_elo.map_or(elo, |m| m.min(elo)));
        self.max_elo = Some(self.max_elo.map_or(elo, |m| m.max(elo)));
    }

    fn finalize(self) -> CellInventory {
        let tier = if self.band_idx < 4 {
            "secondary"
        } else if self.band_idx < 9 {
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
            month: self.month,
            speed: TARGET_SPEEDS[self.speed_idx].to_string(),
            rating_band: ALL_BANDS[self.band_idx].to_string(),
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

#[inline]
fn hash_u128(bytes: &[u8]) -> u128 {
    let digest = Sha256::digest(bytes);
    let mut arr = [0u8; 16];
    arr.copy_from_slice(&digest[..16]);
    u128::from_le_bytes(arr)
}

fn classify_band_idx(elo: i32) -> usize {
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

fn parse_elo_str(raw: &str) -> Option<i32> {
    let mut s = raw.trim();
    if s.is_empty() || s == "?" {
        return None;
    }
    if let Some(stripped) = s.strip_suffix('?') {
        s = stripped.trim();
    }
    let val: i32 = s.parse().ok()?;
    if val <= 0 { None } else { Some(val) }
}

fn parse_tc(raw: &str) -> Option<(i64, i64)> {
    let s = raw.trim();
    let plus = s.find('+')?;
    let base: i64 = s[..plus].trim().parse().ok()?;
    let inc: i64 = s[plus + 1..].trim().parse().ok()?;
    if base < 0 || inc < 0 { None } else { Some((base, inc)) }
}

fn classify_speed_tc(base: i64, inc: i64) -> &'static str {
    let est = base + 40 * inc;
    if est < 30 {
        "ultrabullet"
    } else if est < 180 {
        "bullet"
    } else if est < 480 {
        "blitz"
    } else if est < 1500 {
        "rapid"
    } else {
        "classical"
    }
}

fn contains_ascii_word(haystack_lower: &str, word: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let w = word.as_bytes();
    if w.len() > bytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack_lower[start..].find(word) {
        let idx = start + pos;
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_idx = idx + w.len();
        let right_ok = right_idx == bytes.len() || !bytes[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn classify_event_speed(ev_lower: &str) -> Option<&'static str> {
    for pat in ["ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"] {
        if ev_lower.contains(pat) {
            return Some(pat);
        }
    }
    None
}

fn is_valid_utc_date(date: &str, time: &str) -> bool {
    let d = date.trim();
    if d.len() != 10 || d.contains('?') {
        return false;
    }
    let db = d.as_bytes();
    if db[4] != b'.' || db[7] != b'.' {
        return false;
    }
    let y: i32 = match d[0..4].parse() { Ok(v) => v, Err(_) => return false };
    let m: u32 = match d[5..7].parse() { Ok(v) => v, Err(_) => return false };
    let day: u32 = match d[8..10].parse() { Ok(v) => v, Err(_) => return false };
    if !(1900..=2100).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return false;
    }
    let t = if time.trim().is_empty() || time.contains('?') {
        "00:00:00"
    } else {
        time.trim()
    };
    let tb = t.as_bytes();
    if tb.len() != 8 || tb[2] != b':' || tb[5] != b':' {
        return false;
    }
    let hh: u32 = match t[0..2].parse() { Ok(v) => v, Err(_) => return false };
    let mm: u32 = match t[3..5].parse() { Ok(v) => v, Err(_) => return false };
    let ss: u32 = match t[6..8].parse() { Ok(v) => v, Err(_) => return false };
    hh < 24 && mm < 60 && ss < 60
}

fn parse_clk_seconds(comment: &str) -> Option<f64> {
    let idx = comment.find("[%clk ")?;
    let rest = comment[idx + 6..].trim_start();
    let end = rest.find(|c: char| c.is_whitespace() || c == ']').unwrap_or(rest.len());
    let tok = &rest[..end];
    let mut parts = tok.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let s: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || m >= 60.0 || s >= 60.0 {
        return None;
    }
    Some(h * 3600.0 + m * 60.0 + s)
}

fn screen_headers(headers: &[(String, String)], default_month: &str) -> HeaderInfo {
    let mut event = "";
    let mut site = "";
    let mut game_id_hdr = "";
    let mut white = "";
    let mut black = "";
    let mut w_title = "";
    let mut b_title = "";
    let mut w_elo_raw = "";
    let mut b_elo_raw = "";
    let mut variant = "Standard";
    let mut setup = "";
    let mut fen = "";
    let mut tc_raw = "";
    let mut utc_date = "";
    let mut date_hdr = "";
    let mut utc_time = "";
    let mut result = "";

    for (k, v) in headers {
        match k.as_str() {
            "Event" => event = v.as_str(),
            "Site" => site = v.as_str(),
            "GameId" => game_id_hdr = v.as_str(),
            "White" => white = v.trim(),
            "Black" => black = v.trim(),
            "WhiteTitle" => w_title = v.trim(),
            "BlackTitle" => b_title = v.trim(),
            "WhiteElo" => w_elo_raw = v.as_str(),
            "BlackElo" => b_elo_raw = v.as_str(),
            "Variant" => variant = v.trim(),
            "SetUp" => setup = v.trim(),
            "FEN" => fen = v.trim(),
            "TimeControl" => tc_raw = v.trim(),
            "UTCDate" => utc_date = v.trim(),
            "Date" => date_hdr = v.trim(),
            "UTCTime" => utc_time = v.trim(),
            "Result" => result = v.trim(),
            _ => {}
        }
    }

    let make_reject = |reason: &'static str| HeaderInfo {
        eligible: false,
        exclusion_reason: Some(reason),
        game_id_hash: 0,
        speed_idx: 0,
        base_seconds: 0,
        increment_seconds: 0,
        month: String::new(),
        white: String::new(),
        black: String::new(),
        white_elo: 0,
        black_elo: 0,
        white_titled: false,
        black_titled: false,
        white_band_idx: 0,
        black_band_idx: 0,
        raw_tc: String::new(),
        raw_welo: String::new(),
        raw_belo: String::new(),
        raw_date: String::new(),
        raw_time: String::new(),
        raw_result: String::new(),
    };

    if !variant.eq_ignore_ascii_case("Standard") {
        return make_reject("non_standard_variant");
    }
    if setup == "1" || (!fen.is_empty() && fen != STANDARD_START_FEN) {
        return make_reject("non_standard_startpos");
    }

    let ev_lower = event.to_ascii_lowercase();
    if !contains_ascii_word(&ev_lower, "rated")
        || contains_ascii_word(&ev_lower, "casual")
        || contains_ascii_word(&ev_lower, "unrated")
    {
        return make_reject("unrated");
    }

    let ev_speed = classify_event_speed(&ev_lower);
    if tc_raw == "-" || ev_speed == Some("correspondence") {
        return make_reject("non_target_speed_correspondence");
    }
    let (base_sec, inc_sec) = match parse_tc(tc_raw) {
        Some(v) => v,
        None => return make_reject("unknown_speed"),
    };
    let tc_speed = classify_speed_tc(base_sec, inc_sec);
    if let Some(es) = ev_speed {
        if es != tc_speed {
            return make_reject("speed_mismatch");
        }
    }
    let speed_idx = match tc_speed {
        "ultrabullet" => return make_reject("non_target_speed_ultrabullet"),
        "bullet" => return make_reject("non_target_speed_bullet"),
        "blitz" => 0,
        "rapid" => 1,
        "classical" => 2,
        _ => return make_reject("unknown_speed"),
    };

    if w_title.eq_ignore_ascii_case("BOT") || b_title.eq_ignore_ascii_case("BOT") {
        return make_reject("known_bot");
    }
    if white.is_empty()
        || white == "?"
        || white == "Anonymous"
        || black.is_empty()
        || black == "?"
        || black == "Anonymous"
    {
        return make_reject("missing_player");
    }

    let white_elo = match parse_elo_str(w_elo_raw) {
        Some(v) => v,
        None => return make_reject("missing_rating"),
    };
    let black_elo = match parse_elo_str(b_elo_raw) {
        Some(v) => v,
        None => return make_reject("missing_rating"),
    };

    let game_id = {
        let g = game_id_hdr.trim();
        if !g.is_empty() && g != "?" {
            g.to_string()
        } else {
            let s = site.trim().trim_end_matches('/');
            if s.is_empty() || s == "?" {
                return make_reject("missing_game_id");
            }
            let tail = s.rsplit('/').next().unwrap_or("").trim();
            if tail.is_empty() || tail == "?" {
                return make_reject("missing_game_id");
            }
            tail.to_string()
        }
    };

    let date_chosen = if !utc_date.is_empty() { utc_date } else { date_hdr };
    if !is_valid_utc_date(date_chosen, utc_time) {
        return make_reject("missing_or_invalid_date");
    }
    let month = if date_chosen.len() >= 7 {
        date_chosen[..7].replace('.', "-")
    } else {
        default_month.to_string()
    };

    let w_titled = TITLED_CODES.iter().any(|t| w_title.eq_ignore_ascii_case(t));
    let b_titled = TITLED_CODES.iter().any(|t| b_title.eq_ignore_ascii_case(t));
    let gid_hash = hash_u128(game_id.as_bytes());

    HeaderInfo {
        eligible: true,
        exclusion_reason: None,
        game_id_hash: gid_hash,
        speed_idx,
        base_seconds: base_sec,
        increment_seconds: inc_sec,
        month,
        white: white.to_string(),
        black: black.to_string(),
        white_elo,
        black_elo,
        white_titled: w_titled,
        black_titled: b_titled,
        white_band_idx: classify_band_idx(white_elo),
        black_band_idx: classify_band_idx(black_elo),
        raw_tc: tc_raw.to_string(),
        raw_welo: w_elo_raw.trim().to_string(),
        raw_belo: b_elo_raw.trim().to_string(),
        raw_date: date_chosen.to_string(),
        raw_time: utc_time.to_string(),
        raw_result: result.to_string(),
    }
}

fn tokenize_mainline(movetext: &str) -> Option<(Vec<(String, Option<f64>)>, &'static str)> {
    let bytes = movetext.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut raw_moves: Vec<(String, Option<f64>)> = Vec::with_capacity(64);
    let mut result_tok: &'static str = "*";

    while i < n {
        let ch = bytes[i];
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if ch == b'{' {
            let rel_end = movetext[i + 1..].find('}')?;
            let end = i + 1 + rel_end;
            let comment = &movetext[i + 1..end];
            if let Some(clk) = parse_clk_seconds(comment) {
                if let Some(last) = raw_moves.last_mut() {
                    if last.1.is_none() {
                        last.1 = Some(clk);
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
                let c = bytes[i];
                if c == b'{' {
                    let rel_end = movetext[i + 1..].find('}')?;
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
                return None;
            }
            continue;
        }
        if ch == b';' {
            match movetext[i + 1..].find('\n') {
                Some(rel) => i = i + 1 + rel + 1,
                None => i = n,
            }
            continue;
        }

        let start = i;
        while i < n && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'{' | b'}' | b'(' | b')') {
            i += 1;
        }
        let mut tok = &movetext[start..i];
        if tok.is_empty() {
            i += 1;
            continue;
        }
        match tok {
            "1-0" => { result_tok = "1-0"; break; }
            "0-1" => { result_tok = "0-1"; break; }
            "1/2-1/2" => { result_tok = "1/2-1/2"; break; }
            "*" => { result_tok = "*"; break; }
            _ => {}
        }
        if tok.starts_with('$') {
            continue;
        }
        // Check pure move number like "1." or "12..."
        if tok.ends_with('.') && tok.trim_end_matches('.').bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        // Check attached move number like "1.e4" or "1...e5"
        if tok.as_bytes()[0].is_ascii_digit() {
            if let Some(dot) = tok.rfind('.') {
                if tok[..dot].bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                    tok = &tok[dot + 1..];
                    if tok.is_empty() {
                        continue;
                    }
                }
            }
        }
        match tok {
            "1-0" => { result_tok = "1-0"; break; }
            "0-1" => { result_tok = "0-1"; break; }
            "1/2-1/2" => { result_tok = "1/2-1/2"; break; }
            "*" => { result_tok = "*"; break; }
            _ => {}
        }
        let cleaned: String = tok.chars().filter(|&c| c != '!' && c != '?').collect();
        if !cleaned.is_empty() {
            raw_moves.push((cleaned, None));
        }
    }
    if raw_moves.is_empty() { None } else { Some((raw_moves, result_tok)) }
}

fn process_game(raw: RawGame, default_month: &str, include_forced: bool) -> WorkerGameResult {
    let header = screen_headers(&raw.headers, default_month);
    if !header.eligible {
        return WorkerGameResult {
            header,
            decompressed_bytes: raw.decompressed_bytes,
            replay_ok: false,
            record_fp: 0,
            has_complete_game_clocks: false,
            plies: Vec::new(),
        };
    }

    let (parsed_moves, _res) = match tokenize_mainline(&raw.movetext) {
        Some(v) => v,
        None => {
            return WorkerGameResult {
                header,
                decompressed_bytes: raw.decompressed_bytes,
                replay_ok: false,
                record_fp: 0,
                has_complete_game_clocks: false,
                plies: Vec::new(),
            };
        }
    };

    let mut pos = Chess::default();
    let mut plies: Vec<PlyStat> = Vec::with_capacity(parsed_moves.len());
    let mut san_list: Vec<String> = Vec::with_capacity(parsed_moves.len());
    let mut clks: Vec<Option<f64>> = Vec::with_capacity(parsed_moves.len());
    let mut all_clk = true;

    for (san_tok, clk) in &parsed_moves {
        // Normalize "0-0" / "0-0-0" to "O-O" / "O-O-O" if encountered
        let norm_san = if san_tok.starts_with("0-0") {
            san_tok.replacen("0-0-0", "O-O-O", 1).replacen("0-0", "O-O", 1)
        } else {
            san_tok.clone()
        };
        let san_plus = match SanPlus::from_ascii(norm_san.as_bytes()) {
            Ok(s) => s,
            Err(_) => {
                return WorkerGameResult {
                    header,
                    decompressed_bytes: raw.decompressed_bytes,
                    replay_ok: false,
                    record_fp: 0,
                    has_complete_game_clocks: false,
                    plies: Vec::new(),
                };
            }
        };
        let mv = match san_plus.san.to_move(&pos) {
            Ok(m) => m,
            Err(_) => {
                return WorkerGameResult {
                    header,
                    decompressed_bytes: raw.decompressed_bytes,
                    replay_ok: false,
                    record_fp: 0,
                    has_complete_game_clocks: false,
                    plies: Vec::new(),
                };
            }
        };
        let n_legal = pos.legal_moves().len();
        let canonical = SanPlus::from_move(pos.clone(), mv).to_string();
        let is_white = pos.turn() == Color::White;
        pos.play_unchecked(mv);

        if clk.is_none() {
            all_clk = false;
        }
        san_list.push(canonical);
        clks.push(*clk);

        let ply_idx = plies.len();
        let prior_clk = if ply_idx >= 2 { clks[ply_idx - 2] } else { None };
        let move1_clk = if is_white { clks[0] } else if clks.len() > 1 { clks[1] } else { None };

        let usable_dur = if ply_idx < 2 {
            false
        } else if let (Some(prior), Some(post)) = (prior_clk, *clk) {
            let inc_ok = if header.increment_seconds > 0 {
                move1_clk.map_or(false, |m1| (m1 - header.base_seconds as f64).abs() <= 1e-6)
            } else {
                true
            };
            if inc_ok {
                let raw_d = prior + header.increment_seconds as f64 - post;
                raw_d >= -1e-6
            } else {
                false
            }
        } else {
            false
        };

        let is_forced = n_legal < 2;
        if !is_forced || include_forced {
            plies.push(PlyStat {
                is_white,
                is_forced,
                missing_post_clk: clk.is_none(),
                has_prior_clk: ply_idx >= 2 && prior_clk.is_some(),
                usable_duration: usable_dur,
            });
        } else {
            plies.push(PlyStat {
                is_white,
                is_forced: true,
                missing_post_clk: clk.is_none(),
                has_prior_clk: false,
                usable_duration: false,
            });
        }
    }

    // Exact same payload layout as Python compute_record_fingerprint
    let mut fp_payload = String::with_capacity(512);
    fp_payload.push_str(&header.white);
    fp_payload.push('|');
    fp_payload.push_str(&header.black);
    fp_payload.push('|');
    fp_payload.push_str(&header.raw_welo);
    fp_payload.push('|');
    fp_payload.push_str(&header.raw_belo);
    fp_payload.push('|');
    fp_payload.push_str(&header.raw_tc);
    fp_payload.push('|');
    fp_payload.push_str(&header.raw_date);
    fp_payload.push('|');
    fp_payload.push_str(&header.raw_time);
    fp_payload.push('|');
    fp_payload.push_str(&header.raw_result);
    fp_payload.push('|');
    fp_payload.push_str(&san_list.join(" "));
    let record_fp = hash_u128(fp_payload.as_bytes());

    WorkerGameResult {
        header,
        decompressed_bytes: raw.decompressed_bytes,
        replay_ok: true,
        record_fp,
        has_complete_game_clocks: all_clk,
        plies,
    }
}

fn parse_header_line(trimmed: &str) -> Option<(String, String)> {
    let inner = trimmed.strip_prefix('[')?.strip_suffix(']')?;
    let space_idx = inner.find(|c: char| c.is_ascii_whitespace())?;
    let key = &inner[..space_idx];
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let rest = inner[space_idx..].trim_start();
    let val_inner = rest.strip_prefix('"')?.strip_suffix('"')?;
    let val = if val_inner.contains('\\') {
        val_inner.replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        val_inner.to_string()
    };
    Some((key.to_string(), val))
}

fn open_reader(path: &Path) -> std::io::Result<Box<dyn Read>> {
    let f = File::open(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "zst" {
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(4 * 1024 * 1024, f))?;
        Ok(Box::new(dec))
    } else if ext == "gz" {
        let dec = GzDecoder::new(BufReader::with_capacity(4 * 1024 * 1024, f));
        Ok(Box::new(dec))
    } else {
        Ok(Box::new(f))
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 || args[1] != "inventory" {
        eprintln!("Usage: mira_fast inventory <pgn_path> [--json-out PATH] [--sha256 HEX] [--default-month YYYY-MM] [--include-forced]");
        std::process::exit(2);
    }

    let pgn_path = Path::new(&args[2]);
    let mut json_out: Option<String> = None;
    let mut source_sha256: Option<String> = None;
    let mut default_month = "unknown".to_string();
    let mut include_forced = false;

    let mut idx = 3usize;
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
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, stream);

    let mut exclusions: HashMap<String, u64> = HashMap::new();
    let mut seen_game_ids: FxHashSet<u128> = FxHashSet::default();
    let mut seen_fps: FxHashSet<u128> = FxHashSet::default();
    let mut player_intern: FxHashMap<String, u32> = FxHashMap::default();
    let mut cells: HashMap<(String, usize, usize), CellAcc> = HashMap::new();

    let mut total_records: u64 = 0;
    let mut header_eligible: u64 = 0;
    let mut replay_verified: u64 = 0;
    let mut decompressed_bytes: u64 = 0;

    let intern_player = |map: &mut FxHashMap<String, u32>, name: &str| -> u32 {
        if let Some(&id) = map.get(name) {
            return id;
        }
        let next_id = map.len() as u32;
        map.insert(name.to_string(), next_id);
        next_id
    };

    let mut process_batch = |batch: Vec<RawGame>| {
        let results: Vec<WorkerGameResult> = batch
            .into_par_iter()
            .map(|g| process_game(g, &default_month, include_forced))
            .collect();

        for res in results {
            total_records += 1;
            decompressed_bytes += res.decompressed_bytes;
            let hdr = res.header;
            if !hdr.eligible {
                let reason = hdr.exclusion_reason.unwrap_or("unknown");
                *exclusions.entry(reason.to_string()).or_insert(0) += 1;
                continue;
            }
            if seen_game_ids.contains(&hdr.game_id_hash) {
                *exclusions.entry("duplicate_game_id".to_string()).or_insert(0) += 1;
                continue;
            }
            header_eligible += 1;

            {
                let c_w = cells
                    .entry((hdr.month.clone(), hdr.speed_idx, hdr.white_band_idx))
                    .or_insert_with(|| CellAcc::new(hdr.month.clone(), hdr.speed_idx, hdr.white_band_idx));
                c_w.header_games += 1;
            }
            if hdr.black_band_idx != hdr.white_band_idx {
                let c_b = cells
                    .entry((hdr.month.clone(), hdr.speed_idx, hdr.black_band_idx))
                    .or_insert_with(|| CellAcc::new(hdr.month.clone(), hdr.speed_idx, hdr.black_band_idx));
                c_b.header_games += 1;
            }

            if !res.replay_ok {
                *exclusions.entry("malformed_or_illegal_movetext".to_string()).or_insert(0) += 1;
                continue;
            }
            if seen_fps.contains(&res.record_fp) {
                *exclusions.entry("duplicate_record".to_string()).or_insert(0) += 1;
                continue;
            }

            seen_game_ids.insert(hdr.game_id_hash);
            seen_fps.insert(res.record_fp);
            replay_verified += 1;

            let w_id = intern_player(&mut player_intern, &hdr.white);
            let b_id = intern_player(&mut player_intern, &hdr.black);

            {
                let c_w = cells.get_mut(&(hdr.month.clone(), hdr.speed_idx, hdr.white_band_idx)).unwrap();
                c_w.replay_verified_games += 1;
                c_w.observe_elo(hdr.white_elo);
                if res.has_complete_game_clocks {
                    c_w.complete_clock_games += 1;
                }
            }
            {
                let c_b = cells.get_mut(&(hdr.month.clone(), hdr.speed_idx, hdr.black_band_idx)).unwrap();
                if hdr.black_band_idx != hdr.white_band_idx {
                    c_b.replay_verified_games += 1;
                    if res.has_complete_game_clocks {
                        c_b.complete_clock_games += 1;
                    }
                }
                c_b.observe_elo(hdr.black_elo);
            }

            for p in res.plies {
                let (band_idx, mover_id, is_titled) = if p.is_white {
                    (hdr.white_band_idx, w_id, hdr.white_titled)
                } else {
                    (hdr.black_band_idx, b_id, hdr.black_titled)
                };
                let acc = cells.get_mut(&(hdr.month.clone(), hdr.speed_idx, band_idx)).unwrap();
                acc.total_plies += 1;
                if p.is_forced {
                    acc.forced_plies += 1;
                    if !include_forced {
                        continue;
                    }
                }
                acc.decisions += 1;
                *acc.mover_counts.entry(mover_id).or_insert(0) += 1;
                if is_titled {
                    acc.titled_movers.insert(mover_id);
                    acc.titled_decisions += 1;
                }
                if p.missing_post_clk {
                    acc.decisions_missing_post_clk += 1;
                }
                if p.has_prior_clk {
                    acc.decisions_with_prior_clk += 1;
                }
                if p.usable_duration {
                    acc.decisions_with_usable_duration += 1;
                }
            }
        }

        if total_records % 1_000_000 < 4096 && total_records >= 1_000_000 {
            let dt = t_start.elapsed().as_secs_f64();
            eprintln!(
                "[mira_fast] processed={}M verified={} rate={:.0} games/s elapsed={:.1}s",
                total_records / 1_000_000,
                replay_verified,
                total_records as f64 / dt,
                dt
            );
        }
    };

    // Sequential game splitter feeding batches of 4096 games to Rayon
    let mut batch: Vec<RawGame> = Vec::with_capacity(4096);
    let mut cur = RawGame::default();
    let mut in_movetext = false;
    let mut brace_depth: usize = 0;
    let mut line_buf = String::with_capacity(2048);

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf).expect("I/O error reading PGN");
        if n == 0 {
            break;
        }
        let line = line_buf.trim_end_matches(&['\r', '\n'][..]);
        let stripped = line.trim();

        if stripped.is_empty() {
            if in_movetext && brace_depth == 0 {
                if !cur.headers.is_empty() || !cur.movetext.is_empty() {
                    batch.push(std::mem::take(&mut cur));
                    if batch.len() >= 4096 {
                        process_batch(std::mem::take(&mut batch));
                        batch.reserve(4096);
                    }
                }
                in_movetext = false;
            } else if in_movetext && brace_depth > 0 {
                cur.movetext.push_str(line);
                cur.movetext.push('\n');
                cur.decompressed_bytes += line.len() as u64;
            }
            continue;
        }

        if brace_depth == 0 && stripped.starts_with('[') {
            if let Some((k, v)) = parse_header_line(stripped) {
                if in_movetext {
                    batch.push(std::mem::take(&mut cur));
                    if batch.len() >= 4096 {
                        process_batch(std::mem::take(&mut batch));
                        batch.reserve(4096);
                    }
                    in_movetext = false;
                }
                cur.decompressed_bytes += (k.len() + v.len() + 6) as u64;
                cur.headers.push((k, v));
                continue;
            }
        }

        in_movetext = true;
        if !cur.movetext.is_empty() {
            cur.movetext.push('\n');
        }
        cur.movetext.push_str(line);
        cur.decompressed_bytes += line.len() as u64;
        for b in line.bytes() {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' && brace_depth > 0 {
                brace_depth -= 1;
            }
        }
    }

    if !cur.headers.is_empty() || !cur.movetext.is_empty() {
        batch.push(cur);
    }
    if !batch.is_empty() {
        process_batch(batch);
    }

    let mut cell_vec: Vec<(String, usize, usize, CellAcc)> = cells
        .into_iter()
        .map(|((m, s, b), acc)| (m, s, b, acc))
        .collect();
    cell_vec.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let finalized_cells: Vec<CellInventory> = cell_vec.into_iter().map(|(_, _, _, acc)| acc.finalize()).collect();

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
