use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use sha2::{Digest, Sha256};
use shakmaty::san::SanPlus;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingSide, Chess, Color, EnPassantMode, File as ChessFile, Move, Position, Role, Square};

use crate::pgn::{
    classify_band_idx, classify_event_speed_ci, classify_speed_tc, contains_ascii_word_ci,
    decompress_raw_blocks, default_worker_count, extract_game_id_bytes, for_each_game_in_chunk,
    hash_u128, is_forced_position, is_valid_utc_date_bytes, normalize_san_token, open_reader,
    parse_elo_with_prov, parse_tc_bytes, split_raw_blocks_into_chunks, tokenize_mainline_bytes,
    trim_ascii_ws, unescape_header_val, RawHeaders, ALL_BANDS, STANDARD_START_FEN,
    TARGET_SPEEDS,
};

#[derive(Copy, Clone, PartialEq, Eq)]
enum SampleMode {
    OnePerGame,
    AllPlies,
}

struct ShardConfig {
    mode: SampleMode,
    seed: u64,
    max_games: Option<usize>,
    max_per_cell: Option<usize>,
    min_ply: usize,
    include_forced: bool,
    exclude_provisional: bool,
    utc_dates: FxHashSet<Vec<u8>>,
    exclude_id_hashes: FxHashSet<u128>,
    shard_size: usize,
    write_meta: bool,
}

struct ScreenRes {
    game_id: String,
    game_id_hash: u128,
    game_key: [u8; 32],
    speed_idx: u8,
    base_seconds: i64,
    increment_seconds: i64,
    white: String,
    black: String,
    white_elo: i32,
    black_elo: i32,
    white_band_idx: u8,
    black_band_idx: u8,
    fp_prefix: Vec<u8>,
}

#[derive(Clone)]
struct EncodedDecision {
    decision_id: String,
    game_id: String,
    ply: u32,
    speed_idx: u8,
    band_idx: u8,
    mover: String,
    mover_elo: i32,
    human_uci: String,
    duration_sec: f32,
    duration_ok: u8,
    duration_status: &'static str,
    squares: [u8; 64 * 5],
    context: [f32; 29],
    actions: Vec<[u8; 3]>,
    target_action_idx: i32,
}

#[derive(Clone)]
struct HeapCandidate {
    game_key: [u8; 32],
    game_id_hash: u128,
    raw_bytes: Vec<u8>,
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.game_key == other.game_key && self.game_id_hash == other.game_id_hash
    }
}
impl Eq for HeapCandidate {}
impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by game_key so peek() is the largest (worst) key to evict
        self.game_key
            .cmp(&other.game_key)
            .then_with(|| self.game_id_hash.cmp(&other.game_id_hash))
    }
}

#[derive(Default)]
struct ShardScratch {
    ev_buf: Vec<u8>,
    w_buf: Vec<u8>,
    b_buf: Vec<u8>,
    res_buf: Vec<u8>,
    fp_buf: Vec<u8>,
    tokens: Vec<(u32, u32, Option<f64>)>,
    clks: Vec<Option<f64>>,
}

#[inline]
fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let d = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

#[inline]
fn role_to_id(role: Role, color: Color) -> u8 {
    let base = match role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    };
    if color == Color::White {
        base
    } else {
        base + 6
    }
}

#[inline]
fn promo_to_id(promo: Option<Role>) -> u8 {
    match promo {
        None => 0,
        Some(Role::Queen) => 1,
        Some(Role::Rook) => 2,
        Some(Role::Bishop) => 3,
        Some(Role::Knight) => 4,
        Some(_) => 0,
    }
}

#[inline]
fn move_to_uci_and_triple(mv: Move) -> ([u8; 5], u8, [u8; 3]) {
    let (from_sq, to_sq, promo_id, promo_ch) = match mv {
        Move::Normal {
            from,
            to,
            promotion,
            ..
        } => {
            let pid = promo_to_id(promotion);
            let pch = match promotion {
                Some(Role::Queen) => b'q',
                Some(Role::Rook) => b'r',
                Some(Role::Bishop) => b'b',
                Some(Role::Knight) => b'n',
                _ => 0,
            };
            (from, to, pid, pch)
        }
        Move::EnPassant { from, to, .. } => (from, to, 0, 0),
        Move::Castle { king, rook } => {
            let target_file = if rook.file() > king.file() {
                ChessFile::G
            } else {
                ChessFile::C
            };
            let to = Square::from_coords(target_file, king.rank());
            (king, to, 0, 0)
        }
        Move::Put { to, .. } => (to, to, 0, 0),
    };

    let f_u = from_sq as u8;
    let t_u = to_sq as u8;
    let mut uci = [
        b'a' + (f_u & 7),
        b'1' + (f_u >> 3),
        b'a' + (t_u & 7),
        b'1' + (t_u >> 3),
        promo_ch,
    ];
    let len = if promo_ch == 0 {
        uci[4] = 0;
        4
    } else {
        5
    };
    (uci, len, [f_u, t_u, promo_id])
}

fn screen_shard_headers(
    h: &RawHeaders<'_>,
    cfg: &ShardConfig,
    scratch: &mut ShardScratch,
) -> Option<ScreenRes> {
    let variant = trim_ascii_ws(h.variant.unwrap_or(b"Standard"));
    if !variant.eq_ignore_ascii_case(b"Standard") {
        return None;
    }
    let setup = trim_ascii_ws(h.setup);
    let fen = trim_ascii_ws(h.fen);
    if setup == b"1" || (!fen.is_empty() && fen != STANDARD_START_FEN) {
        return None;
    }

    let ev = unescape_header_val(h.event, &mut scratch.ev_buf);
    if !contains_ascii_word_ci(&ev, b"rated")
        || contains_ascii_word_ci(&ev, b"casual")
        || contains_ascii_word_ci(&ev, b"unrated")
    {
        return None;
    }

    let ev_speed = classify_event_speed_ci(&ev);
    let tc_raw = trim_ascii_ws(h.tc);
    if tc_raw == b"-" || ev_speed == Some(5) {
        return None;
    }
    let (base_sec, inc_sec) = parse_tc_bytes(tc_raw)?;
    let tc_speed = classify_speed_tc(base_sec, inc_sec);
    if let Some(es) = ev_speed {
        if es != tc_speed {
            return None;
        }
    }
    if tc_speed > 2 {
        return None;
    }
    let speed_idx = tc_speed as u8;

    let w_title = trim_ascii_ws(h.white_title);
    let b_title = trim_ascii_ws(h.black_title);
    if w_title.eq_ignore_ascii_case(b"BOT") || b_title.eq_ignore_ascii_case(b"BOT") {
        return None;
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
        return None;
    }

    let (white_elo, w_prov) = parse_elo_with_prov(h.white_elo)?;
    let (black_elo, b_prov) = parse_elo_with_prov(h.black_elo)?;
    if cfg.exclude_provisional && (w_prov || b_prov) {
        return None;
    }

    let game_id_bytes = extract_game_id_bytes(h)?;
    let gid_hash = hash_u128(game_id_bytes);
    if cfg.exclude_id_hashes.contains(&gid_hash) {
        return None;
    }

    let utc_date = trim_ascii_ws(h.utc_date);
    let date_chosen = if !utc_date.is_empty() {
        utc_date
    } else {
        trim_ascii_ws(h.date)
    };
    let utc_time = trim_ascii_ws(h.utc_time);
    if !is_valid_utc_date_bytes(date_chosen, utc_time) {
        return None;
    }
    if !cfg.utc_dates.is_empty() && !cfg.utc_dates.contains(date_chosen) {
        return None;
    }

    let game_id_str = String::from_utf8_lossy(game_id_bytes).into_owned();
    let key_payload = format!("{}:{}", cfg.seed, game_id_str);
    let game_key = sha256_bytes(key_payload.as_bytes());

    let res_unesc = unescape_header_val(h.result, &mut scratch.res_buf);
    let raw_result = trim_ascii_ws(&res_unesc);
    let mut fp_prefix = Vec::with_capacity(128);
    fp_prefix.extend_from_slice(white);
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(black);
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(trim_ascii_ws(h.white_elo));
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(trim_ascii_ws(h.black_elo));
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(tc_raw);
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(date_chosen);
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(utc_time);
    fp_prefix.push(b'|');
    fp_prefix.extend_from_slice(raw_result);
    fp_prefix.push(b'|');

    Some(ScreenRes {
        game_id: game_id_str,
        game_id_hash: gid_hash,
        game_key,
        speed_idx,
        base_seconds: base_sec,
        increment_seconds: inc_sec,
        white: String::from_utf8_lossy(white).into_owned(),
        black: String::from_utf8_lossy(black).into_owned(),
        white_elo,
        black_elo,
        white_band_idx: classify_band_idx(white_elo) as u8,
        black_band_idx: classify_band_idx(black_elo) as u8,
        fp_prefix,
    })
}

#[inline]
fn derive_duration(
    ply: usize,
    base_seconds: i64,
    increment_seconds: i64,
    prior_clk: Option<f64>,
    post_clk: Option<f64>,
    move1_clk: Option<f64>,
) -> (Option<f32>, &'static str) {
    if ply < 2 {
        return (None, "move1_unclocked");
    }
    let (Some(prior), Some(post)) = (prior_clk, post_clk) else {
        return (None, "missing_clk");
    };
    if increment_seconds > 0 {
        let ok = move1_clk.is_some_and(|m1| (m1 - base_seconds as f64).abs() <= 1e-6);
        if !ok {
            return (None, "unverified_increment_start");
        }
    }
    let raw = prior + increment_seconds as f64 - post;
    if raw < -1e-6 {
        return (None, "inconsistent_negative");
    }
    let rounded = (raw * 1000.0).round() / 1000.0;
    (Some(rounded.max(0.0) as f32), "ok")
}

fn encode_position(
    pos: &Chess,
    hdr: &ScreenRes,
    ply: usize,
    prev_endpoints: Option<(u8, u8)>,
    mover_last_clk: Option<f64>,
    opp_last_clk: Option<f64>,
    is_fivefold: bool,
    played_mv: Move,
    dur_val: Option<f32>,
    dur_status: &'static str,
) -> EncodedDecision {
    let mut squares = [0u8; 64 * 5];
    for sq_i in 0..64 {
        let off = sq_i * 5;
        squares[off + 1] = (sq_i & 7) as u8;
        squares[off + 2] = (sq_i >> 3) as u8;
    }
    for (sq, piece) in pos.board().iter() {
        squares[(sq as usize) * 5] = role_to_id(piece.role, piece.color);
    }
    if let Some((p_from, p_to)) = prev_endpoints {
        squares[(p_from as usize) * 5 + 3] = 1;
        squares[(p_to as usize) * 5 + 4] = 1;
    }

    let is_white = pos.turn() == Color::White;
    let (mover, mover_elo, opp_elo, band_idx) = if is_white {
        (&hdr.white, hdr.white_elo, hdr.black_elo, hdr.white_band_idx)
    } else {
        (&hdr.black, hdr.black_elo, hdr.white_elo, hdr.black_band_idx)
    };

    let castles = pos.castles();
    let mut context = [0.0f32; 29];
    context[0] = if is_white { 0.0 } else { 1.0 };
    context[1] = if castles.has(Color::White, CastlingSide::KingSide) { 1.0 } else { 0.0 };
    context[2] = if castles.has(Color::White, CastlingSide::QueenSide) { 1.0 } else { 0.0 };
    context[3] = if castles.has(Color::Black, CastlingSide::KingSide) { 1.0 } else { 0.0 };
    context[4] = if castles.has(Color::Black, CastlingSide::QueenSide) { 1.0 } else { 0.0 };
    let ep_col = match pos.ep_square(EnPassantMode::Legal) {
        Some(sq) => sq.file() as usize,
        None => 8,
    };
    context[5 + ep_col] = 1.0;
    // ALL_SPEEDS: 0=ultrabullet, 1=bullet, 2=blitz, 3=rapid, 4=classical
    context[14 + 2 + hdr.speed_idx as usize] = 1.0;
    context[21] = mover_elo as f32;
    context[22] = opp_elo as f32;
    context[23] = (hdr.base_seconds as f64).ln_1p() as f32;
    context[24] = (hdr.increment_seconds as f64).ln_1p() as f32;
    context[25] = mover_last_clk.map_or(0.0, |c| c.ln_1p() as f32);
    context[26] = opp_last_clk.map_or(0.0, |c| c.ln_1p() as f32);
    context[27] = if mover_last_clk.is_some() { 1.0 } else { 0.0 };
    context[28] = if opp_last_clk.is_some() { 1.0 } else { 0.0 };

    let (played_uci_bytes, played_uci_len, _) = move_to_uci_and_triple(played_mv);
    let human_uci = String::from_utf8_lossy(&played_uci_bytes[..played_uci_len as usize]).into_owned();

    let is_terminal = pos.is_game_over() || pos.halfmoves() >= 150 || is_fivefold;
    let mut actions = Vec::new();
    let mut target_action_idx: i32 = -1;
    if !is_terminal {
        let legals = pos.legal_moves();
        let mut sortable: Vec<([u8; 5], u8, [u8; 3])> =
            legals.into_iter().map(move_to_uci_and_triple).collect();
        sortable.sort_unstable_by(|a, b| a.0[..a.1 as usize].cmp(&b.0[..b.1 as usize]));
        actions.reserve(sortable.len());
        for (idx, (ub, ulen, triple)) in sortable.into_iter().enumerate() {
            if ulen == played_uci_len && ub[..ulen as usize] == played_uci_bytes[..ulen as usize] {
                target_action_idx = idx as i32;
            }
            actions.push(triple);
        }
    }

    EncodedDecision {
        decision_id: format!("{}:{}", hdr.game_id, ply),
        game_id: hdr.game_id.clone(),
        ply: ply as u32,
        speed_idx: hdr.speed_idx,
        band_idx,
        mover: mover.clone(),
        mover_elo,
        human_uci,
        duration_sec: dur_val.unwrap_or(f32::NAN),
        duration_ok: if dur_status == "ok" { 1 } else { 0 },
        duration_status: dur_status,
        squares,
        context,
        actions,
        target_action_idx,
    }
}

fn replay_and_encode_game(
    hdr: &ScreenRes,
    movetext: &[u8],
    cfg: &ShardConfig,
    scratch: &mut ShardScratch,
) -> Option<(u128, Vec<EncodedDecision>)> {
    if !tokenize_mainline_bytes(movetext, &mut scratch.tokens) {
        return None;
    }

    scratch.fp_buf.clear();
    scratch.fp_buf.extend_from_slice(&hdr.fp_prefix);
    scratch.clks.clear();

    let mut pos = Chess::default();
    let mut san_stack = [0u8; 32];
    let n_tokens = scratch.tokens.len();
    let mut replay_moves: Vec<(Move, bool, Option<f64>)> = Vec::with_capacity(n_tokens);

    for ply_idx in 0..n_tokens {
        let (s_off, e_off, clk) = scratch.tokens[ply_idx];
        let raw_tok = &movetext[s_off as usize..e_off as usize];
        let clean_tok = normalize_san_token(raw_tok, &mut san_stack)?;
        let san_plus = SanPlus::from_ascii(clean_tok).ok()?;
        let mv = san_plus.san.to_move(&pos).ok()?;
        let is_forced = is_forced_position(&pos);
        let canonical = SanPlus::from_move_and_play_unchecked(&mut pos, mv);
        if ply_idx > 0 {
            scratch.fp_buf.push(b' ');
        }
        canonical.append_ascii_to(&mut scratch.fp_buf);
        scratch.clks.push(clk);
        replay_moves.push((mv, is_forced, clk));
    }

    let record_fp = hash_u128(&scratch.fp_buf);

    // Find eligible plies
    let mut selected_ply: Option<usize> = None;
    if cfg.mode == SampleMode::OnePerGame {
        let mut best_hash: Option<[u8; 32]> = None;
        for (ply_idx, &(_, is_forced, _)) in replay_moves.iter().enumerate() {
            if ply_idx < cfg.min_ply {
                continue;
            }
            if !cfg.include_forced && is_forced {
                continue;
            }
            let h = sha256_bytes(format!("{}:{}:{}", cfg.seed, hdr.game_id, ply_idx).as_bytes());
            if best_hash.is_none_or(|b| h < b) {
                best_hash = Some(h);
                selected_ply = Some(ply_idx);
            }
        }
        if selected_ply.is_none() {
            return Some((record_fp, Vec::new()));
        }
    }

    // Second fast board walk (verified moves!) to encode selected plies with exact repetition tracking
    let mut pos2 = Chess::default();
    let mut zobrist_counts: FxHashMap<u64, u8> = FxHashMap::default();
    let init_z = pos2.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;
    zobrist_counts.insert(init_z, 1);

    let mut out = Vec::new();
    let mut prev_endpoints: Option<(u8, u8)> = None;
    let w_move1 = scratch.clks.first().copied().flatten();
    let b_move1 = scratch.clks.get(1).copied().flatten();

    for (ply_idx, &(mv, is_forced, clk)) in replay_moves.iter().enumerate() {
        let is_fivefold = pos2.halfmoves() >= 16
            && zobrist_counts
                .get(&pos2.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0)
                .copied()
                .unwrap_or(0)
                >= 5;

        let should_emit = match cfg.mode {
            SampleMode::OnePerGame => selected_ply == Some(ply_idx),
            SampleMode::AllPlies => {
                ply_idx >= cfg.min_ply && (cfg.include_forced || !is_forced)
            }
        };

        if should_emit {
            let mover_last = if ply_idx >= 2 { scratch.clks[ply_idx - 2] } else { None };
            let opp_last = if ply_idx >= 1 { scratch.clks[ply_idx - 1] } else { None };
            let move1 = if (ply_idx & 1) == 0 { w_move1 } else { b_move1 };
            let (dur_val, dur_status) = derive_duration(
                ply_idx,
                hdr.base_seconds,
                hdr.increment_seconds,
                mover_last,
                clk,
                move1,
            );
            out.push(encode_position(
                &pos2,
                hdr,
                ply_idx,
                prev_endpoints,
                mover_last,
                opp_last,
                is_fivefold,
                mv,
                dur_val,
                dur_status,
            ));
            if cfg.mode == SampleMode::OnePerGame {
                break;
            }
        }

        let (_, _, triple) = move_to_uci_and_triple(mv);
        prev_endpoints = Some((triple[0], triple[1]));
        pos2.play_unchecked(mv);
        let z = pos2.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;
        *zobrist_counts.entry(z).or_insert(0) += 1;
    }

    Some((record_fp, out))
}

fn write_npy_raw(path: &Path, descr: &str, shape: &[usize], bytes: &[u8]) -> std::io::Result<()> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    let unpadded = 10 + header.len() + 1;
    let padded_len = ((unpadded + 63) / 64) * 64;
    let pad_spaces = padded_len - unpadded;
    for _ in 0..pad_spaces {
        header.push(' ');
    }
    header.push('\n');
    let hlen = header.len() as u16;

    let tmp = path.with_extension("npy.tmp");
    {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(1024 * 1024, f);
        w.write_all(&[0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0])?;
        w.write_all(&hlen.to_le_bytes())?;
        w.write_all(header.as_bytes())?;
        w.write_all(bytes)?;
        w.flush()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[derive(Serialize)]
struct MetaRow<'a> {
    decision_id: &'a str,
    game_id: &'a str,
    ply: u32,
    speed: &'a str,
    rating_band: &'a str,
    mover: &'a str,
    mover_elo: i32,
    human_uci: &'a str,
    duration_status: &'static str,
    target_duration_sec: Option<f32>,
}

struct ShardWriter {
    out_dir: std::path::PathBuf,
    shard_size: usize,
    write_meta: bool,
    shard_idx: usize,
    total_decisions: usize,
    shard_files: Vec<String>,
    squares: Vec<u8>,
    context: Vec<f32>,
    actions: Vec<u8>,
    offsets: Vec<i64>,
    targets: Vec<i32>,
    durations: Vec<f32>,
    duration_ok: Vec<u8>,
    speed_idx: Vec<u8>,
    band_idx: Vec<u8>,
    metas: Vec<EncodedDecision>,
}

impl ShardWriter {
    fn new(out_dir: &Path, shard_size: usize, write_meta: bool) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            shard_size,
            write_meta,
            shard_idx: 0,
            total_decisions: 0,
            shard_files: Vec::new(),
            squares: Vec::new(),
            context: Vec::new(),
            actions: Vec::new(),
            offsets: vec![0],
            targets: Vec::new(),
            durations: Vec::new(),
            duration_ok: Vec::new(),
            speed_idx: Vec::new(),
            band_idx: Vec::new(),
            metas: Vec::new(),
        }
    }

    fn push(&mut self, dec: EncodedDecision) {
        self.squares.extend_from_slice(&dec.squares);
        self.context.extend_from_slice(&dec.context);
        for a in &dec.actions {
            self.actions.extend_from_slice(a);
        }
        let next_off = self.offsets.last().copied().unwrap_or(0) + dec.actions.len() as i64;
        self.offsets.push(next_off);
        self.targets.push(dec.target_action_idx);
        self.durations.push(dec.duration_sec);
        self.duration_ok.push(dec.duration_ok);
        self.speed_idx.push(dec.speed_idx);
        self.band_idx.push(dec.band_idx);
        self.total_decisions += 1;
        if self.write_meta {
            self.metas.push(dec);
        }
        if self.targets.len() >= self.shard_size {
            self.flush_shard();
        }
    }

    fn flush_shard(&mut self) {
        let n = self.targets.len();
        if n == 0 && self.shard_idx > 0 {
            return;
        }
        let sub_name = format!("shard_{:05}", self.shard_idx);
        let sub_dir = self.out_dir.join(&sub_name);
        std::fs::create_dir_all(&sub_dir).expect("Failed to create shard dir");

        let m_tot = self.actions.len() / 3;
        write_npy_raw(&sub_dir.join("squares.npy"), "|u1", &[n, 64, 5], &self.squares).unwrap();
        let ctx_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.context.as_ptr() as *const u8, self.context.len() * 4)
        };
        write_npy_raw(&sub_dir.join("context.npy"), "<f4", &[n, 29], ctx_bytes).unwrap();
        write_npy_raw(&sub_dir.join("actions.npy"), "|u1", &[m_tot, 3], &self.actions).unwrap();

        let off_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.offsets.as_ptr() as *const u8, self.offsets.len() * 8)
        };
        write_npy_raw(&sub_dir.join("action_offsets.npy"), "<i8", &[n + 1], off_bytes).unwrap();

        let tgt_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.targets.as_ptr() as *const u8, self.targets.len() * 4)
        };
        write_npy_raw(&sub_dir.join("target_action_idx.npy"), "<i4", &[n], tgt_bytes).unwrap();

        let dur_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.durations.as_ptr() as *const u8, self.durations.len() * 4)
        };
        write_npy_raw(&sub_dir.join("duration_sec.npy"), "<f4", &[n], dur_bytes).unwrap();
        write_npy_raw(&sub_dir.join("duration_ok.npy"), "|u1", &[n], &self.duration_ok).unwrap();
        write_npy_raw(&sub_dir.join("speed_idx.npy"), "|u1", &[n], &self.speed_idx).unwrap();
        write_npy_raw(&sub_dir.join("band_idx.npy"), "|u1", &[n], &self.band_idx).unwrap();

        if self.write_meta {
            let meta_path = sub_dir.join("meta.jsonl");
            let tmp = meta_path.with_extension("jsonl.tmp");
            {
                let f = File::create(&tmp).unwrap();
                let mut w = BufWriter::with_capacity(1024 * 1024, f);
                for d in &self.metas {
                    let row = MetaRow {
                        decision_id: &d.decision_id,
                        game_id: &d.game_id,
                        ply: d.ply,
                        speed: TARGET_SPEEDS[d.speed_idx as usize],
                        rating_band: ALL_BANDS[d.band_idx as usize],
                        mover: &d.mover,
                        mover_elo: d.mover_elo,
                        human_uci: &d.human_uci,
                        duration_status: d.duration_status,
                        target_duration_sec: if d.duration_ok == 1 {
                            Some(d.duration_sec)
                        } else {
                            None
                        },
                    };
                    serde_json::to_writer(&mut w, &row).unwrap();
                    w.write_all(b"\n").unwrap();
                }
                w.flush().unwrap();
            }
            std::fs::rename(&tmp, &meta_path).unwrap();
        }

        self.shard_files.push(sub_name);
        self.shard_idx += 1;
        self.squares.clear();
        self.context.clear();
        self.actions.clear();
        self.offsets.clear();
        self.offsets.push(0);
        self.targets.clear();
        self.durations.clear();
        self.duration_ok.clear();
        self.speed_idx.clear();
        self.band_idx.clear();
        self.metas.clear();
    }
}

fn load_excluded_ids(path: &Path) -> FxHashSet<u128> {
    let text = std::fs::read_to_string(path).expect("Failed to read --exclude-ids file");
    let mut set = FxHashSet::default();
    for line in text.lines() {
        let t = line.trim();
        if !t.is_empty() {
            set.insert(hash_u128(t.as_bytes()));
        }
    }
    set
}

fn run_bounded_sampling(
    pgn_path: &Path,
    cfg: &ShardConfig,
    writer: &mut ShardWriter,
) -> (u64, u64) {
    let stream = open_reader(pgn_path).expect("Failed to open input PGN archive");
    let n_workers = default_worker_count();
    let (raw_tx, raw_rx) = mpsc::sync_channel::<Vec<u8>>(8);
    let (chunk_tx, chunk_rx) = mpsc::sync_channel::<(u64, Vec<u8>)>(n_workers * 2);
    let (out_tx, out_rx) =
        mpsc::sync_channel::<(u64, Vec<(ScreenRes, Vec<u8>)>)>(n_workers * 2);
    let shared_rx = Arc::new(Mutex::new(chunk_rx));

    let mut seen_ids: FxHashSet<u128> = FxHashSet::default();
    let mut total_candidates: u64 = 0;

    // Global or per-cell bounded max-heap
    let global_cap = cfg.max_games.map(|n| n + n / 10 + 64);
    let cell_cap = cfg.max_per_cell.map(|n| n + n / 8 + 128);
    let mut global_heap: BinaryHeap<HeapCandidate> = BinaryHeap::new();
    let mut cell_heaps: Vec<BinaryHeap<HeapCandidate>> = (0..30).map(|_| BinaryHeap::new()).collect();
    let mut kept_map: FxHashMap<u128, HeapCandidate> = FxHashMap::default();

    std::thread::scope(|s| {
        let reader_handle = s.spawn(move || decompress_raw_blocks(stream, raw_tx));
        let splitter_handle = s.spawn(move || split_raw_blocks_into_chunks(raw_rx, chunk_tx));

        for _ in 0..n_workers {
            let rx = Arc::clone(&shared_rx);
            let tx = out_tx.clone();
            s.spawn(move || {
                let mut scratch = ShardScratch::default();
                loop {
                    let msg = {
                        let guard = rx.lock().unwrap();
                        guard.recv()
                    };
                    let Ok((chunk_idx, chunk)) = msg else {
                        break;
                    };
                    let mut items = Vec::new();
                    for_each_game_in_chunk(&chunk, |headers, _mt, raw_game| {
                        if let Some(sr) = screen_shard_headers(headers, cfg, &mut scratch) {
                            items.push((sr, raw_game.to_vec()));
                        }
                    });
                    if tx.send((chunk_idx, items)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(out_tx);

        let mut pending: BTreeMap<u64, Vec<(ScreenRes, Vec<u8>)>> = BTreeMap::new();
        let mut next_idx = 0u64;

        let mut accept_chunk = |items: Vec<(ScreenRes, Vec<u8>)>| {
            for (sr, raw_bytes) in items {
                if !seen_ids.insert(sr.game_id_hash) {
                    continue;
                }
                total_candidates += 1;

                if let Some(cap) = global_cap {
                    if global_heap.len() < cap {
                        global_heap.push(HeapCandidate {
                            game_key: sr.game_key,
                            game_id_hash: sr.game_id_hash,
                            raw_bytes,
                        });
                    } else if let Some(top) = global_heap.peek() {
                        if sr.game_key < top.game_key {
                            global_heap.pop();
                            global_heap.push(HeapCandidate {
                                game_key: sr.game_key,
                                game_id_hash: sr.game_id_hash,
                                raw_bytes,
                            });
                        }
                    }
                } else if let Some(ccap) = cell_cap {
                    let c_w = (sr.speed_idx as usize) * 10 + sr.white_band_idx as usize;
                    let c_b = (sr.speed_idx as usize) * 10 + sr.black_band_idx as usize;
                    let mut keep = false;
                    for &c_idx in &[c_w, c_b] {
                        let h = &mut cell_heaps[c_idx];
                        if h.len() < ccap {
                            keep = true;
                        } else if let Some(top) = h.peek() {
                            if sr.game_key < top.game_key {
                                keep = true;
                            }
                        }
                    }
                    if keep {
                        let cand = HeapCandidate {
                            game_key: sr.game_key,
                            game_id_hash: sr.game_id_hash,
                            raw_bytes,
                        };
                        kept_map.insert(sr.game_id_hash, cand.clone());
                        let cells = [c_w, c_b];
                        let cell_slice = if c_w == c_b { &cells[..1] } else { &cells[..] };
                        for &c_idx in cell_slice {
                            let h = &mut cell_heaps[c_idx];
                            if h.len() < ccap {
                                h.push(HeapCandidate {
                                    game_key: cand.game_key,
                                    game_id_hash: cand.game_id_hash,
                                    raw_bytes: Vec::new(),
                                });
                            } else if let Some(top) = h.peek() {
                                if cand.game_key < top.game_key {
                                    h.pop();
                                    h.push(HeapCandidate {
                                        game_key: cand.game_key,
                                        game_id_hash: cand.game_id_hash,
                                        raw_bytes: Vec::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        };

        while let Ok((cidx, items)) = out_rx.recv() {
            if cidx == next_idx {
                accept_chunk(items);
                next_idx += 1;
                while let Some(ready) = pending.remove(&next_idx) {
                    accept_chunk(ready);
                    next_idx += 1;
                }
            } else {
                pending.insert(cidx, items);
            }
        }
        while let Some(ready) = pending.remove(&next_idx) {
            accept_chunk(ready);
            next_idx += 1;
        }

        let _ = reader_handle.join();
        let _ = splitter_handle.join();
    });

    let mut finalists: Vec<HeapCandidate> = if global_cap.is_some() {
        global_heap.into_vec()
    } else {
        let mut chosen_ids: FxHashSet<u128> = FxHashSet::default();
        for h in cell_heaps {
            for item in h {
                chosen_ids.insert(item.game_id_hash);
            }
        }
        chosen_ids
            .into_iter()
            .filter_map(|id| kept_map.remove(&id))
            .collect()
    };

    finalists.sort_unstable_by(|a, b| a.game_key.cmp(&b.game_key));

    // Stage 2: Parallel replay & exact compact tensor encoding on finalists only
    let replayed: Vec<Option<(u128, Vec<EncodedDecision>)>> = finalists
        .into_par_iter()
        .map_init(ShardScratch::default, |scratch, cand| {
            let mut res = None;
            for_each_game_in_chunk(&cand.raw_bytes, |headers, movetext, _| {
                if let Some(sr) = screen_shard_headers(headers, cfg, scratch) {
                    res = replay_and_encode_game(&sr, movetext, cfg, scratch);
                }
            });
            res
        })
        .collect();

    let mut seen_fps: FxHashSet<u128> = FxHashSet::default();
    let mut cell_counts = [0usize; 30];
    let mut games_emitted = 0u64;

    for item in replayed.into_iter().flatten() {
        let (fp, decisions) = item;
        if decisions.is_empty() || !seen_fps.insert(fp) {
            continue;
        }
        if let Some(mg) = cfg.max_games {
            if games_emitted as usize >= mg {
                break;
            }
        }
        if let Some(mc) = cfg.max_per_cell {
            if cfg.mode == SampleMode::OnePerGame {
                let d0 = &decisions[0];
                let c_idx = (d0.speed_idx as usize) * 10 + d0.band_idx as usize;
                if cell_counts[c_idx] >= mc {
                    continue;
                }
                cell_counts[c_idx] += 1;
            }
        }
        games_emitted += 1;
        for dec in decisions {
            writer.push(dec);
        }
    }
    (total_candidates, games_emitted)
}

fn run_streaming_shards(pgn_path: &Path, cfg: &ShardConfig, writer: &mut ShardWriter) -> (u64, u64) {
    let stream = open_reader(pgn_path).expect("Failed to open input PGN archive");
    let n_workers = default_worker_count();
    let (raw_tx, raw_rx) = mpsc::sync_channel::<Vec<u8>>(8);
    let (chunk_tx, chunk_rx) = mpsc::sync_channel::<(u64, Vec<u8>)>(n_workers * 2);
    let (out_tx, out_rx) =
        mpsc::sync_channel::<(u64, Vec<(u128, u128, Vec<EncodedDecision>)>)>(n_workers * 2);
    let shared_rx = Arc::new(Mutex::new(chunk_rx));

    let mut seen_ids: FxHashSet<u128> = FxHashSet::default();
    let mut seen_fps: FxHashSet<u128> = FxHashSet::default();
    let mut games_seen = 0u64;
    let mut games_emitted = 0u64;

    std::thread::scope(|s| {
        let reader_handle = s.spawn(move || decompress_raw_blocks(stream, raw_tx));
        let splitter_handle = s.spawn(move || split_raw_blocks_into_chunks(raw_rx, chunk_tx));

        for _ in 0..n_workers {
            let rx = Arc::clone(&shared_rx);
            let tx = out_tx.clone();
            s.spawn(move || {
                let mut scratch = ShardScratch::default();
                loop {
                    let msg = {
                        let guard = rx.lock().unwrap();
                        guard.recv()
                    };
                    let Ok((chunk_idx, chunk)) = msg else {
                        break;
                    };
                    let mut items = Vec::new();
                    for_each_game_in_chunk(&chunk, |headers, movetext, _| {
                        if let Some(sr) = screen_shard_headers(headers, cfg, &mut scratch) {
                            if let Some((fp, decs)) =
                                replay_and_encode_game(&sr, movetext, cfg, &mut scratch)
                            {
                                items.push((sr.game_id_hash, fp, decs));
                            }
                        }
                    });
                    if tx.send((chunk_idx, items)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(out_tx);

        let mut pending: BTreeMap<u64, Vec<(u128, u128, Vec<EncodedDecision>)>> = BTreeMap::new();
        let mut next_idx = 0u64;
        let mut merge = |items: Vec<(u128, u128, Vec<EncodedDecision>)>| {
            for (gid, fp, decs) in items {
                games_seen += 1;
                if decs.is_empty() || !seen_ids.insert(gid) || !seen_fps.insert(fp) {
                    continue;
                }
                games_emitted += 1;
                for dec in decs {
                    writer.push(dec);
                }
            }
        };

        while let Ok((cidx, items)) = out_rx.recv() {
            if cidx == next_idx {
                merge(items);
                next_idx += 1;
                while let Some(ready) = pending.remove(&next_idx) {
                    merge(ready);
                    next_idx += 1;
                }
            } else {
                pending.insert(cidx, items);
            }
        }
        while let Some(ready) = pending.remove(&next_idx) {
            merge(ready);
            next_idx += 1;
        }

        let _ = reader_handle.join();
        let _ = splitter_handle.join();
    });
    (games_seen, games_emitted)
}

#[derive(Serialize)]
struct ShardManifest {
    source_path: String,
    mode: String,
    seed: u64,
    total_decisions: usize,
    games_emitted: u64,
    shards: Vec<String>,
    elapsed_wall_seconds: f64,
}

pub fn run_encode_shards_cmd(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: mira_fast encode-shards <pgn_path> --out-dir DIR [--mode one-per-game|all-plies] [--seed 17] [--max-games N] [--max-per-cell N] [--min-ply 0] [--include-forced] [--exclude-provisional] [--utc-date YYYY.MM.DD] [--exclude-ids PATH] [--shard-size 250000] [--write-meta]");
        std::process::exit(2);
    }

    let pgn_path = Path::new(&args[0]);
    let mut out_dir: Option<String> = None;
    let mut cfg = ShardConfig {
        mode: SampleMode::OnePerGame,
        seed: 17,
        max_games: None,
        max_per_cell: None,
        min_ply: 0,
        include_forced: false,
        exclude_provisional: false,
        utc_dates: FxHashSet::default(),
        exclude_id_hashes: FxHashSet::default(),
        shard_size: 250_000,
        write_meta: false,
    };

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out-dir" if idx + 1 < args.len() => {
                out_dir = Some(args[idx + 1].clone());
                idx += 2;
            }
            "--mode" if idx + 1 < args.len() => {
                cfg.mode = match args[idx + 1].as_str() {
                    "one-per-game" => SampleMode::OnePerGame,
                    "all-plies" => SampleMode::AllPlies,
                    other => panic!("Unknown mode: {other}"),
                };
                idx += 2;
            }
            "--seed" if idx + 1 < args.len() => {
                cfg.seed = args[idx + 1].parse().expect("Invalid --seed");
                idx += 2;
            }
            "--max-games" if idx + 1 < args.len() => {
                cfg.max_games = Some(args[idx + 1].parse().expect("Invalid --max-games"));
                idx += 2;
            }
            "--max-per-cell" if idx + 1 < args.len() => {
                cfg.max_per_cell = Some(args[idx + 1].parse().expect("Invalid --max-per-cell"));
                idx += 2;
            }
            "--min-ply" if idx + 1 < args.len() => {
                cfg.min_ply = args[idx + 1].parse().expect("Invalid --min-ply");
                idx += 2;
            }
            "--shard-size" if idx + 1 < args.len() => {
                cfg.shard_size = args[idx + 1].parse().expect("Invalid --shard-size");
                idx += 2;
            }
            "--include-forced" => {
                cfg.include_forced = true;
                idx += 1;
            }
            "--exclude-provisional" => {
                cfg.exclude_provisional = true;
                idx += 1;
            }
            "--write-meta" => {
                cfg.write_meta = true;
                idx += 1;
            }
            "--utc-date" if idx + 1 < args.len() => {
                cfg.utc_dates.insert(args[idx + 1].as_bytes().to_vec());
                idx += 2;
            }
            "--exclude-ids" if idx + 1 < args.len() => {
                cfg.exclude_id_hashes = load_excluded_ids(Path::new(&args[idx + 1]));
                idx += 2;
            }
            other => {
                eprintln!("Unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    let out_root = Path::new(out_dir.as_deref().expect("--out-dir is required"));
    std::fs::create_dir_all(out_root).expect("Failed to create --out-dir");

    let t0 = Instant::now();
    let mut writer = ShardWriter::new(out_root, cfg.shard_size, cfg.write_meta);
    let (_seen, games_emitted) = if cfg.max_games.is_some() || cfg.max_per_cell.is_some() {
        run_bounded_sampling(pgn_path, &cfg, &mut writer)
    } else {
        run_streaming_shards(pgn_path, &cfg, &mut writer)
    };
    writer.flush_shard();

    let manifest = ShardManifest {
        source_path: pgn_path.to_string_lossy().to_string(),
        mode: match cfg.mode {
            SampleMode::OnePerGame => "one-per-game".to_string(),
            SampleMode::AllPlies => "all-plies".to_string(),
        },
        seed: cfg.seed,
        total_decisions: writer.total_decisions,
        games_emitted,
        shards: writer.shard_files,
        elapsed_wall_seconds: t0.elapsed().as_secs_f64(),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap();
    let mpath = out_root.join("shard_manifest.json");
    let mtmp = out_root.join("shard_manifest.json.tmp");
    std::fs::write(&mtmp, manifest_json.as_bytes()).unwrap();
    std::fs::rename(&mtmp, &mpath).unwrap();
    println!("{manifest_json}");
}
