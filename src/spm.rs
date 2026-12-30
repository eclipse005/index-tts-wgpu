//! Pure-Rust SentencePiece Unigram tokenizer matching IndexTTS-2.0's `bpe.model`
//! and `indextts/utils/front.py::TextTokenizer` (zero C++/protobuf dependencies).
//!
//! Parses the exact subset of `sentencepiece::ModelProto` used by `bpe.model`:
//! repeated `pieces` (`piece`, `score`, `type`), `trainer_spec` (`model_type`,
//! `unk_id`, `bos_id`, `eos_id`, `pad_id`), and `normalizer_spec`
//! (`add_dummy_prefix`, `remove_extra_whitespaces`, `escape_whitespaces`).

use anyhow::{bail, Context, Result};
use regex::Regex;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

const PIECE_NORMAL: u32 = 1;
const PIECE_UNKNOWN: u32 = 2;
const PIECE_CONTROL: u32 = 3;
const PIECE_USER_DEFINED: u32 = 4;
const PIECE_BYTE: u32 = 6;

#[derive(Clone, Copy, Debug)]
struct PieceEntry {
    id: u32,
    score: f32,
    ptype: u32,
}

pub struct SpmTokenizer {
    pieces: Vec<String>,
    vocab: HashMap<String, PieceEntry>,
    max_piece_bytes: usize,
    min_score: f32,
    unk_id: u32,
    bos_id: i32,
    eos_id: i32,
    pad_id: i32,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    byte_fallback: bool,
    byte_ids: [Option<u32>; 256],
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            bail!("spm protobuf: truncated varint");
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            bail!("spm protobuf: varint overflow");
        }
    }
}

fn read_len_delimited<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = read_varint(data, pos)? as usize;
    let end = pos
        .checked_add(len)
        .filter(|&e| e <= data.len())
        .context("spm protobuf: truncated field")?;
    let slice = &data[*pos..end];
    *pos = end;
    Ok(slice)
}

fn skip_field(data: &[u8], pos: &mut usize, wire_type: u64) -> Result<()> {
    match wire_type {
        0 => {
            let _ = read_varint(data, pos)?;
        }
        1 => {
            *pos = pos
                .checked_add(8)
                .filter(|&e| e <= data.len())
                .context("spm protobuf: truncated fixed64")?;
        }
        2 => {
            let _ = read_len_delimited(data, pos)?;
        }
        5 => {
            *pos = pos
                .checked_add(4)
                .filter(|&e| e <= data.len())
                .context("spm protobuf: truncated fixed32")?;
        }
        other => bail!("spm protobuf: unsupported wire type {other}"),
    }
    Ok(())
}

impl SpmTokenizer {
    /// Load a SentencePiece `.model` file (Unigram model with `USER_DEFINED` symbols).
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .with_context(|| format!("read SentencePiece model {}", path.display()))?;
        let mut pieces = Vec::new();
        let mut vocab: HashMap<String, PieceEntry> = HashMap::new();
        let mut max_piece_bytes = 0usize;
        let mut min_score = f32::INFINITY;
        let mut model_type = 1u64;
        let mut unk_id = 2u32;
        let mut bos_id = 0i32;
        let mut eos_id = 1i32;
        let mut pad_id = -1i32;
        let mut byte_fallback = false;
        let mut add_dummy_prefix = true;
        let mut remove_extra_whitespaces = true;
        let mut escape_whitespaces = true;
        let mut byte_ids = [None; 256];

        let mut pos = 0usize;
        while pos < data.len() {
            let tag = read_varint(&data, &mut pos)?;
            let field = tag >> 3;
            let wt = tag & 7;
            match (field, wt) {
                (1, 2) => {
                    // ModelProto.SentencePiece
                    let sub = read_len_delimited(&data, &mut pos)?;
                    let mut sp = 0usize;
                    let mut piece_bytes: &[u8] = &[];
                    let mut score = 0.0f32;
                    let mut ptype = PIECE_NORMAL;
                    while sp < sub.len() {
                        let t2 = read_varint(sub, &mut sp)?;
                        let f2 = t2 >> 3;
                        let w2 = t2 & 7;
                        match (f2, w2) {
                            (1, 2) => piece_bytes = read_len_delimited(sub, &mut sp)?,
                            (2, 5) => {
                                if sp + 4 > sub.len() {
                                    bail!("spm protobuf: truncated float score");
                                }
                                score = f32::from_le_bytes(sub[sp..sp + 4].try_into().unwrap());
                                sp += 4;
                            }
                            (3, 0) => ptype = read_varint(sub, &mut sp)? as u32,
                            _ => skip_field(sub, &mut sp, w2)?,
                        }
                    }
                    let id = pieces.len() as u32;
                    let s = std::str::from_utf8(piece_bytes)
                        .with_context(|| format!("spm piece {id} is not valid UTF-8"))?
                        .to_string();
                    if ptype == PIECE_UNKNOWN {
                        unk_id = id;
                    } else if ptype == PIECE_NORMAL {
                        if score < min_score {
                            min_score = score;
                        }
                    } else if ptype == PIECE_BYTE && s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
                        if let Ok(b) = u8::from_str_radix(&s[3..5], 16) {
                            byte_ids[b as usize] = Some(id);
                        }
                    }
                    if ptype == PIECE_NORMAL || ptype == PIECE_USER_DEFINED {
                        max_piece_bytes = max_piece_bytes.max(s.len());
                        vocab.entry(s.clone()).or_insert(PieceEntry { id, score, ptype });
                    }
                    pieces.push(s);
                }
                (2, 2) => {
                    // TrainerSpec
                    let sub = read_len_delimited(&data, &mut pos)?;
                    let mut sp = 0usize;
                    while sp < sub.len() {
                        let t2 = read_varint(sub, &mut sp)?;
                        let f2 = t2 >> 3;
                        let w2 = t2 & 7;
                        match (f2, w2) {
                            (3, 0) => model_type = read_varint(sub, &mut sp)?,
                            (35, 0) => byte_fallback = read_varint(sub, &mut sp)? != 0,
                            (40, 0) => unk_id = read_varint(sub, &mut sp)? as u32,
                            (41, 0) => bos_id = read_varint(sub, &mut sp)? as i32,
                            (42, 0) => eos_id = read_varint(sub, &mut sp)? as i32,
                            (43, 0) => pad_id = read_varint(sub, &mut sp)? as i32,
                            _ => skip_field(sub, &mut sp, w2)?,
                        }
                    }
                }
                (3, 2) => {
                    // NormalizerSpec
                    let sub = read_len_delimited(&data, &mut pos)?;
                    let mut sp = 0usize;
                    while sp < sub.len() {
                        let t2 = read_varint(sub, &mut sp)?;
                        let f2 = t2 >> 3;
                        let w2 = t2 & 7;
                        match (f2, w2) {
                            (3, 0) => add_dummy_prefix = read_varint(sub, &mut sp)? != 0,
                            (4, 0) => remove_extra_whitespaces = read_varint(sub, &mut sp)? != 0,
                            (5, 0) => escape_whitespaces = read_varint(sub, &mut sp)? != 0,
                            _ => skip_field(sub, &mut sp, w2)?,
                        }
                    }
                }
                _ => skip_field(&data, &mut pos, wt)?,
            }
        }

        if model_type != 1 {
            bail!("spm {}: only Unigram model_type=1 is supported (got {model_type})", path.display());
        }
        if pieces.is_empty() {
            bail!("spm {}: empty vocabulary", path.display());
        }
        if !min_score.is_finite() {
            min_score = -10.0;
        }
        let _ = PIECE_CONTROL;

        Ok(Self {
            pieces,
            vocab,
            max_piece_bytes,
            min_score,
            unk_id,
            bos_id,
            eos_id,
            pad_id,
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
            byte_fallback,
            byte_ids,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn bos_id(&self) -> i32 {
        self.bos_id
    }

    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }

    pub fn pad_id(&self) -> i32 {
        self.pad_id
    }

    pub fn id_to_piece(&self, id: u32) -> &str {
        self.pieces
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("<unk>")
    }

    /// Preprocess text with `nmt_nfkc` + whitespace rules matching `bpe.model`'s normalizer spec.
    fn normalize_input(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 8);
        let nfkc: String = text.nfkc().collect();
        let ws = if self.remove_extra_whitespaces {
            let trimmed = nfkc.trim();
            if trimmed.is_empty() {
                return String::new();
            }
            let mut s = String::with_capacity(trimmed.len());
            let mut in_ws = false;
            for ch in trimmed.chars() {
                if ch.is_whitespace() {
                    if !in_ws {
                        s.push(' ');
                        in_ws = true;
                    }
                } else {
                    s.push(ch);
                    in_ws = false;
                }
            }
            s
        } else {
            nfkc
        };
        if ws.is_empty() {
            return String::new();
        }
        if self.add_dummy_prefix {
            out.push('▁');
        }
        for ch in ws.chars() {
            if self.escape_whitespaces && ch == ' ' {
                out.push('▁');
            } else {
                out.push(ch);
            }
        }
        out
    }

    /// Encode already-pretokenized text (after `tokenize_by_CJK_char`) into `(id, piece)` pairs.
    /// Unknown spans are merged into a single `unk_id` entry keeping the raw source substring
    /// (matching `sentencepiece`'s `Encode(..., out_type=str)`).
    fn encode_pairs(&self, text: &str) -> Vec<(u32, String)> {
        let norm = self.normalize_input(text);
        if norm.is_empty() {
            return Vec::new();
        }
        let n = norm.len();
        let mut dp_score = vec![f64::NEG_INFINITY; n + 1];
        let mut dp_prev = vec![0usize; n + 1];
        let mut dp_id = vec![self.unk_id; n + 1];
        let mut dp_is_unk = vec![false; n + 1];
        dp_score[0] = 0.0;

        let unk_penalty = (self.min_score as f64) - 10.0;
        let max_len = self.max_piece_bytes.max(1);

        for start in 0..n {
            if !norm.is_char_boundary(start) || dp_score[start] == f64::NEG_INFINITY {
                continue;
            }
            let base = dp_score[start];
            let rest = &norm[start..];
            let limit = max_len.min(rest.len());
            let mut matched_single = false;
            let mut first_char_end = start + rest.chars().next().unwrap().len_utf8();

            let mut end_rel = 1usize;
            while end_rel <= limit {
                if !rest.is_char_boundary(end_rel) {
                    end_rel += 1;
                    continue;
                }
                let sub = &rest[..end_rel];
                let end = start + end_rel;
                if let Some(entry) = self.vocab.get(sub) {
                    if end == first_char_end {
                        matched_single = true;
                    }
                    let score = if entry.ptype == PIECE_USER_DEFINED {
                        1.0 + (sub.chars().count() as f64) * 1e-4
                    } else {
                        entry.score as f64
                    };
                    let cand = base + score;
                    if cand > dp_score[end] {
                        dp_score[end] = cand;
                        dp_prev[end] = start;
                        dp_id[end] = entry.id;
                        dp_is_unk[end] = false;
                    }
                }
                end_rel += 1;
            }

            if !matched_single {
                first_char_end = first_char_end.min(n);
                let cand = base + unk_penalty;
                if cand > dp_score[first_char_end] {
                    dp_score[first_char_end] = cand;
                    dp_prev[first_char_end] = start;
                    dp_id[first_char_end] = self.unk_id;
                    dp_is_unk[first_char_end] = true;
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = dp_prev[cur];
            rev.push((dp_id[cur], dp_is_unk[cur], &norm[prev..cur]));
            cur = prev;
        }
        rev.reverse();

        let mut out: Vec<(u32, String)> = Vec::with_capacity(rev.len());
        let mut last_was_unk = false;
        for (id, is_unk, slice) in rev {
            if is_unk {
                let mut fb_ok = self.byte_fallback;
                if fb_ok {
                    for b in slice.bytes() {
                        if self.byte_ids[b as usize].is_none() {
                            fb_ok = false;
                            break;
                        }
                    }
                }
                if fb_ok {
                    for b in slice.bytes() {
                        if let Some(bid) = self.byte_ids[b as usize] {
                            out.push((bid, self.id_to_piece(bid).to_string()));
                        }
                    }
                    last_was_unk = false;
                } else if last_was_unk {
                    if let Some((_, ref mut s)) = out.last_mut() {
                        s.push_str(slice);
                    }
                } else {
                    out.push((id, slice.to_string()));
                    last_was_unk = true;
                }
            } else {
                out.push((id, self.id_to_piece(id).to_string()));
                last_was_unk = false;
            }
        }
        out
    }

    /// Encode already-pretokenized text (after `tokenize_by_CJK_char`) into piece IDs.
    pub fn encode_ids(&self, text: &str) -> Vec<u32> {
        self.encode_pairs(text).into_iter().map(|(id, _)| id).collect()
    }

    pub fn encode_pieces(&self, text: &str) -> Vec<String> {
        self.encode_pairs(text).into_iter().map(|(_, p)| p).collect()
    }

    pub fn tokenize(&self, normalized_text: &str) -> Vec<String> {
        let pre = tokenize_by_cjk_char(normalized_text, true);
        self.encode_pieces(&pre)
    }

    pub fn convert_tokens_to_ids(&self, tokens: &[String]) -> Vec<u32> {
        tokens
            .iter()
            .map(|t| {
                self.vocab
                    .get(t)
                    .map(|e| e.id)
                    .unwrap_or_else(|| {
                        self.pieces
                            .iter()
                            .position(|p| p == t)
                            .map(|i| i as u32)
                            .unwrap_or(self.unk_id)
                    })
            })
            .collect()
    }

    /// Exact port of `TextTokenizer.split_segments` (`indextts/utils/front.py:549-628`).
    pub fn split_segments(
        &self,
        tokenized: &[String],
        max_text_tokens_per_segment: usize,
        quick_streaming_tokens: usize,
    ) -> Vec<Vec<String>> {
        let punct = [".", "!", "?", "▁.", "▁?", "▁..."];
        split_segments_by_token(
            tokenized,
            &punct,
            max_text_tokens_per_segment.max(1),
            quick_streaming_tokens,
        )
    }
}

/// Exact port of `indextts/utils/common.py::tokenize_by_CJK_char`.
pub fn tokenize_by_cjk_char(line: &str, do_upper_case: bool) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"[\u{1100}-\u{11ff}\u{2e80}-\u{a4cf}\u{a840}-\u{d7af}\u{f900}-\u{faff}\u{fe30}-\u{fe4f}\u{ff65}-\u{ffdc}\u{20000}-\u{2ffff}]",
        )
        .unwrap()
    });
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    let mut last = 0usize;
    for m in re.find_iter(trimmed) {
        let before = trimmed[last..m.start()].trim();
        if !before.is_empty() {
            parts.push(if do_upper_case {
                before.to_uppercase()
            } else {
                before.to_string()
            });
        }
        let ch = m.as_str().trim();
        if !ch.is_empty() {
            parts.push(if do_upper_case {
                ch.to_uppercase()
            } else {
                ch.to_string()
            });
        }
        last = m.end();
    }
    let tail = trimmed[last..].trim();
    if !tail.is_empty() {
        parts.push(if do_upper_case {
            tail.to_uppercase()
        } else {
            tail.to_string()
        });
    }
    parts.join(" ")
}

fn split_segments_by_token(
    tokenized: &[String],
    split_tokens: &[&str],
    max_tokens: usize,
    quick_streaming_tokens: usize,
) -> Vec<Vec<String>> {
    if tokenized.is_empty() {
        return Vec::new();
    }
    let mut segments: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut i = 0usize;
    let has_comma = split_tokens.contains(&",") || split_tokens.contains(&"▁,");
    let has_dash = split_tokens.contains(&"-");
    while i < tokenized.len() {
        let tok = &tokenized[i];
        cur.push(tok.clone());
        if !has_comma && (cur.iter().any(|t| t == "," || t == "▁,")) {
            let sub = split_segments_by_token(&cur, &[",", "▁,"], max_tokens, quick_streaming_tokens);
            segments.extend(sub);
            cur.clear();
        } else if !has_dash && cur.iter().any(|t| t == "-") {
            let sub = split_segments_by_token(&cur, &["-"], max_tokens, quick_streaming_tokens);
            segments.extend(sub);
            cur.clear();
        } else if cur.len() <= max_tokens {
            if split_tokens.contains(&tok.as_str()) && cur.len() > 2 {
                if i + 1 < tokenized.len()
                    && (tokenized[i + 1] == "'" || tokenized[i + 1] == "▁'")
                {
                    cur.push(tokenized[i + 1].clone());
                    i += 1;
                }
                segments.push(std::mem::take(&mut cur));
            }
        } else {
            for chunk in cur.chunks(max_tokens) {
                segments.push(chunk.to_vec());
            }
            cur.clear();
        }
        i += 1;
    }
    if !cur.is_empty() {
        segments.push(cur);
    }

    let mut merged: Vec<Vec<String>> = Vec::new();
    let mut total_token = 0usize;
    for seg in segments {
        if seg.is_empty() {
            continue;
        }
        total_token += seg.len();
        if let Some(last) = merged.last_mut() {
            if (last.len() + seg.len() <= max_tokens && total_token > quick_streaming_tokens)
                || last.len() + seg.len() <= max_tokens / 2
            {
                last.extend(seg);
                continue;
            }
        }
        merged.push(seg);
    }
    merged
}
