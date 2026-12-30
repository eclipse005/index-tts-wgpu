//! Pure-Rust tiktoken BPE tokenizer matching `indextts/utils/tokenizer.py`.

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

/// Exact order from `indextts/utils/tokenizer.py::LANGUAGES` (106 entries).
pub const LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv",
    "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr",
    "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
    "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue", "minnan", "wuyu", "dialect",
    "zh/en", "en/zh", "common",
];

const AUDIO_EVENTS: &[&str] = &[
    "ASR", "AED", "SER", "Speech", "/Speech", "BGM", "/BGM", "Laughter", "/Laughter", "Applause",
    "/Applause",
];

const EMOTIONS: &[&str] = &["HAPPY", "SAD", "ANGRY", "NEUTRAL"];

const WHISPER_SPECIALS: &[&str] = &[
    "<|translate|>",
    "<|transcribe|>",
    "<|startoflm|>",
    "<|startofprev|>",
    "<|nospeech|>",
    "<|notimestamps|>",
];

const TTS_VOCAL_TOKENS: &[&str] = &[
    "TTS/B", "TTS/O", "TTS/Q", "TTS/A", "TTS/CO", "TTS/CL", "TTS/H", "TTS/SP01", "TTS/SP02",
    "TTS/SP03", "TTS/SP04", "TTS/SP05", "TTS/SP06", "TTS/SP07", "TTS/SP08", "TTS/SP09", "TTS/SP10",
    "TTS/SP11", "TTS/SP12", "TTS/SP13",
];

const PAT_STR: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Map language code to `LANGUAGE_DICT` id (defaults to `"common"`).
pub fn lang_to_token(lang: &str) -> u32 {
    let key = lang.to_ascii_lowercase();
    LANGUAGES
        .iter()
        .position(|&l| l == key)
        .unwrap_or(LANGUAGES.len() - 1) as u32
}

pub struct Tiktoken {
    ranks: HashMap<Vec<u8>, u32>,
    inv: HashMap<u32, Vec<u8>>,
    specials: HashMap<String, u32>,
    inv_specials: HashMap<u32, String>,
    pat: Regex,
    vocab_size: usize,
}

impl Tiktoken {
    /// Load `multilingual_zh_ja_yue_char_del.tiktoken` with `num_languages = 99`.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_languages(path, 99)
    }

    pub fn load_with_languages(path: &Path, num_languages: usize) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read tiktoken {}", path.display()))?;
        let mut ranks = HashMap::new();
        let mut inv = HashMap::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let b64 = it.next().context("tiktoken line missing token")?;
            let rank_s = it.next().context("tiktoken line missing rank")?;
            let bytes = base64_decode(b64)
                .with_context(|| format!("decode base64 token {b64:?} in {}", path.display()))?;
            let rank: u32 = rank_s
                .parse()
                .with_context(|| format!("parse rank {rank_s:?}"))?;
            inv.insert(rank, bytes.clone());
            ranks.insert(bytes, rank);
        }

        let mut next_id = ranks.len() as u32;
        let mut specials = HashMap::new();
        let mut inv_specials = HashMap::new();
        let mut reg = |tok: String| {
            let id = next_id;
            next_id += 1;
            inv_specials.insert(id, tok.clone());
            specials.insert(tok, id);
        };
        reg("<|endoftext|>".to_string());
        reg("<|startoftranscript|>".to_string());
        for &lang in LANGUAGES.iter().take(num_languages) {
            reg(format!("<|{lang}|>"));
        }
        for &ev in AUDIO_EVENTS {
            reg(format!("<|{ev}|>"));
        }
        for &em in EMOTIONS {
            reg(format!("<|{em}|>"));
        }
        for &ws in WHISPER_SPECIALS {
            reg(ws.to_string());
        }
        for i in 1..=30 {
            reg(format!("<|SPECIAL_TOKEN_{i}|>"));
        }
        for &tv in TTS_VOCAL_TOKENS {
            reg(format!("<|{tv}|>"));
        }
        for i in 0..=1500 {
            reg(format!("<|{:.2}|>", i as f64 * 0.02));
        }

        let pat = Regex::new(PAT_STR).context("compile tiktoken regex")?;
        Ok(Self {
            ranks,
            inv,
            specials,
            inv_specials,
            pat,
            vocab_size: next_id as usize,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Encode text with `allowed_special='all'`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            if let Some(rel) = text[pos..].find("<|") {
                let start = pos + rel;
                let after_open = start + 2;
                let search_end = (after_open + 32).min(text.len());
                // Find the nearest valid UTF-8 boundary >= search_end if needed.
                let slice_end = floor_char_boundary(text, search_end);
                let mut matched = None;
                if let Some(close_rel) = text[after_open..slice_end].find("|>") {
                    let end = after_open + close_rel + 2;
                    if let Some(&id) = self.specials.get(&text[start..end]) {
                        matched = Some((start, end, id));
                    }
                }
                if let Some((s, e, id)) = matched {
                    if s > pos {
                        self.encode_ordinary(&text[pos..s], &mut out)?;
                    }
                    out.push(id);
                    pos = e;
                    continue;
                }
                // Not a registered special token: encode through "<|" and keep scanning.
                self.encode_ordinary(&text[pos..after_open], &mut out)?;
                pos = after_open;
            } else {
                self.encode_ordinary(&text[pos..], &mut out)?;
                break;
            }
        }
        Ok(out)
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for m in self.pat.find_iter(text) {
            let m = m.context("tiktoken regex match")?;
            let piece = m.as_str().as_bytes();
            if let Some(&id) = self.ranks.get(piece) {
                out.push(id);
            } else {
                self.byte_pair_merge(piece, out)?;
            }
        }
        Ok(())
    }

    fn byte_pair_merge(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        if piece.len() == 1 {
            let id = self
                .ranks
                .get(piece)
                .copied()
                .with_context(|| format!("missing single-byte token {:?}", piece))?;
            out.push(id);
            return Ok(());
        }
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 2 <= piece.len() {
                self.ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        while parts.len() > 2 {
            let mut best_idx = 0usize;
            let mut best_rank = u32::MAX;
            for (i, &(_, rank)) in parts[..parts.len() - 2].iter().enumerate() {
                if rank < best_rank {
                    best_rank = rank;
                    best_idx = i;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            parts.remove(best_idx + 1);
            parts[best_idx].1 = if best_idx + 2 < parts.len() {
                self.ranks
                    .get(&piece[parts[best_idx].0..parts[best_idx + 2].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            if best_idx > 0 {
                parts[best_idx - 1].1 = self
                    .ranks
                    .get(&piece[parts[best_idx - 1].0..parts[best_idx + 1].0])
                    .copied()
                    .unwrap_or(u32::MAX);
            }
        }
        for i in 0..parts.len() - 1 {
            let span = &piece[parts[i].0..parts[i + 1].0];
            let id = self
                .ranks
                .get(span)
                .copied()
                .with_context(|| format!("missing BPE span {:?}", span))?;
            out.push(id);
        }
        Ok(())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(s) = self.inv_specials.get(&id) {
                bytes.extend_from_slice(s.as_bytes());
            } else if let Some(b) = self.inv.get(&id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn base64_decode(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Result<u8> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => bail!("invalid base64 byte {b:#x}"),
        }
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|&b| !b.is_ascii_whitespace())
        .collect();
    // OpenAI/IndexTTS multilingual.tiktoken contains a bare "=" entry (rank 48474),
    // which Python's base64.b64decode("=") decodes as the empty byte string b"".
    if clean == b"=" {
        return Ok(Vec::new());
    }
    if clean.len() % 4 != 0 {
        bail!("base64 len {} not multiple of 4", clean.len());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}
