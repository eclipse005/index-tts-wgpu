// SPDX-License-Identifier: Apache-2.0
//
// Attribution: adapted for IndexTTS-wgpu from `pokka-core`
// (`pokka-core/src/openjtalk/mecab.rs`, Apache-2.0), which implements the
// MeCab 102 binary dictionary format (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`).
//
//! Pure-Rust Japanese word-boundary segmenter matching `JapaneseG2PProcessor(g2p_ratio=0)`.
//!
//! Primary backend: zero-copy `memmap2` MeCab 102 binary dictionary reader + Viterbi lattice
//! (compatible with `unidic-lite`, `NAIST-jdic`, `IPADIC`, and OpenJTalk dicts; derived from
//! `pokka-core`'s Apache-2.0 MeCab reader).
//! All four dictionary files (`sys.dic`, `unk.dic`, `matrix.bin`, `char.bin`) are memory-mapped
//! read-only. They MUST remain immutable (never modified or truncated) while any
//! `MeCabSegmenter` / `JaSegmenter` is alive.
//! Fallback backend (when no dictionary directory is provided): lightweight pure-Rust
//! script-boundary + punctuation + common-particle segmenter requiring zero external files.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const DIC_MAGIC_XOR: u32 = 0xef71_8f77;
const DIC_VERSION: u32 = 102;
const HEADER_SIZE: usize = 72;
const MAX_UNK_GROUPING_SIZE: usize = 24;

#[derive(Clone, Copy, Debug)]
struct Token {
    lc_attr: u16,
    rc_attr: u16,
    wcost: i16,
}

fn checked_range(len: usize, off: usize, size: usize, label: &str) -> Result<()> {
    let end = off
        .checked_add(size)
        .with_context(|| format!("{label}: offset overflow"))?;
    if end > len {
        bail!("{label}: range {off}..{end} exceeds buffer length {len}");
    }
    Ok(())
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> Result<u16> {
    checked_range(b.len(), off, 2, "u16")?;
    Ok(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
fn read_i16(b: &[u8], off: usize) -> Result<i16> {
    Ok(read_u16(b, off)? as i16)
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> Result<u32> {
    checked_range(b.len(), off, 4, "u32")?;
    Ok(u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]))
}

#[inline]
fn read_i32(b: &[u8], off: usize) -> Result<i32> {
    Ok(read_u32(b, off)? as i32)
}

/// Map a dictionary file read-only into memory.
///
/// # Safety
/// The returned mapping is only sound while the underlying file is not modified or truncated.
/// Callers MUST keep dictionary files immutable for the lifetime of the engine/dictionary; do not
/// modify or truncate mapped files concurrently.
fn mmap_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: dictionary files are immutable read-only assets during engine lifetime; callers
    // uphold the `# Safety` contract above (no concurrent writes or truncation).
    unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))
}

/// Read-only memory-mapped MeCab 102 binary dictionary (`sys.dic` / `unk.dic`).
///
/// The mapped file MUST remain immutable while this dictionary is alive.
struct BinaryDictionary {
    bytes: Mmap,
    lsize: u16,
    rsize: u16,
    da_off: usize,
    da_units: usize,
    tok_off: usize,
    tok_count: usize,
}

impl BinaryDictionary {
    fn open(path: &Path, expected_type: u32, label: &str) -> Result<Self> {
        let bytes = mmap_file(path)?;
        if bytes.len() < HEADER_SIZE {
            bail!("{label}: file too small ({}) for 72-byte header", bytes.len());
        }
        let magic = read_u32(&bytes, 0)?;
        if (magic ^ DIC_MAGIC_XOR) as u64 != bytes.len() as u64 {
            bail!("{label}: magic/size mismatch");
        }
        let version = read_u32(&bytes, 4)?;
        if version != DIC_VERSION {
            bail!("{label}: unsupported version {version} (expected {DIC_VERSION})");
        }
        let dic_type = read_u32(&bytes, 8)?;
        if dic_type != expected_type {
            bail!("{label}: type {dic_type} != expected {expected_type}");
        }
        let lsize_u32 = read_u32(&bytes, 16)?;
        let rsize_u32 = read_u32(&bytes, 20)?;
        if lsize_u32 == 0
            || rsize_u32 == 0
            || lsize_u32 > u16::MAX as u32
            || rsize_u32 > u16::MAX as u32
        {
            bail!("{label}: invalid context sizes {lsize_u32}x{rsize_u32}");
        }
        let dsize_u32 = read_u32(&bytes, 24)?;
        let tsize_u32 = read_u32(&bytes, 28)?;
        let fsize_u32 = read_u32(&bytes, 32)?;
        let dsize = usize::try_from(dsize_u32).with_context(|| format!("{label}: dsize overflow"))?;
        let tsize = usize::try_from(tsize_u32).with_context(|| format!("{label}: tsize overflow"))?;
        let fsize = usize::try_from(fsize_u32).with_context(|| format!("{label}: fsize overflow"))?;
        let charset_raw = bytes
            .get(40..72)
            .with_context(|| format!("{label}: header charset slice out of bounds"))?;
        let nul = charset_raw.iter().position(|&b| b == 0).unwrap_or(32);
        let charset = std::str::from_utf8(&charset_raw[..nul])
            .with_context(|| format!("{label}: invalid charset bytes"))?;
        if !charset.eq_ignore_ascii_case("UTF-8")
            && !charset.eq_ignore_ascii_case("utf8")
            && !charset.eq_ignore_ascii_case("utf_8")
        {
            bail!("{label}: unsupported charset '{charset}' (expected UTF-8)");
        }
        if dsize % 8 != 0 || tsize % 16 != 0 {
            bail!("{label}: misaligned sections dsize={dsize} tsize={tsize}");
        }
        let tok_off = HEADER_SIZE
            .checked_add(dsize)
            .with_context(|| format!("{label}: token section offset overflow"))?;
        let end = tok_off
            .checked_add(tsize)
            .and_then(|v| v.checked_add(fsize))
            .with_context(|| format!("{label}: section size overflow"))?;
        if end != bytes.len() {
            bail!("{label}: sections sum to {end}, file size is {}", bytes.len());
        }
        if dsize == 0 {
            bail!("{label}: empty double-array");
        }
        Ok(Self {
            bytes,
            lsize: lsize_u32 as u16,
            rsize: rsize_u32 as u16,
            da_off: HEADER_SIZE,
            da_units: dsize / 8,
            tok_off,
            tok_count: tsize / 16,
        })
    }

    #[inline]
    fn da_base(&self, idx: usize) -> Result<i32> {
        if idx >= self.da_units {
            bail!("double-array index {idx} out of bounds ({})", self.da_units);
        }
        let off = idx
            .checked_mul(8)
            .and_then(|v| self.da_off.checked_add(v))
            .context("double-array base offset overflow")?;
        read_i32(&self.bytes, off)
    }

    #[inline]
    fn da_check(&self, idx: usize) -> Result<u32> {
        if idx >= self.da_units {
            bail!("double-array check {idx} out of bounds ({})", self.da_units);
        }
        let off = idx
            .checked_mul(8)
            .and_then(|v| self.da_off.checked_add(v))
            .and_then(|v| v.checked_add(4))
            .context("double-array check offset overflow")?;
        read_u32(&self.bytes, off)
    }

    #[inline]
    fn token(&self, idx: usize) -> Result<Token> {
        if idx >= self.tok_count {
            bail!("token index {idx} out of bounds ({})", self.tok_count);
        }
        let off = idx
            .checked_mul(16)
            .and_then(|v| self.tok_off.checked_add(v))
            .context("token offset overflow")?;
        let rc_off = off.checked_add(2).context("token offset overflow")?;
        let wcost_off = off.checked_add(6).context("token offset overflow")?;
        Ok(Token {
            lc_attr: read_u16(&self.bytes, off)?,
            rc_attr: read_u16(&self.bytes, rc_off)?,
            wcost: read_i16(&self.bytes, wcost_off)?,
        })
    }

    /// Validate every token's left/right context attributes against the matrix dimensions.
    ///
    /// The transition index is `rc_attr + lsize * lc_attr`, so `rc_attr < lsize` and
    /// `lc_attr < rsize` must hold for every token.
    fn validate_token_attrs(&self, lsize: usize, rsize: usize, label: &str) -> Result<()> {
        for idx in 0..self.tok_count {
            let t = self.token(idx)?;
            let lc = t.lc_attr as usize;
            let rc = t.rc_attr as usize;
            if lc >= rsize || rc >= lsize {
                bail!(
                    "{label}: token {idx} attributes lc={lc}, rc={rc} out of range for matrix lsize={lsize} rsize={rsize}"
                );
            }
        }
        Ok(())
    }

    fn common_prefix_search(&self, key: &[u8]) -> Result<Vec<(u32, usize)>> {
        let mut out = Vec::new();
        if key.is_empty() {
            return Ok(out);
        }
        let mut b = self.da_base(0)?;
        for (i, &byte) in key.iter().enumerate() {
            let p0 = usize::try_from(b).context("negative trie node base")?;
            if p0 >= self.da_units {
                bail!("trie node {p0} out of bounds");
            }
            let n = self.da_base(p0)?;
            if self.da_check(p0)? == b as u32 && n < 0 {
                out.push(((-(n as i64) - 1) as u32, i));
            }
            let p_next = (b as i64) + (byte as i64) + 1;
            if p_next < 0 || p_next as usize >= self.da_units {
                return Ok(out);
            }
            let pn = p_next as usize;
            if self.da_check(pn)? == b as u32 {
                b = self.da_base(pn)?;
            } else {
                return Ok(out);
            }
        }
        let p0 = usize::try_from(b).context("negative trie final node base")?;
        if p0 >= self.da_units {
            bail!("trie final node {p0} out of bounds");
        }
        let n = self.da_base(p0)?;
        if self.da_check(p0)? == b as u32 && n < 0 {
            out.push(((-(n as i64) - 1) as u32, key.len()));
        }
        Ok(out)
    }

    fn exact_match_search(&self, key: &[u8]) -> Result<Option<u32>> {
        if key.is_empty() {
            return Ok(None);
        }
        let mut b = self.da_base(0)?;
        for &byte in key {
            let p_next = (b as i64) + (byte as i64) + 1;
            if p_next < 0 || p_next as usize >= self.da_units {
                return Ok(None);
            }
            let pn = p_next as usize;
            if self.da_check(pn)? != b as u32 {
                return Ok(None);
            }
            b = self.da_base(pn)?;
        }
        let p0 = usize::try_from(b).context("negative trie exact node base")?;
        if p0 >= self.da_units {
            bail!("trie exact node {p0} out of bounds");
        }
        let n = self.da_base(p0)?;
        if self.da_check(p0)? == b as u32 && n < 0 {
            Ok(Some((-(n as i64) - 1) as u32))
        } else {
            Ok(None)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CharInfo {
    type_mask: u32,
    default_type: u8,
    length: u8,
    group: bool,
    invoke: bool,
}

impl CharInfo {
    fn from_raw(raw: u32) -> Self {
        Self {
            type_mask: raw & 0x3_ffff,
            default_type: ((raw >> 18) & 0xff) as u8,
            length: ((raw >> 26) & 0xf) as u8,
            group: ((raw >> 30) & 1) != 0,
            invoke: ((raw >> 31) & 1) != 0,
        }
    }

    #[inline]
    fn is_kind_of(self, other: Self) -> bool {
        (self.type_mask & other.type_mask) != 0
    }
}

/// Read-only memory-mapped MeCab `char.bin` character property table.
///
/// The mapped file MUST remain immutable while this table is alive.
struct CharProperty {
    bytes: Mmap,
    categories: Vec<String>,
    map_off: usize,
}

impl CharProperty {
    fn open(path: &Path) -> Result<Self> {
        let bytes = mmap_file(path)?;
        if bytes.len() < 4 {
            bail!("char.bin: too small");
        }
        let csize_u32 = read_u32(&bytes, 0)?;
        let csize = usize::try_from(csize_u32).context("char.bin: csize overflow")?;
        let names_size = csize.checked_mul(32).context("char.bin: csize overflow")?;
        let map_bytes = 0xffffusize
            .checked_mul(4)
            .context("char.bin: map size overflow")?;
        let map_off = 4usize
            .checked_add(names_size)
            .context("char.bin: map offset overflow")?;
        let expected = map_off
            .checked_add(map_bytes)
            .context("char.bin: size overflow")?;
        if expected != bytes.len() || csize == 0 || csize > 128 {
            bail!("char.bin: invalid layout (csize={csize}, len={})", bytes.len());
        }
        let mut categories = Vec::with_capacity(csize);
        for i in 0..csize {
            let start = i
                .checked_mul(32)
                .and_then(|v| 4usize.checked_add(v))
                .context("char.bin: category offset overflow")?;
            let end = start
                .checked_add(32)
                .context("char.bin: category end overflow")?;
            let s = bytes
                .get(start..end)
                .with_context(|| format!("char.bin: category {i} out of bounds"))?;
            let nul = s.iter().position(|&b| b == 0).unwrap_or(32);
            categories.push(
                std::str::from_utf8(&s[..nul])
                    .with_context(|| format!("char.bin: invalid category {i}"))?
                    .to_string(),
            );
        }
        Ok(Self {
            bytes,
            categories,
            map_off,
        })
    }

    #[inline]
    fn map_entry(&self, idx: usize) -> Result<u32> {
        let off = idx
            .checked_mul(4)
            .and_then(|v| self.map_off.checked_add(v))
            .context("char.bin: map offset overflow")?;
        read_u32(&self.bytes, off)
    }

    #[inline]
    fn char_info_at(&self, bytes: &[u8], pos: usize) -> Result<(CharInfo, usize)> {
        if pos >= bytes.len() {
            return Ok((CharInfo::from_raw(self.map_entry(0)?), 0));
        }
        let first = bytes[pos];
        let mblen = if first < 0x80 {
            1
        } else if first & 0xE0 == 0xC0 {
            2
        } else if first & 0xF0 == 0xE0 {
            3
        } else if first & 0xF8 == 0xF0 {
            4
        } else {
            1
        };
        let avail = (bytes.len() - pos).min(mblen);
        let slice_end = pos
            .checked_add(avail)
            .context("char.bin: character slice overflow")?;
        let cp = bytes
            .get(pos..slice_end)
            .and_then(|s| std::str::from_utf8(s).ok())
            .and_then(|s| s.chars().next())
            .map(|c| c as u32)
            .unwrap_or(0);
        // Out-of-BMP codepoints (>= 0xffff) fall back to the DEFAULT category (index 0).
        let idx = if cp < 0xffff { cp as usize } else { 0 };
        Ok((CharInfo::from_raw(self.map_entry(idx)?), avail))
    }

    fn seek_to_other_type(
        &self,
        bytes: &[u8],
        begin: usize,
        end: usize,
        initial: CharInfo,
    ) -> Result<(usize, CharInfo, usize, usize)> {
        let mut p = begin;
        let mut c = initial;
        let mut fail = initial;
        let mut mblen = 0usize;
        let mut clen = 0usize;
        while p < end {
            let (cur, len) = self.char_info_at(bytes, p)?;
            fail = cur;
            mblen = len;
            if !c.is_kind_of(cur) || len == 0 {
                break;
            }
            p = p.checked_add(len).context("char.bin: seek overflow")?;
            clen += 1;
            c = fail;
        }
        Ok((p, fail, mblen, clen))
    }
}

/// Read-only memory-mapped MeCab `matrix.bin` connection-cost matrix.
///
/// The mapped file MUST remain immutable while this matrix is alive.
struct ConnectionMatrix {
    bytes: Mmap,
    lsize: usize,
    rsize: usize,
}

impl ConnectionMatrix {
    fn open(path: &Path) -> Result<Self> {
        let bytes = mmap_file(path)?;
        if bytes.len() < 4 {
            bail!("matrix.bin: too small");
        }
        let lsize = read_u16(&bytes, 0)? as usize;
        let rsize = read_u16(&bytes, 2)? as usize;
        if lsize == 0 || rsize == 0 {
            bail!("matrix.bin: zero dimension (lsize={lsize}, rsize={rsize})");
        }
        let count = lsize
            .checked_mul(rsize)
            .context("matrix.bin: dimension overflow")?;
        let cost_bytes = count
            .checked_mul(2)
            .context("matrix.bin: size overflow")?;
        let expected = 4usize
            .checked_add(cost_bytes)
            .context("matrix.bin: size overflow")?;
        if expected != bytes.len() {
            bail!(
                "matrix.bin: size mismatch (dims={lsize}x{rsize}, len={}, expected={expected})",
                bytes.len()
            );
        }
        Ok(Self { bytes, lsize, rsize })
    }

    /// Cost of connecting a left node with right-context attribute `rc_attr` to a right node
    /// with left-context attribute `lc_attr`. Index is `rc + lsize * lc`, so bounds are
    /// `rc < lsize` and `lc < rsize`.
    #[inline]
    fn transition_cost(&self, rc_attr: u16, lc_attr: u16) -> Result<i32> {
        let rc = rc_attr as usize;
        let lc = lc_attr as usize;
        if rc >= self.lsize || lc >= self.rsize {
            bail!(
                "matrix.bin: out of range (rc={rc}, lc={lc}) for lsize={} rsize={}",
                self.lsize,
                self.rsize
            );
        }
        let idx = lc
            .checked_mul(self.lsize)
            .and_then(|v| v.checked_add(rc))
            .context("matrix.bin: index overflow")?;
        let off = idx
            .checked_mul(2)
            .and_then(|v| 4usize.checked_add(v))
            .context("matrix.bin: offset overflow")?;
        Ok(read_i16(&self.bytes, off)? as i32)
    }
}

#[derive(Clone, Copy)]
struct LatticeNode {
    rc_attr: u16,
    cost: i64,
    prev: Option<usize>,
    lattice_start: usize,
    lattice_end: usize,
    surface_start: usize,
    surface_len: usize,
}

#[derive(Clone, Copy)]
struct CreatedNode {
    lc_attr: u16,
    rc_attr: u16,
    wcost: i32,
    surface_start: usize,
    surface_len: usize,
    rlength: usize,
}

/// Read-only memory-mapped MeCab 102 Viterbi segmenter.
///
/// All mapped dictionary files MUST remain immutable while this segmenter is alive.
struct MeCabSegmenter {
    sys: BinaryDictionary,
    matrix: ConnectionMatrix,
    chars: CharProperty,
    unk_tokens: Vec<Vec<Token>>,
    space_info: CharInfo,
}

/// Resolve the EOS connection from the bucket of nodes ending exactly at byte `n`.
///
/// A complete path must reach `end_nodes[n]`; falling back to the farthest non-empty bucket
/// would silently truncate trailing text, so an empty EOS bucket is a hard error.
fn resolve_eos(
    end_nodes: &[Vec<usize>],
    n: usize,
    arena: &[LatticeNode],
    matrix: &ConnectionMatrix,
) -> Result<usize> {
    let eos_nodes = end_nodes
        .get(n)
        .with_context(|| format!("MeCab Viterbi: disconnected lattice: missing EOS bucket {n}"))?;
    if eos_nodes.is_empty() {
        bail!(
            "MeCab Viterbi: disconnected lattice: no path reaches EOS at byte {n} (refusing to truncate trailing text)"
        );
    }
    let mut eos_cost = i64::MAX;
    let mut eos_prev = None;
    for &ln in eos_nodes {
        let l = arena
            .get(ln)
            .with_context(|| format!("MeCab Viterbi: EOS predecessor node {ln} out of bounds"))?;
        let tc = matrix.transition_cost(l.rc_attr, 0)? as i64;
        let cost = l
            .cost
            .checked_add(tc)
            .context("MeCab Viterbi: EOS cost overflow")?;
        if cost < eos_cost {
            eos_cost = cost;
            eos_prev = Some(ln);
        }
    }
    eos_prev.context("MeCab Viterbi: disconnected lattice: EOS has no reachable predecessor")
}

impl MeCabSegmenter {
    fn open(dir: &Path) -> Result<Self> {
        let sys = BinaryDictionary::open(&dir.join("sys.dic"), 0, "sys.dic")?;
        let unk = BinaryDictionary::open(&dir.join("unk.dic"), 2, "unk.dic")?;
        let matrix = ConnectionMatrix::open(&dir.join("matrix.bin"))?;
        let chars = CharProperty::open(&dir.join("char.bin"))?;
        if sys.lsize as usize != matrix.lsize || sys.rsize as usize != matrix.rsize {
            bail!(
                "sys.dic ({}x{}) != matrix.bin ({}x{})",
                sys.lsize,
                sys.rsize,
                matrix.lsize,
                matrix.rsize
            );
        }
        if unk.lsize != sys.lsize || unk.rsize != sys.rsize {
            bail!(
                "unk.dic ({}x{}) != sys.dic ({}x{})",
                unk.lsize,
                unk.rsize,
                sys.lsize,
                sys.rsize
            );
        }
        sys.validate_token_attrs(matrix.lsize, matrix.rsize, "sys.dic")?;
        unk.validate_token_attrs(matrix.lsize, matrix.rsize, "unk.dic")?;
        let mut unk_tokens = Vec::with_capacity(chars.categories.len());
        for name in &chars.categories {
            let val = unk
                .exact_match_search(name.as_bytes())?
                .with_context(|| format!("unk.dic missing category '{name}'"))?;
            let start = (val >> 8) as usize;
            let count = (val & 0xff) as usize;
            let mut row = Vec::with_capacity(count);
            for k in 0..count {
                let tok_idx = start
                    .checked_add(k)
                    .with_context(|| format!("unk.dic category '{name}' token index overflow"))?;
                row.push(
                    unk.token(tok_idx)
                        .with_context(|| format!("unk.dic category '{name}' token {tok_idx}"))?,
                );
            }
            if row.is_empty() {
                bail!("unk.dic category '{name}' has zero tokens");
            }
            unk_tokens.push(row);
        }
        let (space_info, _) = chars.char_info_at(b" ", 0)?;
        Ok(Self {
            sys,
            matrix,
            chars,
            unk_tokens,
            space_info,
        })
    }

    fn tokenize_surfaces<'a>(&self, text: &'a str) -> Result<Vec<&'a str>> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        // Precompute UTF-8 char-boundary flags once (`is_char_boundary` is O(1)).
        let boundaries: Vec<bool> = (0..=n).map(|i| text.is_char_boundary(i)).collect();
        let mut arena: Vec<LatticeNode> = vec![LatticeNode {
            rc_attr: 0,
            cost: 0,
            prev: None,
            lattice_start: 0,
            lattice_end: 0,
            surface_start: 0,
            surface_len: 0,
        }];
        let mut end_nodes: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        end_nodes[0].push(0);

        for pos in 0..n {
            if end_nodes[pos].is_empty() || !boundaries.get(pos).copied().unwrap_or(false) {
                continue;
            }
            // Buckets are built with `push`; reverse each bucket once here to preserve the
            // previous newest-first candidate order without O(k^2) `insert(0, ..)` shifts.
            end_nodes[pos].reverse();
            let candidates = self.lookup(bytes, &boundaries, pos)?;
            let lnodes = end_nodes[pos].clone();
            for node in candidates {
                if node.rlength == 0 || node.surface_len == 0 {
                    continue;
                }
                let surface_end = node
                    .surface_start
                    .checked_add(node.surface_len)
                    .context("MeCab Viterbi: surface end overflow")?;
                if surface_end > n
                    || !boundaries.get(node.surface_start).copied().unwrap_or(false)
                    || !boundaries.get(surface_end).copied().unwrap_or(false)
                {
                    continue;
                }
                let end_pos = pos
                    .checked_add(node.rlength)
                    .context("MeCab Viterbi: node end overflow")?;
                if end_pos > n || !boundaries.get(end_pos).copied().unwrap_or(false) {
                    continue;
                }
                let mut best_cost = i64::MAX;
                let mut best_prev = None;
                for &ln in &lnodes {
                    let l = arena
                        .get(ln)
                        .with_context(|| format!("MeCab Viterbi: predecessor node {ln} out of bounds"))?;
                    let tc = self.matrix.transition_cost(l.rc_attr, node.lc_attr)? as i64;
                    let cost = l
                        .cost
                        .checked_add(tc)
                        .and_then(|v| v.checked_add(node.wcost as i64))
                        .context("MeCab Viterbi: node cost overflow")?;
                    if cost < best_cost {
                        best_cost = cost;
                        best_prev = Some(ln);
                    }
                }
                let Some(prev) = best_prev else {
                    continue;
                };
                let idx = arena.len();
                arena.push(LatticeNode {
                    rc_attr: node.rc_attr,
                    cost: best_cost,
                    prev: Some(prev),
                    lattice_start: pos,
                    lattice_end: end_pos,
                    surface_start: node.surface_start,
                    surface_len: node.surface_len,
                });
                end_nodes[end_pos].push(idx);
            }
        }

        end_nodes[n].reverse();
        let mut cur = resolve_eos(&end_nodes, n, &arena, &self.matrix)?;
        let mut out: Vec<&'a str> = Vec::new();
        let mut expected_end = n;
        let mut steps = 0usize;
        loop {
            if cur == 0 {
                if arena.first().map(|n| n.prev.is_some()).unwrap_or(true) {
                    bail!("MeCab Viterbi: BOS node corrupted");
                }
                break;
            }
            if steps >= arena.len() {
                bail!("MeCab Viterbi: backtrack exceeded arena length (cycle detected)");
            }
            steps += 1;
            let nd = *arena
                .get(cur)
                .with_context(|| format!("MeCab Viterbi: broken prev link to node {cur}"))?;
            if nd.lattice_end != expected_end {
                bail!(
                    "MeCab Viterbi: non-contiguous lattice path: node ends at {}, expected {expected_end}",
                    nd.lattice_end
                );
            }
            let s = nd.surface_start;
            let e = s
                .checked_add(nd.surface_len)
                .context("MeCab Viterbi: surface end overflow")?;
            if s > e || e > n {
                bail!("MeCab Viterbi: surface range {s}..{e} out of bounds for {n}");
            }
            if !boundaries.get(s).copied().unwrap_or(false)
                || !boundaries.get(e).copied().unwrap_or(false)
            {
                bail!("MeCab Viterbi: surface range {s}..{e} is not on UTF-8 char boundaries");
            }
            let surface = text
                .get(s..e)
                .with_context(|| format!("MeCab Viterbi: invalid surface slice {s}..{e}"))?;
            if e > s {
                out.push(surface);
            }
            expected_end = nd.lattice_start;
            match nd.prev {
                Some(p) => {
                    if p >= arena.len() {
                        bail!("MeCab Viterbi: prev link {p} out of arena bounds");
                    }
                    cur = p;
                }
                None => bail!(
                    "MeCab Viterbi: broken chain: node {cur} has no predecessor (must terminate at BOS)"
                ),
            }
        }
        if expected_end != 0 {
            bail!("MeCab Viterbi: path starts at byte {expected_end}, expected 0 (BOS)");
        }
        out.reverse();
        Ok(out)
    }

    fn lookup(&self, bytes: &[u8], boundaries: &[bool], begin: usize) -> Result<Vec<CreatedNode>> {
        let n = bytes.len();
        if begin >= n || !boundaries.get(begin).copied().unwrap_or(false) {
            return Ok(Vec::new());
        }
        let mut end = n.min(begin.saturating_add(65535));
        while end > begin && !boundaries.get(end).copied().unwrap_or(false) {
            end -= 1;
        }
        if begin >= end {
            return Ok(Vec::new());
        }
        let (begin2, cinfo, mblen, _) =
            self.chars.seek_to_other_type(bytes, begin, end, self.space_info)?;
        if begin2 > end || !boundaries.get(begin2).copied().unwrap_or(false) {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        if begin2 < end {
            let key = bytes
                .get(begin2..end)
                .with_context(|| format!("MeCab lookup: key slice {begin2}..{end} out of bounds"))?;
            for (val, mlen) in self.sys.common_prefix_search(key)? {
                if mlen == 0 {
                    continue;
                }
                let cand_end = begin2
                    .checked_add(mlen)
                    .context("MeCab lookup: candidate end overflow")?;
                if cand_end > end || !boundaries.get(cand_end).copied().unwrap_or(false) {
                    continue;
                }
                let rlength = begin2
                    .checked_sub(begin)
                    .and_then(|v| v.checked_add(mlen))
                    .context("MeCab lookup: candidate rlength overflow")?;
                let tstart = (val >> 8) as usize;
                let cnt = (val & 0xff) as usize;
                for j in 0..cnt {
                    let tok_idx = tstart
                        .checked_add(j)
                        .context("MeCab lookup: token index overflow")?;
                    let t = self.sys.token(tok_idx)?;
                    out.push(CreatedNode {
                        lc_attr: t.lc_attr,
                        rc_attr: t.rc_attr,
                        wcost: t.wcost as i32,
                        surface_start: begin2,
                        surface_len: mlen,
                        rlength,
                    });
                }
            }
        }
        if !out.is_empty() && !cinfo.invoke {
            out.reverse();
            return Ok(out);
        }
        let default_type = cinfo.default_type as usize;
        let unk_row = self
            .unk_tokens
            .get(default_type)
            .with_context(|| format!("unknown char category {default_type}"))?;
        let push_unk = |b3: usize, dst: &mut Vec<CreatedNode>| -> Result<()> {
            if b3 < begin2 || b3 > n {
                return Ok(());
            }
            if !boundaries.get(begin2).copied().unwrap_or(false)
                || !boundaries.get(b3).copied().unwrap_or(false)
            {
                return Ok(());
            }
            let surface_len = b3
                .checked_sub(begin2)
                .context("MeCab lookup: unknown surface length underflow")?;
            let rlength = b3
                .checked_sub(begin)
                .context("MeCab lookup: unknown rlength underflow")?;
            if surface_len == 0 || rlength == 0 {
                return Ok(());
            }
            for t in unk_row {
                dst.push(CreatedNode {
                    lc_attr: t.lc_attr,
                    rc_attr: t.rc_attr,
                    wcost: t.wcost as i32,
                    surface_start: begin2,
                    surface_len,
                    rlength,
                });
            }
            Ok(())
        };
        let mut begin3 = begin2
            .checked_add(mblen)
            .context("MeCab lookup: begin3 overflow")?;
        let mut group_begin3 = None;
        if begin3 > end {
            push_unk(begin3, &mut out)?;
        } else {
            if cinfo.group {
                let tmp = begin3;
                let (g_end, _, _, clen) =
                    self.chars.seek_to_other_type(bytes, begin3, end, cinfo)?;
                begin3 = g_end;
                if clen <= MAX_UNK_GROUPING_SIZE {
                    push_unk(begin3, &mut out)?;
                }
                group_begin3 = Some(begin3);
                begin3 = tmp;
            }
            for _ in 1..=cinfo.length as usize {
                if begin3 > end {
                    break;
                }
                if group_begin3 == Some(begin3) {
                    continue;
                }
                push_unk(begin3, &mut out)?;
                if begin3 >= end {
                    break;
                }
                let (next_ci, next_mblen) = self.chars.char_info_at(bytes, begin3)?;
                if next_mblen == 0 || !cinfo.is_kind_of(next_ci) {
                    break;
                }
                begin3 = begin3
                    .checked_add(next_mblen)
                    .context("MeCab lookup: begin3 overflow")?;
            }
            if out.is_empty() {
                push_unk(begin3, &mut out)?;
            }
        }
        out.reverse();
        Ok(out)
    }
}

/// Auto-discover a MeCab 102 binary dictionary directory (`INDEX_TTS_JA_DIC` or model dir).
pub fn discover_ja_dic_dir(model_dir: Option<&Path>) -> Option<PathBuf> {
    let env_dir = std::env::var_os("INDEX_TTS_JA_DIC").map(PathBuf::from);
    discover_ja_dic_dir_inner(model_dir, env_dir)
}

fn discover_ja_dic_dir_inner(model_dir: Option<&Path>, env_dir: Option<PathBuf>) -> Option<PathBuf> {
    let valid = |p: &Path| {
        p.join("sys.dic").is_file()
            && p.join("unk.dic").is_file()
            && p.join("matrix.bin").is_file()
            && p.join("char.bin").is_file()
    };
    if let Some(p) = env_dir {
        if valid(&p) {
            return Some(p);
        }
        eprintln!(
            "[warn] INDEX_TTS_JA_DIC={} is missing MeCab dictionary files (need sys.dic, unk.dic, matrix.bin, char.bin); not falling back to model directory",
            p.display()
        );
        return None;
    }
    if let Some(dir) = model_dir {
        for name in ["unidic", "unidic-lite", "ja_dict", "dicdir"] {
            let p = dir.join(name);
            if valid(&p) {
                return Some(p);
            }
        }
    }
    None
}

/// Japanese word-space segmenter (`MeCab` when dictionary is available, pure-Rust script/particle fallback otherwise).
pub struct JaSegmenter {
    mecab: Option<MeCabSegmenter>,
    explicit_dic_invalid: bool,
    warned_runtime: AtomicBool,
}

impl JaSegmenter {
    pub fn load(dic_dir: Option<&Path>) -> Self {
        let env_dir = std::env::var_os("INDEX_TTS_JA_DIC").map(PathBuf::from);
        Self::load_inner(dic_dir, env_dir)
    }

    fn load_inner(dic_dir: Option<&Path>, env_dir: Option<PathBuf>) -> Self {
        // An explicitly set env var always wins: if it is invalid we must not silently fall
        // back to the model directory dictionary.
        let explicit_env = env_dir.is_some();
        let effective = env_dir.as_deref().or(dic_dir);
        let mut explicit_dic_invalid = false;
        let mecab = effective.and_then(|d| match MeCabSegmenter::open(d) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!(
                    "[warn] failed to load MeCab dictionary {}: {e:#}; using built-in JA segmenter",
                    d.display()
                );
                explicit_dic_invalid = explicit_env;
                None
            }
        });
        Self {
            mecab,
            explicit_dic_invalid,
            warned_runtime: AtomicBool::new(false),
        }
    }

    pub fn has_mecab_dict(&self) -> bool {
        self.mecab.is_some()
    }

    /// True when `INDEX_TTS_JA_DIC` was explicitly set but the dictionary failed to load.
    pub fn explicit_ja_dic_invalid(&self) -> bool {
        self.explicit_dic_invalid
    }

    /// Segment Japanese text into space-separated words while preserving existing ASCII space runs.
    pub fn segment(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + text.len() / 3);
        let mut i = 0usize;
        let bytes = text.as_bytes();
        while i < bytes.len() {
            if bytes[i] == b' ' {
                let start = i;
                while i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
                out.push_str(&text[start..i]);
            } else {
                let start = i;
                while i < bytes.len() && bytes[i] != b' ' {
                    i += 1;
                }
                let piece = &text[start..i];
                if let Some(ref m) = self.mecab {
                    match m.tokenize_surfaces(piece) {
                        Ok(toks) if !toks.is_empty() => out.push_str(&toks.join(" ")),
                        Ok(_) => out.push_str(&fallback_segment(piece)),
                        Err(e) => {
                            if !self.warned_runtime.fetch_or(true, Ordering::Relaxed) {
                                eprintln!(
                                    "[warn] MeCab segmentation failed ({e:#}); falling back to built-in JA segmenter for affected pieces"
                                );
                            }
                            out.push_str(&fallback_segment(piece));
                        }
                    }
                } else {
                    out.push_str(&fallback_segment(piece));
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Kanji,
    Hira,
    Kata,
    Ascii,
    Punct,
    Other,
}

fn char_class(c: char) -> CharClass {
    match c {
        '\u{3005}' | '\u{3400}'..='\u{9fff}' => CharClass::Kanji,
        '\u{3040}'..='\u{309f}' => CharClass::Hira,
        '\u{30a0}'..='\u{30ff}' => CharClass::Kata,
        c if c.is_ascii_alphanumeric() => CharClass::Ascii,
        ',' | '.' | '!' | '?' | '-' | '\'' | '…' | '、' | '。' | '！' | '？' | '「' | '」' => {
            CharClass::Punct
        }
        _ => CharClass::Other,
    }
}

const PARTICLES: &[&str] = &[
    "から", "まで", "より", "ので", "のに", "けど", "です", "ます", "ました", "ません", "でした",
    "は", "が", "を", "に", "で", "と", "も", "の", "へ", "や", "か", "ね", "よ",
];

fn fallback_segment(piece: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut prev_cls: Option<CharClass> = None;

    for ch in piece.chars() {
        let cls = char_class(ch);
        let split = match (prev_cls, cls) {
            (None, _) => false,
            (_, CharClass::Punct) | (Some(CharClass::Punct), _) => true,
            (Some(a), b) if a == b => false,
            // Keep okurigana attached to kanji stems (e.g. 見る / 伸ばした).
            (Some(CharClass::Kanji), CharClass::Hira) => false,
            _ => true,
        };
        if split && !cur.is_empty() {
            push_split_particles(&cur, &mut tokens);
            cur.clear();
        }
        cur.push(ch);
        prev_cls = Some(cls);
    }
    if !cur.is_empty() {
        push_split_particles(&cur, &mut tokens);
    }
    tokens.join(" ")
}

fn push_split_particles(chunk: &str, out: &mut Vec<String>) {
    if chunk.chars().count() >= 3 {
        if let Some(p) = PARTICLES.iter().find(|&&p| chunk.ends_with(p) && chunk.len() > p.len()) {
            let stem = &chunk[..chunk.len() - p.len()];
            out.push(stem.to_string());
            out.push((*p).to_string());
            return;
        }
    }
    out.push(chunk.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static TEST_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

    const CAT_DEFAULT: u8 = 0;
    const CAT_SPACE: u8 = 1;

    /// Synthetic dictionary directory under `target/test-ja-seg-<unique>`, removed on drop.
    struct TempDicDir {
        path: PathBuf,
    }

    impl TempDicDir {
        fn new(tag: &str) -> Self {
            let unique = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!(
                    "test-ja-seg-{}-{}-{}",
                    std::process::id(),
                    tag,
                    unique
                ));
            fs::create_dir_all(&path).expect("create test dictionary directory");
            Self { path }
        }
    }

    impl Drop for TempDicDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[derive(Default)]
    struct TrieNode {
        children: BTreeMap<u8, usize>,
        value: Option<u32>,
    }

    /// Minimal Darts double-array builder matching `common_prefix_search` / `exact_match_search`.
    ///
    /// Root base is 1; each node owns a disjoint 257-unit block (`self` slot at `base`, child
    /// slots at `base + byte + 1`). Terminal nodes store `-(value + 1)` in their self slot with
    /// `check == base`.
    struct TrieBuilder {
        nodes: Vec<TrieNode>,
    }

    impl TrieBuilder {
        fn new() -> Self {
            Self {
                nodes: vec![TrieNode::default()],
            }
        }

        fn insert(&mut self, key: &[u8], value: u32) {
            let mut cur = 0usize;
            for &byte in key {
                let next = if let Some(&n) = self.nodes[cur].children.get(&byte) {
                    n
                } else {
                    let n = self.nodes.len();
                    self.nodes.push(TrieNode::default());
                    self.nodes[cur].children.insert(byte, n);
                    n
                };
                cur = next;
            }
            self.nodes[cur].value = Some(value);
        }

        fn build(&self) -> Vec<u8> {
            let mut bases = vec![0usize; self.nodes.len()];
            bases[0] = 1;
            let mut next_free = 1usize + 257;
            let mut order = vec![0usize];
            let mut i = 0usize;
            while i < order.len() {
                let node = order[i];
                i += 1;
                for &child in self.nodes[node].children.values() {
                    bases[child] = next_free;
                    next_free += 257;
                    order.push(child);
                }
            }
            let mut units = vec![(0i32, 0u32); next_free];
            // Unit 0 stores the root node base.
            units[0] = (1i32, 0u32);
            for (node_idx, node) in self.nodes.iter().enumerate() {
                let base = bases[node_idx];
                if let Some(value) = node.value {
                    let encoded = -(value as i64) - 1;
                    let encoded_i32 = i32::try_from(encoded).expect("leaf value exceeds i32");
                    units[base] = (encoded_i32, base as u32);
                }
                for (&byte, &child) in &node.children {
                    let slot = base + byte as usize + 1;
                    units[slot] = (bases[child] as i32, base as u32);
                }
            }
            let mut out = Vec::with_capacity(units.len() * 8);
            for (base, check) in units {
                out.extend_from_slice(&base.to_le_bytes());
                out.extend_from_slice(&check.to_le_bytes());
            }
            out
        }
    }

    #[derive(Clone, Copy)]
    struct TokenSpec {
        lc: u16,
        rc: u16,
        wcost: i16,
    }

    fn token_spec(lc: u16, rc: u16, wcost: i16) -> TokenSpec {
        TokenSpec { lc, rc, wcost }
    }

    struct DicSpec {
        dic_type: u32,
        lsize: u16,
        rsize: u16,
        tokens: Vec<TokenSpec>,
        entries: Vec<(Vec<u8>, u32)>,
    }

    fn build_dic(spec: &DicSpec) -> Vec<u8> {
        let mut trie = TrieBuilder::new();
        for (key, value) in &spec.entries {
            trie.insert(key, *value);
        }
        let da = trie.build();
        let dsize = da.len();
        let tsize = spec.tokens.len() * 16;
        let total = HEADER_SIZE + dsize + tsize;
        let mut bytes = vec![0u8; total];
        let magic = (total as u32) ^ DIC_MAGIC_XOR;
        bytes[0..4].copy_from_slice(&magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&DIC_VERSION.to_le_bytes());
        bytes[8..12].copy_from_slice(&spec.dic_type.to_le_bytes());
        bytes[12..16].copy_from_slice(&(spec.tokens.len() as u32).to_le_bytes());
        bytes[16..20].copy_from_slice(&(spec.lsize as u32).to_le_bytes());
        bytes[20..24].copy_from_slice(&(spec.rsize as u32).to_le_bytes());
        bytes[24..28].copy_from_slice(&(dsize as u32).to_le_bytes());
        bytes[28..32].copy_from_slice(&(tsize as u32).to_le_bytes());
        bytes[32..36].copy_from_slice(&0u32.to_le_bytes());
        bytes[40..45].copy_from_slice(b"UTF-8");
        bytes[HEADER_SIZE..HEADER_SIZE + dsize].copy_from_slice(&da);
        let tok_off = HEADER_SIZE + dsize;
        for (i, token) in spec.tokens.iter().enumerate() {
            let off = tok_off + i * 16;
            bytes[off..off + 2].copy_from_slice(&token.lc.to_le_bytes());
            bytes[off + 2..off + 4].copy_from_slice(&token.rc.to_le_bytes());
            bytes[off + 6..off + 8].copy_from_slice(&token.wcost.to_le_bytes());
        }
        bytes
    }

    fn build_matrix(lsize: u16, rsize: u16, costs: &[i16]) -> Vec<u8> {
        assert_eq!(costs.len(), lsize as usize * rsize as usize);
        let mut bytes = Vec::with_capacity(4 + costs.len() * 2);
        bytes.extend_from_slice(&lsize.to_le_bytes());
        bytes.extend_from_slice(&rsize.to_le_bytes());
        for &cost in costs {
            bytes.extend_from_slice(&cost.to_le_bytes());
        }
        bytes
    }

    fn char_info_raw(
        type_mask: u32,
        default_type: u8,
        length: u8,
        group: bool,
        invoke: bool,
    ) -> u32 {
        (type_mask & 0x3_ffff)
            | (((default_type as u32) & 0xff) << 18)
            | (((length as u32) & 0xf) << 26)
            | ((group as u32) << 30)
            | ((invoke as u32) << 31)
    }

    fn build_char_bin(categories: &[&str], map_overrides: &[(u32, u32)]) -> Vec<u8> {
        let csize = categories.len();
        let names_size = csize * 32;
        let map_off = 4 + names_size;
        let total = map_off + 4 * 0xffff;
        let mut bytes = vec![0u8; total];
        bytes[0..4].copy_from_slice(&(csize as u32).to_le_bytes());
        for (i, name) in categories.iter().enumerate() {
            let off = 4 + i * 32;
            bytes[off..off + name.len()].copy_from_slice(name.as_bytes());
        }
        let default_raw = char_info_raw(1, CAT_DEFAULT, 1, false, false);
        for i in 0..0xffff {
            let off = map_off + i * 4;
            bytes[off..off + 4].copy_from_slice(&default_raw.to_le_bytes());
        }
        for &(cp, raw) in map_overrides {
            let off = map_off + cp as usize * 4;
            bytes[off..off + 4].copy_from_slice(&raw.to_le_bytes());
        }
        bytes
    }

    fn basic_sys_spec() -> DicSpec {
        DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0), token_spec(0, 0, 0)],
            entries: vec![
                ("日本".as_bytes().to_vec(), 1),
                ("語".as_bytes().to_vec(), (1u32 << 8) | 1),
            ],
        }
    }

    fn basic_unk_spec() -> DicSpec {
        DicSpec {
            dic_type: 2,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0), token_spec(0, 0, 0)],
            entries: vec![
                ("DEFAULT".as_bytes().to_vec(), 1),
                ("SPACE".as_bytes().to_vec(), (1u32 << 8) | 1),
            ],
        }
    }

    fn write_basic_dict(dir: &Path) {
        fs::write(dir.join("sys.dic"), build_dic(&basic_sys_spec())).unwrap();
        fs::write(dir.join("unk.dic"), build_dic(&basic_unk_spec())).unwrap();
        fs::write(dir.join("matrix.bin"), build_matrix(2, 2, &[0, 0, 0, 0])).unwrap();
        let space_raw = char_info_raw(2, CAT_SPACE, 1, false, false);
        fs::write(
            dir.join("char.bin"),
            build_char_bin(&["DEFAULT", "SPACE"], &[(0x20, space_raw)]),
        )
        .unwrap();
    }

    fn test_segmenter(mecab: MeCabSegmenter) -> JaSegmenter {
        JaSegmenter {
            mecab: Some(mecab),
            explicit_dic_invalid: false,
            warned_runtime: AtomicBool::new(false),
        }
    }

    #[test]
    fn fallback_segmenter_splits_scripts_and_punct() {
        let seg = JaSegmenter {
            mecab: None,
            explicit_dic_invalid: false,
            warned_runtime: AtomicBool::new(false),
        };
        assert!(!seg.has_mecab_dict());
        let out = seg.segment("翻訳ツールのおかげで,外国のサイトも見る.");
        assert!(out.contains("翻訳 ツール"), "{out}");
        assert!(out.contains("外国 の サイト"), "{out}");
        assert!(out.ends_with(" ."), "{out}");
        // Existing spaces preserved verbatim.
        assert_eq!(seg.segment("a  b"), "a  b");
    }

    #[test]
    fn synthetic_dict_parses_and_segments() {
        let tmp = TempDicDir::new("basic");
        write_basic_dict(&tmp.path);
        let mecab = MeCabSegmenter::open(&tmp.path).expect("open synthetic dict");
        assert_eq!(
            mecab.tokenize_surfaces("日本語").unwrap(),
            vec!["日本", "語"]
        );
        assert_eq!(mecab.tokenize_surfaces("あ").unwrap(), vec!["あ"]);
        assert!(mecab.tokenize_surfaces("").unwrap().is_empty());

        let seg = test_segmenter(mecab);
        assert!(seg.has_mecab_dict());
        assert!(!seg.explicit_ja_dic_invalid());
        assert_eq!(seg.segment("日本語"), "日本 語");
        // Existing ASCII space runs are preserved verbatim.
        assert_eq!(seg.segment("日本語  日本語"), "日本 語  日本 語");
    }

    #[test]
    fn matrix_non_square_bounds_and_size_checks() {
        let tmp = TempDicDir::new("matrix");
        let path = tmp.path.join("matrix.bin");
        // Index is rc + lsize * lc with lsize=2, rsize=3.
        let costs = [10i16, 20, 30, 40, 50, 60];
        fs::write(&path, build_matrix(2, 3, &costs)).unwrap();
        let mat = ConnectionMatrix::open(&path).unwrap();
        assert_eq!(mat.transition_cost(0, 0).unwrap(), 10);
        assert_eq!(mat.transition_cost(1, 0).unwrap(), 20);
        assert_eq!(mat.transition_cost(0, 1).unwrap(), 30);
        assert_eq!(mat.transition_cost(1, 2).unwrap(), 60);
        // Bounds are rc < lsize and lc < rsize (not the previously swapped check).
        assert_eq!(mat.transition_cost(0, 2).unwrap(), 50);
        assert!(mat.transition_cost(2, 0).is_err());
        assert!(mat.transition_cost(0, 3).is_err());
        assert!(mat.transition_cost(2, 2).is_err());
        drop(mat);

        let valid = build_matrix(2, 3, &costs);
        fs::write(&path, &valid[..12]).unwrap();
        assert!(ConnectionMatrix::open(&path).is_err());
        let mut oversized = valid.clone();
        oversized.push(0);
        fs::write(&path, oversized).unwrap();
        assert!(ConnectionMatrix::open(&path).is_err());
        let mut zero_dims = Vec::new();
        zero_dims.extend_from_slice(&0u16.to_le_bytes());
        zero_dims.extend_from_slice(&3u16.to_le_bytes());
        fs::write(&path, zero_dims).unwrap();
        assert!(ConnectionMatrix::open(&path).is_err());
    }

    #[test]
    fn non_square_dict_dimensions_and_token_attrs_are_consistent() {
        let tmp = TempDicDir::new("nonsquare");
        let space_raw = char_info_raw(2, CAT_SPACE, 1, false, false);
        let char_bytes = build_char_bin(&["DEFAULT", "SPACE"], &[(0x20, space_raw)]);
        fs::write(tmp.path.join("char.bin"), char_bytes).unwrap();
        fs::write(tmp.path.join("matrix.bin"), build_matrix(2, 3, &[0; 6])).unwrap();
        let unk = DicSpec {
            dic_type: 2,
            lsize: 2,
            rsize: 3,
            tokens: vec![token_spec(2, 1, 0)],
            entries: vec![
                ("DEFAULT".as_bytes().to_vec(), 1),
                ("SPACE".as_bytes().to_vec(), 1),
            ],
        };
        fs::write(tmp.path.join("unk.dic"), build_dic(&unk)).unwrap();
        let sys = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 3,
            tokens: vec![token_spec(2, 1, 0)],
            entries: vec![("日本".as_bytes().to_vec(), 1)],
        };
        fs::write(tmp.path.join("sys.dic"), build_dic(&sys)).unwrap();
        let mecab = MeCabSegmenter::open(&tmp.path).expect("non-square dict must open");
        assert_eq!(mecab.tokenize_surfaces("日本").unwrap(), vec!["日本"]);
        drop(mecab);

        // lc_attr must be < rsize (3); rc_attr must be < lsize (2).
        let bad_lc = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 3,
            tokens: vec![token_spec(3, 1, 0)],
            entries: vec![("日本".as_bytes().to_vec(), 1)],
        };
        fs::write(tmp.path.join("sys.dic"), build_dic(&bad_lc)).unwrap();
        assert!(MeCabSegmenter::open(&tmp.path).is_err());
        let bad_rc = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 3,
            tokens: vec![token_spec(2, 2, 0)],
            entries: vec![("日本".as_bytes().to_vec(), 1)],
        };
        fs::write(tmp.path.join("sys.dic"), build_dic(&bad_rc)).unwrap();
        assert!(MeCabSegmenter::open(&tmp.path).is_err());
    }

    #[test]
    fn binary_dictionary_rejects_corrupt_headers() {
        let tmp = TempDicDir::new("baddic");
        let valid = build_dic(&DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![("日本".as_bytes().to_vec(), 1)],
        });
        let path = tmp.path.join("sys.dic");
        fs::write(&path, &valid).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_ok());
        assert!(BinaryDictionary::open(&path, 2, "unk.dic").is_err());

        let mut bad = valid.clone();
        bad[0] ^= 0xff;
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        let mut bad = valid.clone();
        bad[4..8].copy_from_slice(&101u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        let mut bad = valid.clone();
        bad[24..28].copy_from_slice(&12u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        let mut bad = valid.clone();
        bad[28..32].copy_from_slice(&12u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        let mut bad = valid.clone();
        bad[32..36].copy_from_slice(&8u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        let mut bad = valid.clone();
        let huge = ((valid.len() + 7) & !7) as u32;
        bad[24..28].copy_from_slice(&huge.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        let mut bad = valid.clone();
        bad[40..72].fill(0);
        bad[40..49].copy_from_slice(b"Shift_JIS");
        fs::write(&path, &bad).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());

        fs::write(&path, &valid[..40]).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());
        fs::write(&path, &valid[..valid.len() - 4]).unwrap();
        assert!(BinaryDictionary::open(&path, 0, "sys.dic").is_err());
    }

    #[test]
    fn char_property_mmap_and_truncated_validation() {
        let tmp = TempDicDir::new("charbin");
        let path = tmp.path.join("char.bin");
        let valid = build_char_bin(
            &["DEFAULT", "SPACE"],
            &[(0x20, char_info_raw(2, CAT_SPACE, 1, false, false))],
        );
        fs::write(&path, &valid).unwrap();
        let chars = CharProperty::open(&path).unwrap();
        assert_eq!(chars.categories, vec!["DEFAULT".to_string(), "SPACE".to_string()]);
        let (info, len) = chars.char_info_at("あ".as_bytes(), 0).unwrap();
        assert_eq!(len, 3);
        assert_eq!(info.default_type, CAT_DEFAULT);
        let (space, len) = chars.char_info_at(b" ", 0).unwrap();
        assert_eq!(len, 1);
        assert_eq!(space.default_type, CAT_SPACE);
        drop(chars);

        fs::write(&path, &valid[..100]).unwrap();
        assert!(CharProperty::open(&path).is_err());
        let mut bad = valid.clone();
        bad[0..4].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(CharProperty::open(&path).is_err());
    }

    #[test]
    fn unk_dictionary_missing_category_and_bad_header() {
        let tmp = TempDicDir::new("badunk");
        write_basic_dict(&tmp.path);
        assert!(MeCabSegmenter::open(&tmp.path).is_ok());

        let missing = DicSpec {
            dic_type: 2,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![("DEFAULT".as_bytes().to_vec(), 1)],
        };
        fs::write(tmp.path.join("unk.dic"), build_dic(&missing)).unwrap();
        let err = MeCabSegmenter::open(&tmp.path)
            .err()
            .expect("missing category must fail");
        assert!(format!("{err:#}").contains("SPACE"), "{err:#}");

        let wrong_type = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![
                ("DEFAULT".as_bytes().to_vec(), 1),
                ("SPACE".as_bytes().to_vec(), 1),
            ],
        };
        fs::write(tmp.path.join("unk.dic"), build_dic(&wrong_type)).unwrap();
        assert!(MeCabSegmenter::open(&tmp.path).is_err());

        let bad_dims = DicSpec {
            dic_type: 2,
            lsize: 1,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0), token_spec(0, 0, 0)],
            entries: vec![
                ("DEFAULT".as_bytes().to_vec(), 1),
                ("SPACE".as_bytes().to_vec(), (1u32 << 8) | 1),
            ],
        };
        fs::write(tmp.path.join("unk.dic"), build_dic(&bad_dims)).unwrap();
        assert!(MeCabSegmenter::open(&tmp.path).is_err());

        let oob = DicSpec {
            dic_type: 2,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![
                ("DEFAULT".as_bytes().to_vec(), (1000u32 << 8) | 1),
                ("SPACE".as_bytes().to_vec(), 1),
            ],
        };
        fs::write(tmp.path.join("unk.dic"), build_dic(&oob)).unwrap();
        assert!(MeCabSegmenter::open(&tmp.path).is_err());
    }

    #[test]
    fn lookup_skips_mid_char_candidates_and_handles_invalid_bytes() {
        let tmp = TempDicDir::new("midchar");
        let mid_key = "日本".as_bytes()[..4].to_vec();
        let sys = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![(mid_key, 1)],
        };
        fs::write(tmp.path.join("sys.dic"), build_dic(&sys)).unwrap();
        fs::write(tmp.path.join("unk.dic"), build_dic(&basic_unk_spec())).unwrap();
        fs::write(tmp.path.join("matrix.bin"), build_matrix(2, 2, &[0, 0, 0, 0])).unwrap();
        let space_raw = char_info_raw(2, CAT_SPACE, 1, false, false);
        fs::write(
            tmp.path.join("char.bin"),
            build_char_bin(&["DEFAULT", "SPACE"], &[(0x20, space_raw)]),
        )
        .unwrap();
        let mecab = MeCabSegmenter::open(&tmp.path).unwrap();
        // A trie match ending mid-char is skipped; unknown fallback still covers the text.
        assert_eq!(mecab.tokenize_surfaces("日本").unwrap(), vec!["日", "本"]);
        // Crafted lookup inputs must never panic.
        assert!(mecab
            .lookup(&[0xE6, 0x97], &[true, false, false], 0)
            .unwrap()
            .is_empty());
        assert!(mecab.lookup(b"abc", &[true], 0).unwrap().is_empty());
        assert!(mecab
            .lookup(&[0xFF, 0xFE], &[true, false, false], 0)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn disconnected_lattice_errors_and_falls_back_without_truncation() {
        let tmp = TempDicDir::new("disconnected");
        let space_raw = char_info_raw(2, CAT_SPACE, 1, false, false);
        let sys = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![("日本".as_bytes().to_vec(), 1)],
        };
        fs::write(tmp.path.join("sys.dic"), build_dic(&sys)).unwrap();
        fs::write(tmp.path.join("unk.dic"), build_dic(&basic_unk_spec())).unwrap();
        fs::write(tmp.path.join("matrix.bin"), build_matrix(2, 2, &[0, 0, 0, 0])).unwrap();
        // 'X' shares the SPACE type mask, so lookup consumes it as space-like and the only
        // candidate overshoots the end; the lattice cannot reach EOS at byte 7.
        fs::write(
            tmp.path.join("char.bin"),
            build_char_bin(
                &["DEFAULT", "SPACE"],
                &[(0x20, space_raw), (0x58, space_raw)],
            ),
        )
        .unwrap();
        let mecab = MeCabSegmenter::open(&tmp.path).unwrap();
        let err = mecab
            .tokenize_surfaces("日本X")
            .err()
            .expect("disconnected lattice must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("disconnected"), "{msg}");
        assert!(msg.contains("EOS"), "{msg}");

        let seg = test_segmenter(mecab);
        assert!(!seg.warned_runtime.load(Ordering::Relaxed));
        let out = seg.segment("日本X");
        assert_eq!(out, "日本 X");
        assert!(out.ends_with('X'), "trailing text must not be truncated: {out}");
        assert!(seg.warned_runtime.load(Ordering::Relaxed));
    }

    #[test]
    fn resolve_eos_requires_path_to_end_and_does_not_truncate() {
        let tmp = TempDicDir::new("eos");
        let path = tmp.path.join("matrix.bin");
        fs::write(&path, build_matrix(1, 1, &[0])).unwrap();
        let matrix = ConnectionMatrix::open(&path).unwrap();
        let arena = vec![
            LatticeNode {
                rc_attr: 0,
                cost: 0,
                prev: None,
                lattice_start: 0,
                lattice_end: 0,
                surface_start: 0,
                surface_len: 0,
            },
            LatticeNode {
                rc_attr: 0,
                cost: 0,
                prev: Some(0),
                lattice_start: 0,
                lattice_end: 2,
                surface_start: 0,
                surface_len: 2,
            },
        ];
        let mut end_nodes = vec![Vec::new(); 4];
        end_nodes[0].push(0);
        end_nodes[2].push(1);
        let err = resolve_eos(&end_nodes, 3, &arena, &matrix).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("disconnected"), "{msg}");
        // Non-empty end_nodes[n-1] must not satisfy EOS resolution (no truncation).
        assert!(end_nodes[3].is_empty());
        assert!(resolve_eos(&end_nodes, 3, &arena, &matrix).is_err());
        let empty: Vec<Vec<usize>> = Vec::new();
        assert!(resolve_eos(&empty, 3, &arena, &matrix).is_err());
        end_nodes[3].push(1);
        assert_eq!(resolve_eos(&end_nodes, 3, &arena, &matrix).unwrap(), 1);
    }

    #[test]
    fn unknown_char_category_and_bad_leaf_token_are_clean_errors() {
        let tmp = TempDicDir::new("badcat");
        let space_raw = char_info_raw(2, CAT_SPACE, 1, false, false);
        fs::write(tmp.path.join("sys.dic"), build_dic(&basic_sys_spec())).unwrap();
        fs::write(tmp.path.join("unk.dic"), build_dic(&basic_unk_spec())).unwrap();
        fs::write(tmp.path.join("matrix.bin"), build_matrix(2, 2, &[0, 0, 0, 0])).unwrap();
        // 'あ' (U+3042) points to default_type 99, which has no unk row.
        fs::write(
            tmp.path.join("char.bin"),
            build_char_bin(
                &["DEFAULT", "SPACE"],
                &[(0x20, space_raw), (0x3042, char_info_raw(1, 99, 1, false, false))],
            ),
        )
        .unwrap();
        let mecab = MeCabSegmenter::open(&tmp.path).unwrap();
        let err = mecab
            .tokenize_surfaces("あ")
            .err()
            .expect("unknown category must error");
        assert!(format!("{err:#}").contains("unknown char category"), "{err:#}");
        drop(mecab);

        // Leaf value pointing past the token section returns a clean error from tokenize.
        let bad_leaf = DicSpec {
            dic_type: 0,
            lsize: 2,
            rsize: 2,
            tokens: vec![token_spec(0, 0, 0)],
            entries: vec![("日本".as_bytes().to_vec(), (1000u32 << 8) | 1)],
        };
        fs::write(tmp.path.join("sys.dic"), build_dic(&bad_leaf)).unwrap();
        let mecab = MeCabSegmenter::open(&tmp.path).unwrap();
        let err = mecab
            .tokenize_surfaces("日本")
            .err()
            .expect("bad leaf token index must error");
        assert!(format!("{err:#}").contains("token index"), "{err:#}");
    }

    #[test]
    fn env_discovery_and_explicit_invalid_flag() {
        let tmp = TempDicDir::new("env");
        let fixture = tmp.path.join("fixture");
        fs::create_dir_all(&fixture).unwrap();
        write_basic_dict(&fixture);
        let model_dir = tmp.path.join("model");
        let model_unidic = model_dir.join("unidic");
        fs::create_dir_all(&model_unidic).unwrap();
        for name in ["sys.dic", "unk.dic", "matrix.bin", "char.bin"] {
            fs::write(model_unidic.join(name), b"dummy").unwrap();
        }
        let invalid = tmp.path.join("invalid");
        fs::create_dir_all(&invalid).unwrap();

        {
            assert_eq!(
                discover_ja_dic_dir_inner(Some(&model_dir), None),
                Some(model_unidic.clone())
            );
            assert_eq!(discover_ja_dic_dir_inner(None, None), None);
            let seg = JaSegmenter::load_inner(Some(&fixture), None);
            assert!(seg.has_mecab_dict());
            assert!(!seg.explicit_ja_dic_invalid());
            assert_eq!(seg.segment("日本語"), "日本 語");
        }
        {
            assert_eq!(
                discover_ja_dic_dir_inner(Some(&model_dir), Some(fixture.clone())),
                Some(fixture.clone())
            );
            let seg = JaSegmenter::load_inner(None, Some(fixture.clone()));
            assert!(seg.has_mecab_dict());
            assert!(!seg.explicit_ja_dic_invalid());
        }
        {
            // Explicit invalid env must not fall through to model_dir subdirectories.
            assert_eq!(
                discover_ja_dic_dir_inner(Some(&model_dir), Some(invalid.clone())),
                None
            );
            // ...nor silently fall back to the passed dic_dir.
            let seg = JaSegmenter::load_inner(Some(&fixture), Some(invalid));
            assert!(!seg.has_mecab_dict());
            assert!(seg.explicit_ja_dic_invalid());
        }
    }
}
