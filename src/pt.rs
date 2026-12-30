//! Minimal reader for torch `.pt` / `.bin` files.
//!
//! Every checkpoint the reference loads through `torch.load` is a ZIP archive
//! whose `data.pkl` pickles the object and whose `data/<key>` entries hold the
//! raw little-endian storages. This module parses exactly that subset:
//! `torch.save(state_dict)`, `torch.save({"generator": state_dict})` and
//! `torch.save({"mean": tensor, "var": tensor})`, all written with pickle
//! protocol 2 by torch 2.x. Non-float tensors (`num_batches_tracked`) are
//! parsed and dropped: none of the inference graphs read them.
//!
//! Keeping this reader is what preserves the port's "no Python, no torch"
//! property while still consuming the published checkpoints unchanged.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// One float tensor recovered from the archive, C-contiguous, f32.
#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DType {
    F32,
    F64,
    F16,
    I64,
    Bool,
}

/// A tensor reference recovered from the pickle.
#[derive(Debug, Clone)]
struct TensorRef {
    storage_key: String,
    dtype: DType,
    offset: u64,
    sizes: Vec<u64>,
    strides: Vec<u64>,
}

#[derive(Debug, Clone)]
struct StorageRef {
    key: String,
    dtype: DType,
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // the pickle value model; not every variant is read
enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Val>),
    List(Vec<Val>),
    Dict(Vec<(Val, Val)>),
    Global(String),
    Storage(Box<StorageRef>),
    Tensor(Box<TensorRef>),
}

impl Val {
    fn dict_get(&self, key: &str) -> Option<&Val> {
        if let Val::Dict(entries) = self {
            for (k, v) in entries {
                if let Val::Str(s) = k {
                    if s == key {
                        return Some(v);
                    }
                }
            }
        }
        None
    }
}

/// Stack machine for the pickle subset torch writes.
struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Val>,
    marks: Vec<usize>,
    memo: Vec<Option<Val>>,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: Vec::new(),
        }
    }

    fn le_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn le_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn le_i32(&mut self) -> Result<i32> {
        Ok(self.le_u32()? as i32)
    }

    fn le_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// BINFLOAT is big-endian in the pickle spec.
    fn be_f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.pos).context("pickle ended")?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("pickle length")?;
        if end > self.data.len() {
            bail!(
                "pickle wants {n} bytes at {} of {}",
                self.pos,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn line(&mut self) -> Result<&'a [u8]> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            bail!("unterminated pickle line");
        }
        let s = &self.data[start..self.pos];
        self.pos += 1;
        Ok(s)
    }

    fn pop(&mut self) -> Result<Val> {
        self.stack.pop().context("pickle stack underflow")
    }

    fn pop_mark(&mut self) -> Result<Vec<Val>> {
        let m = self.marks.pop().context("pickle mark underflow")?;
        if m > self.stack.len() {
            bail!("pickle mark out of range");
        }
        Ok(self.stack.split_off(m))
    }

    fn parse_storage(v: &Val) -> Result<StorageRef> {
        if let Val::Storage(s) = v {
            return Ok((**s).clone());
        }
        let tuple = match v {
            Val::Tuple(t) => t,
            other => bail!("expected a storage tuple, got {other:?}"),
        };
        if tuple.len() < 3 {
            bail!("storage tuple has {} entries", tuple.len());
        }
        let key = match &tuple[2] {
            Val::Str(s) => s.clone(),
            other => bail!("storage key is {other:?}"),
        };
        let dtype = match &tuple[1] {
            Val::Global(g) if g.ends_with("FloatStorage") => DType::F32,
            Val::Global(g) if g.ends_with("DoubleStorage") => DType::F64,
            Val::Global(g) if g.ends_with("HalfStorage") => DType::F16,
            Val::Global(g) if g.ends_with("LongStorage") => DType::I64,
            Val::Global(g) if g.ends_with("BoolStorage") => DType::Bool,
            other => bail!("unsupported storage type {other:?}"),
        };
        Ok(StorageRef { key, dtype })
    }

    fn rebuild_tensor(args: &[Val]) -> Result<Val> {
        let storage = match args.first() {
            Some(v) => Self::parse_storage(v)?,
            None => bail!("tensor rebuild without a storage"),
        };
        let offset = match args.get(1) {
            Some(Val::Int(n)) => *n as u64,
            _ => 0,
        };
        let sizes = match args.get(2) {
            Some(Val::Tuple(t)) => t
                .iter()
                .map(|v| match v {
                    Val::Int(n) => Ok(*n as u64),
                    other => bail!("tensor size is {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => Vec::new(),
        };
        let strides = match args.get(3) {
            Some(Val::Tuple(t)) => t
                .iter()
                .map(|v| match v {
                    Val::Int(n) => Ok(*n as u64),
                    other => bail!("tensor stride is {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => Vec::new(),
        };
        Ok(Val::Tensor(Box::new(TensorRef {
            storage_key: storage.key,
            dtype: storage.dtype,
            offset,
            sizes,
            strides,
        })))
    }

    fn run(&mut self) -> Result<Val> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    let _proto = self.u8()?;
                }
                0x95 => {
                    // FRAME: length-prefixed block, nothing to do.
                    let _n = self.le_u64()?;
                }
                b'c' => {
                    let module = self.line()?.to_vec();
                    let name = self.line()?.to_vec();
                    let full = format!(
                        "{}.{}",
                        String::from_utf8_lossy(&module),
                        String::from_utf8_lossy(&name)
                    );
                    self.stack.push(Val::Global(full));
                }
                b'X' => {
                    let n = self.le_u32()? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec()).context("pickle string")?;
                    self.stack.push(Val::Str(s));
                }
                0x8c => {
                    let n = self.u8()? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec()).context("pickle string")?;
                    self.stack.push(Val::Str(s));
                }
                0x8d => {
                    let n = self.le_u64()? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec()).context("pickle string")?;
                    self.stack.push(Val::Str(s));
                }
                b'B' => {
                    let n = self.le_u32()? as usize;
                    let bytes = self.take(n)?.to_vec();
                    self.stack.push(Val::Bytes(bytes));
                }
                b'K' => {
                    let v = self.u8()? as i64;
                    self.stack.push(Val::Int(v));
                }
                b'M' => {
                    let v = self.le_u16()?;
                    self.stack.push(Val::Int(v as i64));
                }
                b'J' => {
                    let v = self.le_i32()?;
                    self.stack.push(Val::Int(v as i64));
                }
                0x8a => {
                    let n = self.u8()? as usize;
                    if n > 8 {
                        bail!("pickle integer overflow");
                    }
                    let bytes = self.take(n)?;
                    let mut v: i64 = if bytes.last().map(|b| b & 0x80 != 0).unwrap_or(false) {
                        -1
                    } else {
                        0
                    };
                    for (i, b) in bytes.iter().enumerate() {
                        v |= (*b as i64) << (8 * i);
                    }
                    self.stack.push(Val::Int(v));
                }
                b'G' => {
                    let v = self.be_f64()?;
                    self.stack.push(Val::Float(v));
                }
                b'(' => self.marks.push(self.stack.len()),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Val::Tuple(items));
                }
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(Val::Tuple(vec![a]));
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Val::Tuple(vec![a, b]));
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Val::Tuple(vec![a, b, c]));
                }
                b')' => self.stack.push(Val::Tuple(Vec::new())),
                b']' => self.stack.push(Val::List(Vec::new())),
                b'}' => self.stack.push(Val::Dict(Vec::new())),
                0x89 => self.stack.push(Val::Bool(true)),
                0x88 => self.stack.push(Val::Bool(false)),
                b'N' => self.stack.push(Val::None),
                b'q' => {
                    let idx = self.u8()? as usize;
                    let v = self
                        .stack
                        .last()
                        .cloned()
                        .context("BINPUT on empty stack")?;
                    self.memo_put_at(idx, v);
                }
                b'r' => {
                    let idx = self.le_u32()? as usize;
                    let v = self
                        .stack
                        .last()
                        .cloned()
                        .context("LONG_BINPUT on empty stack")?;
                    self.memo_put_at(idx, v);
                }
                b'h' => {
                    let idx = self.u8()? as usize;
                    let v = self.memo.get(idx).cloned().flatten().context("memo miss")?;
                    self.stack.push(v);
                }
                b'j' => {
                    let idx = self.le_u32()? as usize;
                    let v = self.memo.get(idx).cloned().flatten().context("memo miss")?;
                    self.stack.push(v);
                }
                0x94 => {
                    // MEMOIZE: store the top of stack under the next index.
                    let idx = self.memo.len();
                    let v = self
                        .stack
                        .last()
                        .cloned()
                        .context("MEMOIZE on empty stack")?;
                    self.memo_put_at(idx, v);
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    if let Some(Val::Dict(entries)) = self.stack.last_mut() {
                        entries.push((k, v));
                    } else {
                        bail!("SETITEM on a non-dict");
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        bail!("SETITEMS with an odd number of values");
                    }
                    if let Some(Val::Dict(entries)) = self.stack.last_mut() {
                        for pair in items.chunks(2) {
                            entries.push((pair[0].clone(), pair[1].clone()));
                        }
                    } else {
                        bail!("SETITEMS on a non-dict");
                    }
                }
                b'Q' => {
                    let v = self.pop()?;
                    self.stack
                        .push(Val::Storage(Box::new(Self::parse_storage(&v)?)));
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let g = match &func {
                        Val::Global(g) => g.clone(),
                        other => bail!("REDUCE on {other:?}"),
                    };
                    if g.ends_with("_rebuild_from_type_v2") {
                        let args = match args {
                            Val::Tuple(t) => t,
                            other => bail!("rebuild_from_type_v2 args are {other:?}"),
                        };
                        let inner = match args.get(2) {
                            Some(Val::Tuple(t)) => t.clone(),
                            other => bail!("rebuild_from_type_v2 inner args are {other:?}"),
                        };
                        let t = Self::rebuild_tensor(&inner)?;
                        self.stack.push(t);
                    } else if g.ends_with("_rebuild_parameter")
                        || g.ends_with("_rebuild_parameter_with_state")
                    {
                        let args = match args {
                            Val::Tuple(t) => t,
                            other => bail!("rebuild_parameter args are {other:?}"),
                        };
                        let t = args.into_iter().next().context("parameter without data")?;
                        self.stack.push(t);
                    } else if g.ends_with("_rebuild_tensor_v2") || g.ends_with("_rebuild_tensor") {
                        let args = match args {
                            Val::Tuple(t) => t,
                            other => bail!("rebuild args are {other:?}"),
                        };
                        let t = Self::rebuild_tensor(&args)?;
                        self.stack.push(t);
                    } else if g.ends_with("OrderedDict") {
                        // `torch.save(state_dict)` stores collections.OrderedDict;
                        // the value only needs to be a SETITEMS target.
                        self.stack.push(Val::Dict(Vec::new()));
                    } else if g.ends_with("torch.Size") {
                        self.stack.push(args);
                    } else {
                        // Unknown constructor: keep a tuple so SETITEMS/BUILD that
                        // follow still have a value to attach to.
                        self.stack.push(Val::Tuple(Vec::new()));
                    }
                }
                b'b' => {
                    // BUILD: state applies to the object below; the only state
                    // torch attaches here is the backward-hooks dict.
                    self.pop()?;
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Val::List(items));
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    let mut entries = Vec::new();
                    for pair in items.chunks(2) {
                        if pair.len() == 2 {
                            entries.push((pair[0].clone(), pair[1].clone()));
                        }
                    }
                    self.stack.push(Val::Dict(entries));
                }
                b'a' => {
                    let v = self.pop()?;
                    match self.stack.last_mut() {
                        Some(Val::List(items)) => items.push(v),
                        _ => bail!("APPEND on a non-list"),
                    }
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    match self.stack.last_mut() {
                        Some(Val::List(list)) => list.extend(items),
                        _ => bail!("APPENDS on a non-list"),
                    }
                }
                b'.' => break,
                other => bail!(
                    "unsupported pickle opcode 0x{other:02x} at {}",
                    self.pos - 1
                ),
            }
        }
        self.stack.pop().context("empty pickle")
    }

    fn memo_put_at(&mut self, idx: usize, v: Val) {
        if self.memo.len() <= idx {
            self.memo.resize(idx + 1, None);
        }
        self.memo[idx] = Some(v);
    }
}

// ---------------------------------------------------------------------------
// ZIP entries retain only checked ranges, never references into their owner.
use std::borrow::Cow;
use std::ops::Range;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) type Source = memmap2::Mmap;
#[cfg(target_arch = "wasm32")]
pub(crate) type Source = Vec<u8>;

pub(crate) fn open_source(path: &Path) -> Result<Source> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: checkpoint files must remain immutable while mapped.
        unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("map {}", path.display()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        std::fs::read(path).with_context(|| format!("open {}", path.display()))
    }
}

#[derive(Clone, Debug)]
struct ZipEntry {
    payload: Range<usize>,
    size: usize,
    method: u16,
}

impl ZipEntry {
    fn bytes<'a>(&self, data: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        let bytes = &data[self.payload.clone()];
        match self.method {
            0 => Ok(Cow::Borrowed(bytes)),
            8 => Ok(Cow::Owned(deflate::inflate(bytes, self.size)?)),
            m => bail!("unsupported ZIP compression method {m}"),
        }
    }
}

fn rd_u16(data: &[u8], off: usize) -> Result<u16> {
    let s = data.get(off..off + 2).context("truncated ZIP field")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(data: &[u8], off: usize) -> Result<u32> {
    let s = data.get(off..off + 4).context("truncated ZIP field")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_zip(data: &[u8]) -> Result<BTreeMap<String, ZipEntry>> {
    const ZIP64: &str = "unsupported ZIP64 archive";
    let start = data.len().saturating_sub(65535 + 22);
    let pos = (start..data.len().saturating_sub(21)).rev().find(|&i| {
        data[i..].starts_with(b"PK\x05\x06")
            && rd_u16(data, i + 20).is_ok_and(|n| n as usize == data.len() - i - 22)
    });
    let Some(pos) = pos else {
        if data[start..]
            .windows(4)
            .any(|w| w == b"PK\x06\x06" || w == b"PK\x06\x07")
        {
            bail!("{ZIP64}");
        }
        bail!("not a ZIP file (no end-of-central-directory)");
    };
    let end = &data[pos..];
    let count = rd_u16(end, 10)?;
    let size = rd_u32(end, 12)?;
    let offset = rd_u32(end, 16)?;
    if [0, 2, 4, 6]
        .iter()
        .any(|&i| rd_u16(end, 4 + i).ok() == Some(u16::MAX))
        || size == u32::MAX
        || offset == u32::MAX
    {
        bail!("{ZIP64}");
    }
    if rd_u32(end, 4)? != 0 || rd_u16(end, 8)? != count {
        bail!("multi-disk ZIP is unsupported");
    }
    let cd_end = (offset as usize)
        .checked_add(size as usize)
        .context("ZIP directory overflow")?;
    let trailer = data
        .get(cd_end..pos)
        .context("invalid ZIP directory range")?;
    // torch.save appends a redundant ZIP64 record even for small files.
    // Accept only the fixed single-disk pair that exactly duplicates ZIP32.
    if !trailer.is_empty() || (pos >= 20 && data[pos - 20..].starts_with(b"PK\x06\x07")) {
        let matches = |i: usize, n: u64| trailer.get(i..i + 8) == Some(n.to_le_bytes().as_slice());
        if trailer.len() != 76
            || !trailer.starts_with(b"PK\x06\x06")
            || !matches(4, 44)
            || !matches(16, 0)
            || !matches(24, count as u64)
            || !matches(32, count as u64)
            || !matches(40, size as u64)
            || !matches(48, offset as u64)
            || !trailer[56..].starts_with(b"PK\x06\x07")
            || rd_u32(trailer, 60)? != 0
            || !matches(64, cd_end as u64)
            || rd_u32(trailer, 72)? != 1
        {
            bail!("{ZIP64}: invalid or inconsistent directory trailer");
        }
    }
    let mut cd = &data[offset as usize..cd_end];
    let files = &data[..offset as usize];
    let mut entries = BTreeMap::new();
    for _ in 0..count {
        if !cd.starts_with(b"PK\x01\x02") {
            bail!("bad ZIP central directory");
        }
        let method = rd_u16(cd, 10)?;
        let packed = rd_u32(cd, 20)?;
        let size = rd_u32(cd, 24)?;
        let local = rd_u32(cd, 42)?;
        if [packed, size, local].contains(&u32::MAX) || rd_u16(cd, 34)? == u16::MAX {
            bail!("{ZIP64}");
        }
        if rd_u16(cd, 8)? & 1 != 0 {
            bail!("encrypted ZIP entry");
        }
        let name_end = 46 + rd_u16(cd, 28)? as usize;
        let next = name_end + rd_u16(cd, 30)? as usize + rd_u16(cd, 32)? as usize;
        let name = String::from_utf8_lossy(cd.get(46..name_end).context("truncated ZIP name")?)
            .into_owned();
        cd = cd.get(next..).context("truncated ZIP directory")?;
        let header = files
            .get(local as usize..)
            .context("bad ZIP local offset")?;
        if !header.starts_with(b"PK\x03\x04")
            || rd_u16(header, 8)? != method
            || (method == 0 && packed != size)
        {
            bail!("invalid ZIP header for {name}");
        }
        let skip = 30 + rd_u16(header, 26)? as usize + rd_u16(header, 28)? as usize;
        let begin = (local as usize)
            .checked_add(skip)
            .context("ZIP header overflow")?;
        let finish = begin
            .checked_add(packed as usize)
            .context("ZIP entry overflow")?;
        if finish > files.len() {
            bail!("ZIP entry {name} out of bounds");
        }
        entries.insert(
            name,
            ZipEntry {
                payload: begin..finish,
                size: size as usize,
                method,
            },
        );
    }
    if !cd.is_empty() {
        bail!("ZIP directory size mismatch");
    }
    Ok(entries)
}

// Raw DEFLATE (RFC 1951). Only method 8 uses this path. Bound all output
// by the directory's uncompressed size, including overlapping back-references.
mod deflate {
    use anyhow::{bail, ensure, Context, Result};

    struct Bits<'a> {
        input: &'a [u8],
        buffer: usize,
        left: usize,
    }

    impl Bits<'_> {
        fn take(&mut self, n: usize) -> Result<usize> {
            while self.left < n {
                let (&byte, rest) = self.input.split_first().context("truncated DEFLATE")?;
                self.input = rest;
                self.buffer |= (byte as usize) << self.left;
                self.left += 8;
            }
            let value = self.buffer & ((1 << n) - 1);
            self.buffer >>= n;
            self.left -= n;
            Ok(value)
        }
    }

    struct Codes {
        counts: [usize; 16],
        symbols: Vec<usize>,
    }

    impl Codes {
        fn new(lengths: &[usize]) -> Result<Self> {
            let mut counts = [0; 16];
            let mut symbols = Vec::with_capacity(lengths.len());
            let mut free = 1;
            for width in 1..=15 {
                for (symbol, &len) in lengths.iter().enumerate() {
                    if len == width {
                        counts[width] += 1;
                        symbols.push(symbol);
                    }
                }
                free = (free * 2usize)
                    .checked_sub(counts[width])
                    .context("oversubscribed DEFLATE codes")?;
            }
            Ok(Self { counts, symbols })
        }

        fn read(&self, bits: &mut Bits<'_>) -> Result<usize> {
            // Canonical codes are sent most significant bit first.
            let (mut index, mut code) = (0, 0);
            for &count in &self.counts[1..] {
                code = code * 2 + bits.take(1)?;
                if code < count {
                    return Ok(self.symbols[index + code]);
                }
                code -= count;
                index += count;
            }
            bail!("invalid DEFLATE code")
        }
    }

    fn trees(bits: &mut Bits<'_>, fixed: bool) -> Result<(Codes, Codes)> {
        if fixed {
            let mut lens = [8; 288];
            lens[144..256].fill(9);
            lens[256..280].fill(7);
            return Ok((Codes::new(&lens)?, Codes::new(&[5; 32])?));
        }
        let literals = bits.take(5)? + 257;
        let distances = bits.take(5)? + 1;
        ensure!(literals <= 286, "invalid DEFLATE literal count");
        let mut widths = [0; 19];
        let order = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];
        for &i in &order[..bits.take(4)? + 4] {
            widths[i] = bits.take(3)?;
        }
        let codes = Codes::new(&widths)?;
        let mut lens = Vec::with_capacity(literals + distances);
        while lens.len() < literals + distances {
            let (width, repeat) = match codes.read(bits)? {
                16 => (
                    *lens.last().context("missing DEFLATE repeat value")?,
                    3 + bits.take(2)?,
                ),
                17 => (0, 3 + bits.take(3)?),
                18 => (0, 11 + bits.take(7)?),
                n => (n, 1),
            };
            ensure!(
                lens.len() + repeat <= literals + distances,
                "invalid DEFLATE repeat"
            );
            lens.resize(lens.len() + repeat, width);
        }
        ensure!(lens[256] != 0, "missing DEFLATE end code");
        Ok((
            Codes::new(&lens[..literals])?,
            Codes::new(&lens[literals..])?,
        ))
    }

    pub(super) fn inflate(input: &[u8], size: usize) -> Result<Vec<u8>> {
        const LENGTHS: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        let mut bits = Bits {
            input,
            buffer: 0,
            left: 0,
        };
        let mut out = Vec::new();
        loop {
            let last = bits.take(1)?;
            let kind = bits.take(2)?;
            ensure!(kind != 3, "reserved DEFLATE block");
            if kind == 0 {
                bits.take(bits.left)?;
                let len = bits.take(16)?;
                ensure!(
                    len ^ bits.take(16)? == 65535 && len <= size - out.len(),
                    "invalid DEFLATE block length"
                );
                out.extend_from_slice(bits.input.get(..len).context("truncated DEFLATE block")?);
                bits.input = &bits.input[len..];
            } else {
                let (lit, dist) = trees(&mut bits, kind == 1)?;
                loop {
                    match lit.read(&mut bits)? {
                        byte @ 0..=255 => {
                            ensure!(out.len() < size, "DEFLATE output too large");
                            out.push(byte as u8);
                        }
                        256 => break,
                        symbol => {
                            let i = symbol - 257;
                            let base = *LENGTHS.get(i).context("reserved DEFLATE length")?;
                            let len = base
                                + bits.take(if i == 28 {
                                    0
                                } else {
                                    (i / 4).saturating_sub(1)
                                })?;
                            let d = dist.read(&mut bits)?;
                            ensure!(d < 30, "reserved DEFLATE distance");
                            let extra = (d / 2).saturating_sub(1);
                            let distance = if d < 4 {
                                d + 1
                            } else {
                                1 + ((2 + d % 2) << extra) + bits.take(extra)?
                            };
                            ensure!(
                                distance <= out.len() && len <= size - out.len(),
                                "invalid DEFLATE copy"
                            );
                            for _ in 0..len {
                                out.push(out[out.len() - distance]);
                            }
                        }
                    }
                }
            }
            if last != 0 {
                ensure!(
                    out.len() == size && bits.input.is_empty(),
                    "DEFLATE size mismatch"
                );
                return Ok(out);
            }
        }
    }
}

fn elem_size(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        DType::I64 | DType::F64 => 8,
        DType::F16 => 2,
        DType::Bool => 1,
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let f = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f)
}

struct LazyTensor {
    storage: ZipEntry,
    dtype: DType,
    shape: Vec<usize>,
    // Strides are canonical after validation. Fold the element offset and
    // strides into a byte range relative to the uncompressed storage.
    range: Range<usize>,
}

impl LazyTensor {
    fn new(t: &TensorRef, storage: ZipEntry) -> Result<Self> {
        if !matches!(storage.method, 0 | 8) {
            bail!("unsupported ZIP compression method {}", storage.method);
        }
        let shape = t
            .sizes
            .iter()
            .copied()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let mut count = 1usize;
        if !t.strides.is_empty() && t.strides.len() != shape.len() {
            bail!("non-contiguous tensor: invalid stride count");
        }
        for (i, &dim) in shape.iter().enumerate().rev() {
            if !t.strides.is_empty() && t.strides[i] != count as u64 {
                bail!(
                    "non-contiguous tensor (strides {:?}, shape {:?})",
                    t.strides,
                    shape
                );
            }
            count = count.checked_mul(dim).context("tensor shape overflow")?;
        }
        let elem = elem_size(t.dtype);
        let start = usize::try_from(t.offset)?
            .checked_mul(elem)
            .context("tensor offset overflow")?;
        let len = count.checked_mul(elem).context("tensor length overflow")?;
        let end = start.checked_add(len).context("tensor range overflow")?;
        if end > storage.size {
            bail!("storage is too short for the tensor");
        }
        if count > isize::MAX as usize / 4 {
            bail!("decoded tensor too large");
        }
        Ok(Self {
            storage,
            dtype: t.dtype,
            shape,
            range: start..end,
        })
    }

    fn decode(&self, source: &[u8]) -> Result<Vec<f32>> {
        let bytes = self.storage.bytes(source)?;
        let raw = &bytes[self.range.clone()];
        Ok(match self.dtype {
            DType::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            DType::F64 => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c) as f32)
                .collect(),
            DType::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half_to_f32(u16::from_le_bytes(c)))
                .collect(),
            DType::I64 | DType::Bool => Vec::new(),
        })
    }
}

fn collect_filtered(
    value: &Val,
    prefix: &str,
    storage_prefix: &str,
    entries: &BTreeMap<String, ZipEntry>,
    keep: &dyn Fn(&str) -> bool,
    out: &mut BTreeMap<String, LazyTensor>,
) -> Result<()> {
    match value {
        Val::Tensor(t) if keep(prefix) && !matches!(t.dtype, DType::I64 | DType::Bool) => {
            let key = format!("{storage_prefix}{}", t.storage_key);
            let storage = entries
                .get(&key)
                .with_context(|| format!("missing storage {key}"))?;
            out.insert(prefix.to_owned(), LazyTensor::new(t, storage.clone())?);
        }
        Val::Dict(items) => {
            for (k, v) in items {
                let Val::Str(name) = k else {
                    bail!("state dict key is {k:?}")
                };
                let full = if prefix.is_empty() && matches!(v, Val::Dict(_)) {
                    String::new()
                } else if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}.{name}")
                };
                collect_filtered(v, &full, storage_prefix, entries, keep, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Read-only torch checkpoint. Keep the underlying file unchanged while open.
/// Opening indexes metadata only. A single tensor save has the empty name.
pub struct PtArchive {
    source: Source,
    tensors: BTreeMap<String, LazyTensor>,
}

impl PtArchive {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_filtered(path, |_| true)
    }

    pub fn open_filtered(path: &Path, keep: impl Fn(&str) -> bool) -> Result<Self> {
        Self::index(path, &keep, true)
    }

    fn index(path: &Path, keep: &dyn Fn(&str) -> bool, unwrap_model: bool) -> Result<Self> {
        let source = open_source(path)?;
        let entries = read_zip(&source)?;
        let (name, pkl) = entries
            .iter()
            .find(|(k, _)| k.ends_with("data.pkl"))
            .context("no data.pkl in the archive")?;
        let prefix = name.strip_suffix("data.pkl").unwrap();
        if let Some(order) = entries.get(&format!("{prefix}byteorder")) {
            if order.bytes(&source)?.as_ref() != b"little" {
                bail!("unsupported torch byte order");
            }
        }
        let root = Unpickler::new(&pkl.bytes(&source)?)
            .run()
            .with_context(|| format!("{}: parse tensor pickle", path.display()))?;
        let mut value = &root;
        if unwrap_model {
            for key in ["model", "net", "generator"] {
                if let Some(v @ Val::Dict(_)) = root.dict_get(key) {
                    value = v;
                    break;
                }
            }
        }
        let mut tensors = BTreeMap::new();
        collect_filtered(
            value,
            "",
            &format!("{prefix}data/"),
            &entries,
            keep,
            &mut tensors,
        )?;
        Ok(Self { source, tensors })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn tensor(&self, name: &str) -> Result<&LazyTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn shape_of(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.tensor(name)?.shape)
    }

    /// Returns None when conversion, inflation or realignment is required.
    pub fn borrow_f32(&self, name: &str) -> Result<Option<&[f32]>> {
        let t = self.tensor(name)?;
        if cfg!(target_endian = "little") && t.dtype == DType::F32 && t.storage.method == 0 {
            let bytes = &self.source[t.storage.payload.clone()][t.range.clone()];
            return Ok(bytemuck::try_cast_slice(bytes).ok());
        }
        Ok(None)
    }

    pub fn decode_tensor(&self, name: &str) -> Result<TensorData> {
        let t = self.tensor(name)?;
        Ok(TensorData {
            shape: t.shape.clone(),
            data: t.decode(&self.source)?,
        })
    }
}

/// Compatibility API for callers requiring an owned map.
pub fn load_state_dict(path: &Path) -> Result<BTreeMap<String, TensorData>> {
    load_state_dict_filtered(path, |_| true)
}

pub fn load_state_dict_filtered(
    path: &Path,
    keep: impl Fn(&str) -> bool,
) -> Result<BTreeMap<String, TensorData>> {
    let archive = PtArchive::open_filtered(path, keep)?;
    if archive.tensors.is_empty() {
        bail!("{} holds no float tensors", path.display());
    }
    archive
        .names()
        .map(|name| Ok((name.to_owned(), archive.decode_tensor(name)?)))
        .collect()
}

pub fn load_stats(path: &Path) -> Result<BTreeMap<String, Vec<f32>>> {
    Ok(load_state_dict(path)?
        .into_iter()
        .map(|(k, v)| (k, v.data))
        .collect())
}

/// Load a single tensor or the first tensor in sorted dictionary order.
pub fn load_tensor(path: &Path) -> Result<Vec<f32>> {
    let archive = PtArchive::index(path, &|_| true, false)?;
    let name = archive.names().next().context("dict without a tensor")?;
    Ok(archive.decode_tensor(name)?.data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Weights;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Temp(PathBuf);
    impl Temp {
        fn new(bytes: &[u8], ext: &str) -> Self {
            static ID: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "index-tts-{}-{}.{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed),
                ext
            ));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    // Minimal ZIP writer. The extra field controls payload alignment.
    fn fixture(stride: u8) -> Vec<u8> {
        let mut pkl = b"\x80\x02}(".to_vec();
        for (key, ty) in [
            ("a", "Float"),
            ("u", "Float"),
            ("h", "Half"),
            ("d", "Double"),
            ("z", "Float"),
        ] {
            pkl.push(0x8c);
            pkl.extend(format!("\x01{key}ctorch._utils\n_rebuild_tensor_v2\n((X\x07\0\0\0storagectorch\n{ty}Storage\nX\x01\0\0\0{key}tQK").as_bytes());
            pkl.push(u8::from(key == "a"));
            pkl.extend([
                b'K',
                2,
                0x85,
                b'K',
                if key == "h" { stride } else { 1 },
                0x85,
                b't',
                b'R',
            ]);
        }
        pkl.extend(b"u.");
        let floats = [1f32, -2.].map(f32::to_le_bytes).concat();
        let mut zip = Vec::new();
        let mut cd = Vec::new();
        let mut count = 0u16;
        for (name, raw, compressed) in [
            ("data.pkl", pkl, true),
            ("data/a", [vec![0; 4], floats.clone()].concat(), false),
            ("data/u", floats.clone(), false),
            ("data/h", vec![0, 60, 0, 192], false),
            ("data/d", [1f64, -2.].map(f64::to_le_bytes).concat(), false),
            ("data/z", floats, true),
        ] {
            count += 1;
            let size = raw.len() as u32;
            let method: u16 = if compressed { 8 } else { 0 };
            let bytes = if compressed {
                let n = size as u16;
                [
                    vec![1],
                    n.to_le_bytes().to_vec(),
                    (!n).to_le_bytes().to_vec(),
                    raw,
                ]
                .concat()
            } else {
                raw
            };
            let offset = zip.len();
            let extra =
                4 + (4 + usize::from(name == "data/u") - (offset + 30 + name.len()) % 4) % 4;
            let mut local = [0u8; 30];
            local[..4].copy_from_slice(b"PK\x03\x04");
            local[8..10].copy_from_slice(&method.to_le_bytes());
            local[18..22].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            local[22..26].copy_from_slice(&size.to_le_bytes());
            local[26..28].copy_from_slice(&(name.len() as u16).to_le_bytes());
            local[28..30].copy_from_slice(&(extra as u16).to_le_bytes());
            zip.extend(local);
            zip.extend(name.bytes());
            zip.extend([70, 66, (extra - 4) as u8, 0]);
            zip.resize(zip.len() + extra - 4, 0);
            zip.extend(bytes);
            cd.extend(b"PK\x01\x02\0\0");
            cd.extend(&local[4..28]);
            cd.extend([0; 12]);
            cd.extend((offset as u32).to_le_bytes());
            cd.extend(name.bytes());
        }
        let offset = zip.len() as u32;
        zip.extend(&cd);
        zip.extend(b"PK\x05\x06\0\0\0\0");
        zip.extend(count.to_le_bytes());
        zip.extend(count.to_le_bytes());
        zip.extend((cd.len() as u32).to_le_bytes());
        zip.extend(offset.to_le_bytes());
        zip.extend([0, 0]);
        zip
    }

    #[test]
    fn mapped_and_converted_views() -> Result<()> {
        let file = Temp::new(&fixture(1), "pt");
        let a = PtArchive::open(&file.0)?;
        assert_eq!(a.shape_of("a")?, [2]);
        if cfg!(target_endian = "little") {
            let data = a.borrow_f32("a")?.unwrap();
            let offset = a.tensors["a"].storage.payload.start + 4;
            assert_eq!(data.as_ptr().cast::<u8>(), a.source[offset..].as_ptr());
        }
        for key in ["h", "d", "u", "z"] {
            assert!(a.borrow_f32(key)?.is_none());
        }
        let w = Weights::open(&file.0)?;
        let Weights::Pt(pt) = &w else { unreachable!() };
        w.check_all(&w.names())?;
        for key in a.names() {
            assert_eq!(a.decode_tensor(key)?.data, [1., -2.]);
            assert_eq!(w.handle(key)?.shape(), [2]);
            assert_eq!(w.get_f32_vec(key)?.1, [1., -2.]);
            w.with_f32(key, |v| {
                assert_eq!(v.data, [1., -2.]);
                Ok(())
            })?;
        }
        assert!(w.with_f32::<()>("h", |_| bail!("callback")).is_err());
        assert_eq!(pt.cached_count(), 0);
        if cfg!(target_endian = "little") {
            let p = w.get("a")?.data.as_ptr();
            assert_eq!(w.raw_bytes("a")?.0.as_ptr(), p.cast());
            assert_eq!(pt.cached_count(), 0);
            let h = w.raw_bytes("h")?.0;
            assert_eq!(h.as_ptr(), w.get("h")?.data.as_ptr().cast());
            assert_eq!(pt.cached_count(), 1);
        }
        assert_eq!(load_state_dict(&file.0)?.len(), 5);
        assert_eq!(load_tensor(&file.0)?, [1., -2.]);
        Ok(())
    }

    #[test]
    fn filter_before_stride_validation() -> Result<()> {
        let file = Temp::new(&fixture(2), "pt");
        assert!(PtArchive::open(&file.0)
            .err()
            .unwrap()
            .to_string()
            .contains("non-contiguous"));
        let a = PtArchive::open_filtered(&file.0, |k| k == "a")?;
        assert_eq!(a.names().collect::<Vec<_>>(), ["a"]);
        assert!(!a.contains("h"));
        assert!(a.decode_tensor("h").is_err());
        Ok(())
    }

    #[test]
    fn zip64_and_range_errors() {
        let zip = fixture(1);
        let end = zip.len() - 22;
        for (field, len) in [(4, 2), (6, 2), (8, 2), (10, 2), (12, 4), (16, 4)] {
            let mut bad = zip.clone();
            bad[end + field..end + field + len].fill(255);
            assert!(read_zip(&bad).unwrap_err().to_string().contains("ZIP64"));
        }
        for sig in [b"PK\x06\x06", b"PK\x06\x07"] {
            let mut bad = zip.clone();
            bad.splice(end..end, sig.iter().copied());
            assert!(read_zip(&bad).unwrap_err().to_string().contains("ZIP64"));
        }
        let entry = read_zip(&zip).unwrap()["data/a"].clone();
        for (offset, sizes) in [(u64::MAX, vec![1]), (0, vec![u64::MAX, 2]), (1, vec![3])] {
            let t = TensorRef {
                offset,
                sizes,
                dtype: DType::F32,
                strides: vec![],
                storage_key: "a".into(),
            };
            assert!(LazyTensor::new(&t, entry.clone()).is_err());
        }
    }

    #[test]
    fn compressed_blocks() -> Result<()> {
        let fixed = [203, 72, 205, 201, 201, 207, 0, 17, 0];
        assert_eq!(deflate::inflate(&fixed, 10)?, b"hellohello");
        assert!(deflate::inflate(&fixed, 9).is_err());
        assert!(deflate::inflate(&fixed[..6], 10).is_err());
        let dynamic = [
            237, 198, 183, 1, 0, 32, 8, 0, 176, 91, 81, 108, 248, 255, 238, 27, 14, 201, 148, 104,
            61, 199, 92, 251, 212, 13, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85,
            85, 85, 85, 85, 85, 213, 95, 251, 0,
        ];
        assert_eq!(
            deflate::inflate(&dynamic, 11000)?,
            b"abcdefghijk".repeat(1000)
        );
        Ok(())
    }

    #[test]
    fn safe_streaming() -> Result<()> {
        let mut header = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}"#.to_vec();
        header.resize(header.len().next_multiple_of(8), b' ');
        let file = Temp::new(
            &[
                (header.len() as u64).to_le_bytes().to_vec(),
                header,
                vec![0, 0, 128, 63, 0, 192],
            ]
            .concat(),
            "safetensors",
        );
        let w = Weights::open(&file.0)?;
        assert_eq!(w.with_f32("y", |v| Ok(v.data[0]))?, -2.);
        w.with_f32("x", |v| {
            assert_eq!(v.data, [1.]);
            if cfg!(target_endian = "little") {
                assert_eq!(v.data.as_ptr(), w.get("x")?.data.as_ptr());
            }
            Ok(())
        })
    }

    #[test]
    fn real_checkpoint_metadata() -> Result<()> {
        let Some(dir) = std::env::var_os("INDEX_TTS_MODEL_DIR") else {
            return Ok(());
        };
        let paths = crate::config::Paths::discover(Some(Path::new(&dir)))?;
        for path in [
            paths.s2mel,
            paths.gpt,
            paths.codec,
            paths.bigvgan_weights,
            paths.campplus,
            paths.w2v_stats,
        ] {
            let a = PtArchive::open(&path).with_context(|| format!("index {}", path.display()))?;
            let mut borrowed = 0;
            for name in a.names() {
                borrowed += usize::from(a.borrow_f32(name)?.is_some());
            }
            eprintln!(
                "{}: {} tensors, {} borrowed",
                path.display(),
                a.tensors.len(),
                borrowed
            );
            assert!(!a.tensors.is_empty());
        }
        Ok(())
    }
}
