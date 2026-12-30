//! Checkpoint access: safetensors and torch `.pt` state dicts behind one view.
//! Native checkpoint payloads are memory mapped. Use Weights::with_f32 for
//! temporary conversions and Weights::get for long-lived borrowed views.

use anyhow::{bail, Context, Result};

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use crate::pt::{open_source, PtArchive, Source};

/// A borrowed tensor: the shape and the row-major f32 payload.
///
/// The shape is owned (a few dozen bytes) so a view never borrows from the
/// handle that produced it; the 2.3 GB payload stays borrowed from the mmap.
#[derive(Clone)]
pub struct View<'a> {
    pub shape: Vec<usize>,
    pub data: &'a [f32],
}

impl<'a> View<'a> {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// A 1-D view, rejecting anything else.
    pub fn vec(&self, what: &str) -> Result<&'a [f32]> {
        if self.shape.len() != 1 {
            bail!("{what}: expected 1-D, got {:?}", self.shape);
        }
        Ok(self.data)
    }

    pub fn dims(&self) -> &[usize] {
        &self.shape
    }

    /// A 2-D view as `(rows, cols)`.
    pub fn mat(&self, what: &str) -> Result<(usize, usize)> {
        if self.shape.len() != 2 {
            bail!("{what}: expected 2-D, got {:?}", self.shape);
        }
        Ok((self.shape[0], self.shape[1]))
    }
}

/// safetensors file: mmap + tensor metadata; f32 payloads are borrowed.
pub struct SafeFile {
    #[allow(dead_code)] // keeps the mapping alive for every View
    mmap: Source,
    /// (shape, byte offset, byte length, dtype)
    map: BTreeMap<String, (Vec<usize>, usize, usize, SafeDtype)>,
}

/// On-disk element type accepted by [`SafeFile`]. W8A8 T2S checkpoints store
/// packed int8 codes (`I8`) and U8 manifest bytes; every other tensor is F32.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SafeDtype {
    F32,
    BF16,
    I8,
    U8,
}

impl SafeDtype {
    pub fn bytes_per_elem(self) -> usize {
        match self {
            SafeDtype::F32 => 4,
            SafeDtype::BF16 => 2,
            SafeDtype::I8 | SafeDtype::U8 => 1,
        }
    }
}

impl SafeFile {
    fn open(path: &Path) -> Result<Self> {
        let mmap = open_source(path)?;
        let st = safetensors::SafeTensors::deserialize(&mmap)
            .with_context(|| format!("parse {}", path.display()))?;
        let mut map = BTreeMap::new();
        for (name, tensor) in st.iter() {
            let dtype = match tensor.dtype() {
                safetensors::tensor::Dtype::F32 => SafeDtype::F32,
                safetensors::tensor::Dtype::BF16 => SafeDtype::BF16,
                safetensors::tensor::Dtype::I8 => SafeDtype::I8,
                safetensors::tensor::Dtype::U8 => SafeDtype::U8,
                other => bail!(
                    "{}: tensor {name} is {other:?}; only f32, bf16, i8 and u8 checkpoints are supported",
                    path.display()
                ),
            };
            map.insert(
                name.to_string(),
                (
                    tensor.shape().to_vec(),
                    tensor.data().as_ptr() as usize - mmap.as_ptr() as usize,
                    tensor.data().len(),
                    dtype,
                ),
            );
        }
        Ok(Self { mmap, map })
    }

    fn get(&self, name: &str) -> Result<View<'_>> {
        let (shape, offset, len, dtype) = self
            .map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if *dtype != SafeDtype::F32 {
            bail!("{name}: tensor is {dtype:?}, not f32; this view requires an f32 payload");
        }
        let bytes = &self.mmap[*offset..*offset + *len];
        let data: &[f32] = bytemuck::try_cast_slice(bytes).map_err(|e| {
            anyhow::anyhow!(
                "{name}: f32 payload is not 4-byte aligned ({e}); re-export the checkpoint"
            )
        })?;
        Ok(View {
            shape: shape.clone(),
            data,
        })
    }
}

/// Stable views for converted tensors are initialized only on demand.
pub struct PtFile {
    archive: PtArchive,
    cache: BTreeMap<String, OnceLock<Result<Vec<f32>, String>>>,
}

impl PtFile {
    fn data(&self, name: &str) -> Result<&[f32]> {
        if let Some(data) = self.archive.borrow_f32(name)? {
            return Ok(data);
        }
        self.cache[name]
            .get_or_init(|| {
                self.archive
                    .decode_tensor(name)
                    .map(|t| t.data)
                    .map_err(|e| format!("{name}: {e:#}"))
            })
            .as_ref()
            .map(Vec::as_slice)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn get(&self, name: &str) -> Result<View<'_>> {
        Ok(View {
            shape: self.archive.shape_of(name)?.to_vec(),
            data: self.data(name)?,
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.archive.names()
    }

    #[cfg(test)]
    pub(crate) fn cached_count(&self) -> usize {
        self.cache
            .values()
            .filter(|cell| cell.get().is_some())
            .count()
    }
}

/// One checkpoint file, whichever container it uses.
pub enum Weights {
    Safe(SafeFile),
    Pt(PtFile),
}

impl Weights {
    /// Open by extension: `.safetensors` or a torch archive.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_filtered(path, |_| true)
    }

    /// Open a checkpoint while skipping `.pt` tensors rejected by `keep`
    /// (saves host RAM and load time for unused tensors like `text_head`).
    pub fn open_filtered(path: &Path, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        if name.ends_with(".safetensors") {
            Ok(Weights::Safe(SafeFile::open(path)?))
        } else {
            let archive = PtArchive::open_filtered(path, keep)?;
            if archive.names().next().is_none() {
                bail!("{} holds no float tensors", path.display());
            }
            let cache = archive
                .names()
                .map(|name| (name.to_owned(), OnceLock::new()))
                .collect();
            Ok(Weights::Pt(PtFile { archive, cache }))
        }
    }

    pub fn get(&self, name: &str) -> Result<View<'_>> {
        match self {
            Weights::Safe(f) => f.get(name),
            Weights::Pt(f) => f.get(name),
        }
    }

    pub fn names(&self) -> Vec<&str> {
        match self {
            Self::Safe(file) => file.map.keys().map(String::as_str).collect(),
            Self::Pt(file) => file.names().collect(),
        }
    }

    /// Borrow aligned f32 payloads or convert for this call only. As with
    /// get(), the view owns its shape. No converted payload enters the cache.
    pub fn with_f32<R>(&self, name: &str, f: impl FnOnce(View<'_>) -> Result<R>) -> Result<R> {
        match self {
            Self::Pt(file) => {
                if let Some(data) = file.archive.borrow_f32(name)? {
                    return f(View {
                        shape: file.archive.shape_of(name)?.to_vec(),
                        data,
                    });
                }
            }
            Self::Safe(_) => {
                let (bytes, dtype) = self.raw_bytes(name)?;
                if dtype == SafeDtype::F32 && cfg!(target_endian = "little") {
                    if let Ok(data) = bytemuck::try_cast_slice(bytes) {
                        return f(View {
                            shape: self.shape_of(name)?,
                            data,
                        });
                    }
                }
            }
        }
        let (shape, data) = self.get_f32_vec(name)?;
        f(View { shape, data: &data })
    }

    /// `get` with the tensor's own name in the error message.
    pub fn require(&self, name: &str) -> Result<View<'_>> {
        self.get(name)
            .with_context(|| format!("checkpoint lacks {name}"))
    }

    /// Assert that every expected name exists; returns the first miss.
    pub fn check_all(&self, names: &[&str]) -> Result<()> {
        for name in names {
            match self {
                Self::Safe(file) => {
                    file.get(name)?;
                }
                Self::Pt(file) => {
                    file.archive.shape_of(name)?;
                }
            }
        }
        Ok(())
    }

    /// Resolve a tensor to a name/shape handle that outlives the borrow.
    ///
    /// Model structs own their [`Weights`] and keep handles next to each layer,
    /// which is how a 2.3 GB checkpoint is used in place instead of copied into
    /// owned vectors (a self-referential struct would not compile).
    pub fn handle(&self, name: &str) -> Result<Handle> {
        match self {
            Weights::Safe(file) => {
                let (shape, offset, len, dtype) = file
                    .map
                    .get(name)
                    .with_context(|| format!("missing tensor {name}"))?;
                Ok(Handle::Safe {
                    offset: *offset,
                    len: *len,
                    shape: shape.clone(),
                    dtype: *dtype,
                })
            }
            Weights::Pt(_) => Ok(Handle::Pt {
                name: name.to_string(),
                shape: self.shape_of(name)?,
            }),
        }
    }

    /// Borrow the data behind a handle.
    pub fn view<'a>(&'a self, handle: &Handle) -> Result<View<'a>> {
        match (self, handle) {
            (
                Weights::Safe(file),
                Handle::Safe {
                    offset,
                    len,
                    shape,
                    dtype,
                },
            ) => {
                if *dtype != SafeDtype::F32 {
                    bail!("view: tensor is {dtype:?}, not f32");
                }
                let bytes = &file.mmap[*offset..*offset + *len];
                let data: &'a [f32] = bytemuck::try_cast_slice(bytes)
                    .map_err(|e| anyhow::anyhow!("f32 payload is not 4-byte aligned ({e})"))?;
                Ok(View {
                    shape: shape.clone(),
                    data,
                })
            }
            (Weights::Pt(_), Handle::Pt { name, .. }) => self.get(name),
            _ => bail!("handle does not belong to this checkpoint"),
        }
    }

    /// Whether a tensor of this name exists in the checkpoint.
    pub fn contains(&self, name: &str) -> bool {
        match self {
            Weights::Safe(file) => file.map.contains_key(name),
            Weights::Pt(file) => file.archive.contains(name),
        }
    }

    /// Shape of a named tensor without copying its payload.
    pub fn shape_of(&self, name: &str) -> Result<Vec<usize>> {
        match self {
            Weights::Safe(file) => file
                .map
                .get(name)
                .map(|(s, _, _, _)| s.clone())
                .with_context(|| format!("missing tensor {name}")),
            Weights::Pt(file) => Ok(file.archive.shape_of(name)?.to_vec()),
        }
    }

    /// Read a tensor as owned f32 values (widening BF16 automatically).
    pub fn get_f32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        if let Self::Pt(file) = self {
            let t = file.archive.decode_tensor(name)?;
            return Ok((t.shape, t.data));
        }
        let shape = self.shape_of(name)?;
        let (bytes, dtype) = self.raw_bytes(name)?;
        let data = match dtype {
            SafeDtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            SafeDtype::BF16 => bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            other => bail!("{name}: cannot convert dtype {other:?} to f32"),
        };
        Ok((shape, data))
    }

    /// Raw little-endian bytes and dtype for a resolved safetensors handle.
    /// Packed W8 checkpoints address codes/scales through handles.
    pub fn raw_bytes_of<'a>(&'a self, handle: &Handle) -> Result<(&'a [u8], SafeDtype)> {
        match (self, handle) {
            (
                Weights::Safe(file),
                Handle::Safe {
                    offset, len, dtype, ..
                },
            ) => Ok((&file.mmap[*offset..*offset + *len], *dtype)),
            _ => bail!("raw_bytes_of: handle does not resolve to safetensors bytes"),
        }
    }

    /// Raw little-endian bytes and dtype for a tensor. Used by packed W8A8
    /// upload and the manifest; `.pt` tensors are always f32 here.
    pub fn raw_bytes<'a>(&'a self, name: &str) -> Result<(&'a [u8], SafeDtype)> {
        match self {
            Weights::Safe(file) => {
                let (_, offset, len, dtype) = file
                    .map
                    .get(name)
                    .with_context(|| format!("missing tensor {name}"))?;
                Ok((&file.mmap[*offset..*offset + *len], *dtype))
            }
            Weights::Pt(file) => {
                if cfg!(target_endian = "big") {
                    bail!("raw_bytes: converted torch f32 bytes require a little-endian host");
                }
                Ok((bytemuck::cast_slice(file.data(name)?), SafeDtype::F32))
            }
        }
    }
}

/// A resolved tensor identity: offsets for safetensors, a name for `.pt`.
#[derive(Clone, Debug)]
pub enum Handle {
    Safe {
        offset: usize,
        len: usize,
        shape: Vec<usize>,
        dtype: SafeDtype,
    },
    Pt {
        name: String,
        shape: Vec<usize>,
    },
}

impl Handle {
    pub fn shape(&self) -> &[usize] {
        match self {
            Handle::Safe { shape, .. } | Handle::Pt { shape, .. } => shape,
        }
    }
}

/// torch `weight_norm` folding: `w = g * v / ||v||`, where the norm runs over
/// every dimension except the first.
///
/// BigVGAN stores `weight_g` / `weight_v` pairs; the reference calls
/// `remove_weight_norm()` before inference, so the port performs the same
/// division once at load time and the kernels only ever see a plain weight.
pub fn fold_weight_norm(g: &[f32], v: View<'_>, what: &str) -> Result<Vec<f32>> {
    if v.shape.is_empty() {
        bail!("{what}: weight_norm value has no shape");
    }
    let out = v.shape[0];
    if g.len() != out {
        bail!(
            "{what}: weight_g has {} values for {out} output channels",
            g.len()
        );
    }
    let per = v.data.len() / out;
    let mut w = vec![0.0f32; v.data.len()];
    for o in 0..out {
        let row = &v.data[o * per..(o + 1) * per];
        let mut norm = 0.0f32;
        for &value in row {
            norm += value * value;
        }
        let scale = g[o] / norm.sqrt();
        for (dst, &value) in w[o * per..(o + 1) * per].iter_mut().zip(row) {
            *dst = value * scale;
        }
    }
    Ok(w)
}

/// BatchNorm1d/2d folding into the preceding convolution (eval mode):
/// `b' = (b - mean) * s + beta`, `w'[o] = w[o] * s[o]`, `s = gamma / sqrt(var + eps)`.
///
/// CAMPPlus and the Wav2Vec2-BERT feature front end keep BatchNorm in eval mode
/// for the whole inference, so folding removes 40+ normalization passes without
/// changing a single output value.
pub fn fold_conv_bn(
    conv_w: &[f32],
    conv_b: Option<&[f32]>,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    mean: &[f32],
    var: &[f32],
    out_channels: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let per = conv_w.len() / out_channels;
    let mut w = vec![0.0f32; conv_w.len()];
    let mut b = vec![0.0f32; out_channels];
    for o in 0..out_channels {
        let ga = gamma.map_or(1.0, |g| g[o]);
        let be = beta.map_or(0.0, |v| v[o]);
        let bias = conv_b.map_or(0.0, |v| v[o]);
        let scale = ga / (var[o] + eps).sqrt();
        for (dst, &value) in w[o * per..(o + 1) * per]
            .iter_mut()
            .zip(&conv_w[o * per..(o + 1) * per])
        {
            *dst = value * scale;
        }
        b[o] = (bias - mean[o]) * scale + be;
    }
    (w, b)
}

/// One row of an embedding table, copied out as f32 (used for the 32000x4096
/// text embedding, which is far too large to keep resident on an 8 GB card).
pub fn embedding_rows(table: View<'_>, ids: &[u32], what: &str) -> Result<Vec<f32>> {
    let (rows, dim) = table.mat(what)?;
    let mut out = Vec::with_capacity(ids.len() * dim);
    for &id in ids {
        let id = id as usize;
        if id >= rows {
            bail!("{what}: token id {id} outside the {rows}-row table");
        }
        out.extend_from_slice(&table.data[id * dim..(id + 1) * dim]);
    }
    Ok(out)
}
