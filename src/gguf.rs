//! Minimal GGUF v2/v3 reader. Metadata and token embeddings come from a memory
//! map; weights are read tensor by tensor while loading.

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::I8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::I16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::I32(v) => v as u64,
            Value::U64(v) => v,
            Value::I64(v) => v as u64,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        Some(match *self {
            Value::F32(v) => v,
            Value::F64(v) => v as f32,
            _ => self.as_u64()? as f32,
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

/// ggml tensor types we know about. Only a subset have GPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    BF16,
    Other(u32),
}

impl GgmlType {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            20 => Self::IQ4_NL,
            30 => Self::BF16,
            o => Self::Other(o),
        }
    }
    /// (elements per block, bytes per block)
    pub fn block(&self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2_K => (256, 84),
            Self::Q3_K => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::IQ4_NL => (32, 18),
            Self::Other(_) => (1, 0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
    /// which file of a split model holds it
    pub file: usize,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn n_bytes(&self) -> usize {
        let (be, bb) = self.ty.block();
        (self.n_elems() as usize / be) * bb
    }
}

/// (part, count) of a split model's file name `*-0000P-of-0000N.gguf`.
fn split_part(p: &Path) -> Option<(usize, usize)> {
    let name = p.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (rest, n) = name.rsplit_once("-of-")?;
    let (_, part) = rest.rsplit_once('-')?;
    if part.len() != 5 || n.len() != 5 {
        return None;
    }
    Some((part.parse().ok()?, n.parse().ok()?))
}

/// The second and later files of a split model: opened through the first.
pub fn is_continuation(p: &Path) -> bool {
    split_part(p).is_some_and(|(part, _)| part > 1)
}

/// A model's name from its path: the file stem, without a split suffix.
pub fn model_stem(p: &Path) -> String {
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match split_part(p) {
        Some((_, n)) => stem.strip_suffix(&format!("-00001-of-{n:05}")).map(str::to_string).unwrap_or(stem),
        None => stem,
    }
}

/// Bytes on disk of a model, all of a split model's files included.
pub fn model_size(p: &Path) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    match (split_part(p), p.file_name().and_then(|n| n.to_str())) {
        (Some((1, n)), Some(name)) => {
            let tag = format!("-00001-of-{n:05}.gguf");
            let stem = name.strip_suffix(&tag).unwrap_or(name);
            (1..=n).map(|i| size(&p.with_file_name(format!("{stem}-{i:05}-of-{n:05}.gguf")))).sum()
        }
        _ => size(p),
    }
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    kv_end: usize,
    /// one per file: a model split by llama-gguf-split has several
    parts: Vec<Part>,
}

struct Part {
    map: Mmap,
    file: File,
    data_start: usize,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("gguf: unexpected EOF");
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into()?)),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => bail!("gguf: unknown value type {t}"),
        })
    }
}

impl Gguf {
    /// Open a GGUF file. The first file of a split model (`*-00001-of-0000N.gguf`)
    /// brings in the others, and their tensors are listed as one model.
    pub fn open(path: &Path) -> Result<Self> {
        let (meta, mut tensors, kv_end, part) = Self::open_one(path, 0)?;
        let mut parts = vec![part];
        let n_split = meta.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        if n_split > 1 {
            let name = path.file_name().and_then(|n| n.to_str()).context("split model path")?;
            let tag = format!("-00001-of-{n_split:05}.gguf");
            let stem = name.strip_suffix(&tag).with_context(|| format!("{name}: a split model must be opened by its first file (*{tag})"))?;
            for i in 2..=n_split {
                let p = path.with_file_name(format!("{stem}-{i:05}-of-{n_split:05}.gguf"));
                let (_, t, _, part) = Self::open_one(&p, i - 1)?;
                tensors.extend(t);
                parts.push(part);
            }
            let want = meta.get("split.tensors.count").and_then(|v| v.as_u64());
            if let Some(w) = want {
                ensure!(w as usize == tensors.len(), "split model lists {w} tensors, its files hold {}", tensors.len());
            }
        }
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { meta, tensors, by_name, kv_end, parts })
    }

    #[allow(clippy::type_complexity)]
    fn open_one(path: &Path, index: usize) -> Result<(HashMap<String, Value>, Vec<TensorInfo>, usize, Part)> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { Mmap::map(&f)? };
        let mut c = Cursor { b: &map, p: 0 };
        if c.take(4)? != b"GGUF" {
            bail!("{}: not a GGUF file", path.display());
        }
        let ver = c.u32()?;
        if ver < 2 {
            bail!("GGUF v{ver} unsupported");
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let k = c.string()?;
            let t = c.u32()?;
            meta.insert(k, c.value(t)?);
        }
        let kv_end = c.p;
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ty = GgmlType::from_u32(c.u32()?);
            let offset = c.u64()?;
            tensors.push(TensorInfo { name, dims, ty, offset, file: index });
        }
        let align = meta
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let data_start = c.p.div_ceil(align) * align;
        if let Some(t) = tensors.iter().max_by_key(|t| t.offset) {
            ensure!(data_start + t.offset as usize + t.n_bytes() <= map.len(), "{}: file is truncated", path.display());
        }
        Ok((meta, tensors, kv_end, Part { map, file: f, data_start }))
    }

    /// The key/value section as stored (between the 24-byte header and the tensor infos).
    pub fn raw_kv(&self) -> &[u8] {
        &self.parts[0].map[24..self.kv_end]
    }
    pub fn alignment(&self) -> usize {
        self.meta.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize
    }

    pub fn get(&self, k: &str) -> Option<&Value> {
        self.meta.get(k)
    }
    pub fn u(&self, k: &str) -> Result<u64> {
        self.get(k).and_then(|v| v.as_u64()).with_context(|| format!("missing metadata {k}"))
    }
    pub fn f(&self, k: &str) -> Option<f32> {
        self.get(k).and_then(|v| v.as_f32())
    }
    pub fn s(&self, k: &str) -> Option<&str> {
        self.get(k).and_then(|v| v.as_str())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }
    /// Read a whole tensor with one large request. Used when loading weights:
    /// faulting the map from many threads seeks all over a spinning disk.
    pub fn read(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        let mut v = vec![0; t.n_bytes()];
        let p = &self.parts[t.file];
        p.file
            .read_exact_at(&mut v, (p.data_start + t.offset as usize) as u64)
            .with_context(|| format!("reading tensor {}", t.name))?;
        Ok(v)
    }

    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        let p = &self.parts[t.file];
        let s = p.data_start + t.offset as usize;
        &p.map[s..s + t.n_bytes()]
    }
}
