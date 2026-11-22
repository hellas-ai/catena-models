//! Validated, mmap-backed weights with GPU borrows tied to their storage.
use crate::checkpoint::{GgufDtype, GpuRegistration, parse_gguf};
use anyhow::{Context, Result, bail, ensure};
use catena_lang::{
    codegen::GpuDialect,
    runtime::{MemOwn, MemRef, Runtime},
};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, tensor::Metadata};
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

pub mod preparation;
pub(crate) use preparation::{cast_to_bf16_source, widen_bf16_source};

/// Read only the length and JSON header of a shard. Tensor offsets in the
/// returned metadata are relative to the returned start of tensor data.
pub fn read_safetensors_header(
    mut reader: impl Read,
    file_bytes: u64,
) -> Result<(usize, Metadata)> {
    let mut length = [0; 8];
    reader.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    // This is the safetensors format's maximum JSON header size.
    ensure!(length <= 100_000_000, "safetensors header too large");
    let data_start = 8 + length;
    ensure!(data_start <= file_bytes, "truncated safetensors header");
    let mut json = vec![0; length as usize];
    reader.read_exact(&mut json)?;
    // Metadata's deserializer checks shapes, dtypes, contiguity and sizes.
    let metadata: Metadata = serde_json::from_slice(&json)?;
    ensure!(
        u64::try_from(metadata.data_len())? == file_bytes - data_start,
        "safetensors tensor data length mismatch"
    );
    Ok((usize::try_from(data_start)?, metadata))
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    file: usize,
    offset: usize,
    len: usize,
}
impl TensorInfo {
    /// Byte offset from the beginning of the original shard.
    pub fn byte_offset(&self) -> usize {
        self.offset
    }
}
struct Shard {
    registration: Option<GpuRegistration>,
    bytes: Mmap,
    file: File,
}

pub(crate) struct MappedWeight {
    registration: GpuRegistration,
    _bytes: Mmap,
    offset: usize,
    len: usize,
}

impl MappedWeight {
    pub(crate) fn from_file(file: &File, offset: usize, len: usize) -> Result<Self> {
        // SAFETY: sysconf with _SC_PAGESIZE has no pointer arguments.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page_size > 0, "could not determine the host page size");
        let within_page = offset % page_size as usize;
        // SAFETY: callers supply a validated tensor range in an immutable file.
        let bytes = unsafe {
            MmapOptions::new()
                .offset((offset - within_page) as u64)
                .len(within_page + len)
                .map(file)?
        };
        Self::new(bytes, within_page, len)
    }

    pub(crate) fn new(bytes: Mmap, offset: usize, len: usize) -> Result<Self> {
        let registration = GpuRegistration::new(&bytes, GpuDialect::Hip)?;
        Ok(Self {
            registration,
            _bytes: bytes,
            offset,
            len,
        })
    }

    pub(crate) fn gpu_ref(&self) -> Result<MemRef<'_>> {
        self.registration.reference(self.offset, self.len)
    }
}
pub struct Weights {
    shards: Vec<Shard>,
    pub tensors: BTreeMap<String, TensorInfo>,
    converted: BTreeMap<String, MemOwn>,
    mapped: BTreeMap<String, MappedWeight>,
    map_whole_shards: bool,
}

pub(crate) struct GgufBinding {
    pub name: String,
    pub tensor: String,
    pub shape: Vec<usize>,
    /// Select one row-major slice of a tensor stacked on its outer axis.
    pub slice: Option<(usize, usize)>,
}

impl Weights {
    pub(crate) fn open_gguf(files: &[(&Path, Vec<GgufBinding>)]) -> Result<Self> {
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        for (path, bindings) in files {
            let file =
                File::open(path).with_context(|| format!("opening GGUF {}", path.display()))?;
            // SAFETY: the checkpoint remains immutable while its weights are in use.
            let bytes = unsafe { MmapOptions::new().map(&file)? };
            let (data, inventory) = parse_gguf(&bytes)
                .with_context(|| format!("parsing BF16 GGUF {}", path.display()))?;
            for binding in bindings {
                let info = inventory
                    .get(&binding.tensor)
                    .with_context(|| format!("{} is missing {}", path.display(), binding.tensor))?;
                let (shape, index) = if let Some((count, index)) = binding.slice {
                    ensure!(
                        index < count && info.shape.first() == Some(&count),
                        "{} has an invalid stack shape {:?}",
                        binding.tensor,
                        info.shape
                    );
                    (&info.shape[1..], index)
                } else {
                    (info.shape.as_slice(), 0)
                };
                // GGUF exporters squeeze conv tap axes and expand some biases.
                let dimensions = |shape: &[usize]| {
                    shape
                        .iter()
                        .copied()
                        .filter(|&n| n != 1)
                        .collect::<Vec<_>>()
                };
                ensure!(
                    dimensions(shape) == dimensions(&binding.shape),
                    "{} has shape {:?}, expected {:?} for {}",
                    binding.tensor,
                    shape,
                    binding.shape,
                    binding.name
                );
                let len = binding
                    .shape
                    .iter()
                    .try_fold(info.dtype.element_size(), |bytes, n| bytes.checked_mul(*n))
                    .context("GGUF tensor byte count overflow")?;
                let offset = index
                    .checked_mul(len)
                    .and_then(|offset| offset.checked_add(info.relative_offset))
                    .and_then(|offset| offset.checked_add(data))
                    .context("GGUF tensor offset overflow")?;
                ensure!(
                    offset <= bytes.len() && len <= bytes.len() - offset,
                    "{} extends past the GGUF file",
                    binding.tensor
                );
                let dtype = match info.dtype {
                    GgufDtype::Bf16 => Dtype::BF16,
                    GgufDtype::F16 => Dtype::F16,
                    GgufDtype::F32 => Dtype::F32,
                };
                ensure!(
                    tensors
                        .insert(
                            binding.name.clone(),
                            TensorInfo {
                                shape: binding.shape.clone(),
                                dtype,
                                file: shards.len(),
                                offset,
                                len,
                            }
                        )
                        .is_none(),
                    "duplicate GGUF binding {}",
                    binding.name
                );
            }
            shards.push(Shard {
                registration: None,
                bytes,
                file,
            });
        }
        Ok(Self {
            shards,
            tensors,
            converted: BTreeMap::new(),
            mapped: BTreeMap::new(),
            map_whole_shards: true,
        })
    }

    pub fn open(checkpoint: &Path) -> Result<Self> {
        let mut weights = Self::open_selected(checkpoint, &|_| true)?;
        weights.map_whole_shards = true;
        Ok(weights)
    }
    pub(crate) fn open_selected(
        checkpoint: &Path,
        selected: &dyn Fn(&str) -> bool,
    ) -> Result<Self> {
        let start = std::time::Instant::now();
        let mut indexed: Option<crate::hfhub::SafetensorsIndex> =
            if checkpoint.to_string_lossy().ends_with(".index.json") {
                Some(crate::hfhub::read_json(checkpoint)?)
            } else {
                None
            };
        if let Some(index) = &mut indexed {
            index.shards()?; // Validate filenames before filtering the index.
            index.weight_map.retain(|name, _| selected(name));
        }
        let paths: Vec<PathBuf> = if let Some(i) = &indexed {
            i.shards()?
                .into_iter()
                .map(|n| checkpoint.parent().unwrap().join(n))
                .collect()
        } else {
            vec![checkpoint.to_owned()]
        };
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        for path in &paths {
            let file = File::open(path)
                .with_context(|| format!("missing checkpoint {}", path.display()))?;
            // SAFETY: model files are immutable for the lifetime of this loader.
            let bytes = unsafe { MmapOptions::new().map(&file)? };
            let (data_start, metadata) = read_safetensors_header(&bytes[..], bytes.len() as u64)
                .with_context(|| format!("invalid safetensors {}", path.display()))?;
            for (name, t) in metadata.tensors() {
                if !selected(&name) {
                    continue;
                }
                ensure!(!tensors.contains_key(&name), "duplicate tensor {name}");
                if let Some(i) = &indexed {
                    let declared = i
                        .weight_map
                        .get(&name)
                        .with_context(|| format!("unindexed tensor {name}"))?;
                    ensure!(
                        checkpoint.parent().unwrap().join(declared) == *path,
                        "shard index mismatch for {name}"
                    );
                }
                tensors.insert(
                    name,
                    TensorInfo {
                        shape: t.shape.clone(),
                        dtype: t.dtype,
                        file: shards.len(),
                        offset: data_start + t.data_offsets.0,
                        len: t.data_offsets.1 - t.data_offsets.0,
                    },
                );
            }
            shards.push(Shard {
                registration: None,
                bytes,
                file,
            });
        }
        if let Some(i) = indexed {
            ensure!(
                i.weight_map.len() == tensors.len()
                    && i.weight_map.keys().all(|k| tensors.contains_key(k)),
                "incomplete shard index"
            );
        }
        startup_timing(
            &format!("{} checkpoint metadata/mmap", checkpoint.display()),
            start,
        );
        Ok(Self {
            shards,
            tensors,
            converted: BTreeMap::new(),
            mapped: BTreeMap::new(),
            map_whole_shards: false,
        })
    }
    pub fn validate(&self, name: &str, shape: &[usize]) -> Result<()> {
        let t = self.validate_shape(name, shape)?;
        ensure!(
            matches!(t.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            "{name}: unsupported dtype {:?}",
            t.dtype
        );
        Ok(())
    }
    pub(crate) fn validate_shape(&self, name: &str, shape: &[usize]) -> Result<&TensorInfo> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            t.shape == shape,
            "{name}: expected shape {shape:?}, got {:?}",
            t.shape
        );
        Ok(t)
    }
    pub(crate) fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(&self.shards[t.file].bytes[t.offset..t.offset + t.len])
    }
    /// Upload an original tensor's bytes without changing its element type.
    pub fn upload_raw(&self, runtime: &Runtime, name: &str) -> Result<MemOwn> {
        let (words, tail) = self.raw_bytes(name)?.as_chunks::<2>();
        ensure!(
            tail.is_empty(),
            "{name}: expected a whole number of 16-bit words"
        );
        let words: Vec<_> = words.iter().map(|word| u16::from_le_bytes(*word)).collect();
        Ok(runtime.mem_u16(&words)?)
    }

    pub fn host_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let bytes = &self.shards[t.file].bytes[t.offset..t.offset + t.len];
        match t.dtype {
            Dtype::BF16 => Ok(bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect()),
            Dtype::F16 => Ok(bytes
                .chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect()),
            Dtype::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()),
            d => bail!("cannot convert {name} from {d:?}"),
        }
    }
    pub(crate) fn host_bf16(&self, name: &str) -> Result<Vec<u16>> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if t.dtype != Dtype::BF16 {
            return Ok(bf16(&self.host_f32(name)?));
        }
        let bytes = &self.shards[t.file].bytes[t.offset..t.offset + t.len];
        Ok(bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect())
    }
    pub fn prepare(
        &mut self,
        runtime: &Runtime,
        names: &[String],
        f32_storage: bool,
    ) -> Result<()> {
        let start = std::time::Instant::now();
        for name in names {
            self.prepare_tensor(runtime, name, f32_storage)?;
        }
        startup_timing(
            if f32_storage {
                "weights F32 conversion/upload"
            } else {
                "weights BF16 registration/upload"
            },
            start,
        );
        Ok(())
    }
    pub(crate) fn prepare_tensor(
        &mut self,
        runtime: &Runtime,
        name: &str,
        f32_storage: bool,
    ) -> Result<()> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if f32_storage {
            self.converted
                .insert(name.to_owned(), runtime.mem_f32(&self.host_f32(name)?)?);
        // CUDA weights live in device memory. HIP can map aligned BF16 tensors.
        } else if t.dtype != Dtype::BF16
            || runtime.dialect() == GpuDialect::Cuda
            || t.offset % 2 != 0
        {
            self.converted
                .insert(name.to_owned(), runtime.mem_u16(&self.host_bf16(name)?)?);
        } else if !self.map_whole_shards {
            self.prepare_bf16_mapping(name)?;
        } else if self.shards[t.file].registration.is_none() {
            self.shards[t.file].registration = Some(GpuRegistration::new(
                &self.shards[t.file].bytes,
                runtime.dialect(),
            )?);
        }
        Ok(())
    }
    pub(crate) fn insert_prepared(&mut self, name: &str, mem: MemOwn) -> Result<()> {
        ensure!(self.tensors.contains_key(name), "missing tensor {name}");
        self.converted.insert(name.to_owned(), mem);
        Ok(())
    }
    /// Give the GPU a view of the original tensor without changing its element
    /// type. HIP can map aligned mmap ranges directly; CUDA and misaligned
    /// views need their own allocation.
    pub fn prepare_raw(&mut self, runtime: &Runtime, name: &str) -> Result<()> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if runtime.dialect() == GpuDialect::Cuda
            || !tensor
                .offset
                .is_multiple_of(tensor.dtype.bitsize().div_ceil(8))
        {
            let memory = self.upload_raw(runtime, name)?;
            self.converted.insert(name.to_owned(), memory);
        } else if !self.map_whole_shards {
            let mapping =
                MappedWeight::from_file(&self.shards[tensor.file].file, tensor.offset, tensor.len)?;
            self.mapped.insert(name.to_owned(), mapping);
        } else if self.shards[tensor.file].registration.is_none() {
            self.shards[tensor.file].registration = Some(GpuRegistration::new(
                &self.shards[tensor.file].bytes,
                runtime.dialect(),
            )?);
        }
        Ok(())
    }
    /// Map only the tensor's pages so unused or repacked tensors stay pageable.
    pub(crate) fn prepare_bf16_mapping(&mut self, name: &str) -> Result<()> {
        let t = &self.tensors[name];
        ensure!(
            t.dtype == Dtype::BF16 && t.offset % 2 == 0,
            "{name}: expected aligned BF16"
        );
        let mapping = MappedWeight::from_file(&self.shards[t.file].file, t.offset, t.len)?;
        self.mapped.insert(name.to_owned(), mapping);
        Ok(())
    }
    pub fn gpu_ref(&self, name: &str) -> Result<MemRef<'_>> {
        if let Some(m) = self.converted.get(name) {
            return Ok(m.as_ref());
        }
        if let Some(m) = self.mapped.get(name) {
            return m.gpu_ref();
        }
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        self.shards[t.file]
            .registration
            .as_ref()
            .context("weights not prepared")?
            .reference(t.offset, t.len)
    }
    pub fn byte_len(&self) -> usize {
        self.shards.iter().map(|s| s.bytes.len()).sum()
    }
}

/// Round F32 to nearest-even BF16; preserve NaNs.
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        ((bits >> 16) as u16) | 0x0040
    } else {
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
}
pub fn bf16(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(f32_to_bf16).collect()
}
pub(crate) fn startup_timing(stage: &str, start: std::time::Instant) {
    if std::env::var_os("CATENA_STARTUP_TIMINGS").is_some() {
        eprintln!("[startup] {stage}: {:.4}s", start.elapsed().as_secs_f64());
    }
}

pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// IEEE half precision, including subnormals and non-finite values.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let mantissa = u32::from(bits & 1023);
    if exponent == 0 {
        let value = mantissa as f32 * 2_f32.powi(-24);
        if sign == 0 { value } else { -value }
    } else {
        f32::from_bits(
            sign | (if exponent == 31 { 255 } else { exponent + 112 } << 23) | (mantissa << 13),
        )
    }
}

#[cfg(test)]
mod half_tests {
    #[test]
    fn half_conversion_covers_special_values_and_subnormals() {
        use super::f16_to_f32;
        assert_eq!(f16_to_f32(0x3c00), 1.);
        assert_eq!(f16_to_f32(0xc000), -2.);
        assert_eq!(f16_to_f32(1), 2_f32.powi(-24));
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0_f32).to_bits());
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}

#[cfg(test)]
mod header_tests {
    use super::*;

    #[test]
    fn header_only_reader_checks_ranges_against_the_complete_file() {
        let json = br#"{"v":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json);
        let size = bytes.len() as u64 + 4;
        let (start, metadata) = read_safetensors_header(bytes.as_slice(), size).unwrap();
        assert_eq!(start, bytes.len());
        assert_eq!(metadata.info("v").unwrap().data_offsets, (0, 4));
        for wrong_size in [size - 5, size - 1, size + 1] {
            assert!(read_safetensors_header(bytes.as_slice(), wrong_size).is_err());
        }
        assert!(read_safetensors_header(&bytes[..bytes.len() - 1], size).is_err());
        assert!(read_safetensors_header(&u64::MAX.to_le_bytes()[..], u64::MAX).is_err());
    }
}
