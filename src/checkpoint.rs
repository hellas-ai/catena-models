use std::{
    collections::{BTreeSet, HashMap, HashSet},
    env,
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    fs::{self, File},
    path::{Path, PathBuf},
    ptr::NonNull,
};

use anyhow::{Context, Result, bail, ensure};
use catena_lang::{codegen::GpuDialect, runtime::MemRef};
use libloading::{Library, Symbol};
use memmap2::{Mmap, MmapOptions};

use crate::{
    spec::{ModelArchitecture, ModelConfig, TensorSpec, WeightDtype, weight_specs},
    weights::MappedWeight,
};

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: usize = 32;
const HOST_REGISTER_MAPPED: c_uint = 0x2;
// AMD-specific: immutable weights need only kernel-boundary coherence and can
// use the cache-friendly coarse-grained mapping.
const HIP_EXT_HOST_REGISTER_COARSE_GRAINED: c_uint = 0x8;

type HostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type HostGetDevicePointer = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int;
type HostUnregister = unsafe extern "C" fn(*mut c_void) -> c_int;
type DeviceMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type DeviceMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type DeviceFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufDtype {
    F16,
    F32,
    Bf16,
}

impl GgufDtype {
    fn from_ggml_type(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            30 => Ok(Self::Bf16),
            other => bail!("unsupported GGUF tensor type {other}; expected F32, BF16 or F16"),
        }
    }

    pub(crate) fn element_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TensorInfo {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: GgufDtype,
    pub(crate) relative_offset: usize,
}

#[derive(Debug, Default)]
pub(crate) struct GgufTokenizerMetadata {
    pub(crate) chat_template: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) pre: Option<String>,
    pub(crate) tokens: Vec<String>,
    pub(crate) merges: Vec<String>,
    pub(crate) token_types: Vec<i32>,
    pub(crate) special_token_ids: Vec<u32>,
    pub(crate) bos_token_id: Option<u32>,
    pub(crate) eos_token_id: Option<u32>,
    pub(crate) add_bos_token: bool,
    pub(crate) add_eos_token: bool,
}

struct GgufFile {
    path: PathBuf,
    bytes: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorView {
    pub(crate) dtype: GgufDtype,
    file_index: usize,
    pub(crate) file_offset: usize,
    pub(crate) byte_len: usize,
}

/// Immutable GGUF data available in the GPU address space.
pub struct Checkpoint {
    files: Vec<GpuGgufFile>,
    tensor_files: HashMap<String, usize>,
}

/// GPU storage must be dropped before its backing mapping.
struct GpuGgufFile {
    storage: GpuStorage,
    file: GgufFile,
}

enum GpuStorage {
    HostMapped(GpuRegistration),
    CudaDevice(CudaDeviceCopy),
    Selected(HashMap<usize, ResidentTensor>),
}

enum ResidentTensor {
    Hip(MappedWeight),
    Cuda(CudaDeviceCopy),
}

impl Checkpoint {
    /// Open either one GGUF, any member of a standard GGUF shard set, or a
    /// directory containing GGUF shards.
    pub fn open(path: impl AsRef<Path>, config: &ModelConfig) -> Result<Self> {
        Self::open_with_dialect(path, config, GpuDialect::Hip)
    }

    pub fn open_with_dialect(
        path: impl AsRef<Path>,
        config: &ModelConfig,
        dialect: GpuDialect,
    ) -> Result<Self> {
        let specs = weight_specs(config)?;
        Self::open_inventory(path, &specs, Some(config), &[], dialect)
    }

    pub(crate) fn open_prefix(
        path: &Path,
        full: &ModelConfig,
        specs: &[TensorSpec],
        dialect: GpuDialect,
    ) -> Result<Self> {
        let files = open_gguf_files(path)?;
        let (tensor_files, views) = select_prefix_views(&files, full, specs)?;
        Self::prepare_views(files, tensor_files, views, dialect)
    }

    pub(crate) fn open_selected(
        path: &Path,
        config: &ModelConfig,
        inventory: &[TensorSpec],
        resident: &[TensorSpec],
        dialect: GpuDialect,
    ) -> Result<Self> {
        let files = open_gguf_files(path)?;
        let tensor_files = validate_files(&files, inventory, Some(config), &[])?;
        let views = group_views(&files, &tensor_files, resident)?;
        Self::prepare_views(files, tensor_files, views, dialect)
    }

    fn prepare_views(
        files: Vec<GgufFile>,
        tensor_files: HashMap<String, usize>,
        views: Vec<Vec<TensorView>>,
        dialect: GpuDialect,
    ) -> Result<Self> {
        let files = files
            .into_iter()
            .zip(views)
            .map(|(file, views)| {
                let resident = prepare_selected(&file, views, dialect).with_context(|| {
                    format!("preparing retained tensors from {}", file.path.display())
                })?;
                Ok(GpuGgufFile {
                    storage: GpuStorage::Selected(resident),
                    file,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            files,
            tensor_files,
        })
    }

    pub(crate) fn open_inventory(
        path: impl AsRef<Path>,
        specs: &[TensorSpec],
        config: Option<&ModelConfig>,
        auxiliary_prefixes: &[&str],
        dialect: GpuDialect,
    ) -> Result<Self> {
        let files = open_gguf_files(path.as_ref())?;
        let tensor_files = validate_files(&files, specs, config, auxiliary_prefixes)?;
        let gpu_files = files
            .into_iter()
            .map(|file| {
                let storage = match dialect {
                    GpuDialect::Hip => GpuRegistration::new(&file.bytes, dialect)
                        .map(GpuStorage::HostMapped)
                        .with_context(|| {
                            format!(
                                "failed to register GGUF {} with {dialect:?}",
                                file.path.display()
                            )
                        })?,
                    GpuDialect::Cuda => CudaDeviceCopy::new(&file.bytes)
                        .map(GpuStorage::CudaDevice)
                        .with_context(|| {
                            format!(
                                "failed to copy GGUF {} to CUDA device memory",
                                file.path.display()
                            )
                        })?,
                };
                Ok(GpuGgufFile { storage, file })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            files: gpu_files,
            tensor_files,
        })
    }

    pub fn tensor_view(&self, spec: &TensorSpec) -> Result<TensorView> {
        let file_index = *self
            .tensor_files
            .get(&spec.gguf_name)
            .with_context(|| format!("GGUF is missing {}", spec.gguf_name))?;
        self.files[file_index].file.tensor_view(spec, file_index)
    }

    /// Borrow one GGUF payload range as GPU-visible memory.
    pub fn gpu_ref<'a>(&'a self, view: &TensorView) -> Result<MemRef<'a>> {
        let end = view
            .file_offset
            .checked_add(view.byte_len)
            .context("GGUF device view range overflowed")?;
        let gpu_file = self
            .files
            .get(view.file_index)
            .context("GGUF device view refers to an unknown shard")?;
        ensure!(
            end <= gpu_file.file.bytes.len(),
            "GGUF device view is out of bounds"
        );
        match &gpu_file.storage {
            GpuStorage::HostMapped(mapping) => mapping.reference(view.file_offset, view.byte_len),
            GpuStorage::CudaDevice(copy) => copy.reference(view.file_offset, view.byte_len),
            GpuStorage::Selected(tensors) => match tensors
                .get(&view.file_offset)
                .context("GGUF tensor was not retained")?
            {
                ResidentTensor::Hip(mapping) => mapping.gpu_ref(),
                ResidentTensor::Cuda(copy) => copy.reference(0, view.byte_len),
            },
        }
    }

    pub(crate) fn raw_bytes(&self, view: &TensorView) -> Result<&[u8]> {
        let file = self
            .files
            .get(view.file_index)
            .context("unknown GGUF shard")?;
        let end = view
            .file_offset
            .checked_add(view.byte_len)
            .context("tensor range overflow")?;
        file.file
            .bytes
            .get(view.file_offset..end)
            .context("tensor range out of bounds")
    }

    /// Small F16 vision patchifiers are widened once at load time.
    pub(crate) fn f16_values(&self, view: &TensorView) -> Result<Vec<f32>> {
        ensure!(view.dtype == GgufDtype::F16, "expected an F16 tensor");
        Ok(self
            .raw_bytes(view)?
            .chunks_exact(2)
            .map(|b| crate::weights::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    }

    pub fn storage_byte_len(&self) -> usize {
        self.files.iter().map(|file| file.file.bytes.len()).sum()
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }
}

/// The shard holding each of `specs`, after the inventory, shape and dtype
/// checks of loading. A prefix model is checked against its `full` model.
pub(crate) fn tensor_paths(
    path: &Path,
    config: &ModelConfig,
    full: Option<&ModelConfig>,
    specs: &[TensorSpec],
) -> Result<Vec<PathBuf>> {
    let files = open_gguf_files(path)?;
    let inventory = match full {
        Some(full) => validate_files(&files, &weight_specs(full)?, Some(full), &[])?,
        None => validate_files(&files, specs, Some(config), &[])?,
    };
    specs
        .iter()
        .map(|spec| {
            let &index = inventory
                .get(&spec.gguf_name)
                .with_context(|| format!("GGUF is missing {}", spec.gguf_name))?;
            files[index].tensor_view(spec, index)?;
            Ok(files[index].path.clone())
        })
        .collect()
}

fn open_gguf_files(path: &Path) -> Result<Vec<GgufFile>> {
    resolve_gguf_paths(path)?
        .iter()
        .map(GgufFile::open)
        .collect()
}

fn select_prefix_views(
    files: &[GgufFile],
    full: &ModelConfig,
    specs: &[TensorSpec],
) -> Result<(HashMap<String, usize>, Vec<Vec<TensorView>>)> {
    let full_inventory = validate_files(files, &weight_specs(full)?, Some(full), &[])?;
    let views = group_views(files, &full_inventory, specs)?;
    let selected = specs
        .iter()
        .map(|spec| (spec.gguf_name.clone(), full_inventory[&spec.gguf_name]))
        .collect();
    Ok((selected, views))
}

fn group_views(
    files: &[GgufFile],
    inventory: &HashMap<String, usize>,
    specs: &[TensorSpec],
) -> Result<Vec<Vec<TensorView>>> {
    let mut seen = HashSet::new();
    let mut views = vec![Vec::new(); files.len()];
    for spec in specs.iter().filter(|spec| seen.insert(&spec.gguf_name)) {
        let &file_index = inventory
            .get(&spec.gguf_name)
            .with_context(|| format!("GGUF is missing retained tensor {}", spec.gguf_name))?;
        views[file_index].push(files[file_index].tensor_view(spec, file_index)?);
    }
    Ok(views)
}

fn prepare_selected(
    file: &GgufFile,
    views: Vec<TensorView>,
    dialect: GpuDialect,
) -> Result<HashMap<usize, ResidentTensor>> {
    let host_file = (dialect == GpuDialect::Hip && !views.is_empty())
        .then(|| File::open(&file.path))
        .transpose()?;
    views
        .into_iter()
        .map(|view| {
            let start = view.file_offset;
            let len = view.byte_len;
            let tensor = if let Some(host_file) = &host_file {
                ResidentTensor::Hip(MappedWeight::from_file(host_file, start, len)?)
            } else {
                ResidentTensor::Cuda(CudaDeviceCopy::new(&file.bytes[start..start + len])?)
            };
            Ok((start, tensor))
        })
        .collect()
}

pub(crate) fn resolve_gguf_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_dir() {
        let mut paths = fs::read_dir(path)
            .with_context(|| format!("failed to read GGUF directory {}", path.display()))?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.retain(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        });
        paths.sort();
        ensure!(
            !paths.is_empty(),
            "GGUF directory {} contains no .gguf files",
            path.display()
        );
        return Ok(paths);
    }

    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some(stem) = file_name.strip_suffix(".gguf") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some((numbered_prefix, total_text)) = stem.rsplit_once("-of-") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some((prefix, index_text)) = numbered_prefix.rsplit_once('-') else {
        return Ok(vec![path.to_path_buf()]);
    };
    if index_text.is_empty()
        || total_text.is_empty()
        || !index_text.bytes().all(|byte| byte.is_ascii_digit())
        || !total_text.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Ok(vec![path.to_path_buf()]);
    }
    let index = index_text
        .parse::<usize>()
        .context("invalid GGUF shard index")?;
    let total = total_text
        .parse::<usize>()
        .context("invalid GGUF shard count")?;
    ensure!(
        total > 0 && index > 0 && index <= total,
        "invalid GGUF shard {index} of {total} in {}",
        path.display()
    );
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let paths = (1..=total)
        .map(|shard| {
            parent.join(format!(
                "{prefix}-{shard:0width$}-of-{total_text}.gguf",
                width = index_text.len()
            ))
        })
        .collect();
    Ok(paths)
}

pub(crate) fn read_gguf_tokenizer_metadata(
    path: impl AsRef<Path>,
) -> Result<Option<GgufTokenizerMetadata>> {
    let paths = resolve_gguf_paths(path.as_ref())?;
    let path = paths
        .first()
        .context("GGUF path resolution returned no files")?;
    let file = File::open(path)
        .with_context(|| format!("failed to open GGUF tokenizer source {}", path.display()))?;
    // SAFETY: only metadata is read from this temporary read-only mapping.
    let bytes = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("failed to map GGUF tokenizer source {}", path.display()))?;
    parse_gguf_tokenizer_metadata(&bytes)
        .with_context(|| format!("failed to parse GGUF tokenizer metadata {}", path.display()))
}

/// Read selected small metadata without materializing the tokenizer vocabulary.
pub(crate) fn read_metadata(path: &Path) -> Result<HashMap<String, serde_json::Value>> {
    let file = GgufFile::open(&path)?;
    let mut c = Cursor::new(&file.bytes);
    c.take(16)?;
    let count = c.usize_u64("metadata count")?;
    let mut out = HashMap::new();
    for _ in 0..count {
        let key = c.string("metadata key")?.to_owned();
        let ty = ValueType::from_u32(c.u32()?)?;
        if key.starts_with("clip.")
            || key.ends_with("rope.dimension_sections")
            || key == "general.architecture"
            || key == "lfm3.attention.causal"
            || key.starts_with("lfm3.decision.")
            || key == "tokenizer.chat_template.systemone"
            || matches!(
                key.as_str(),
                "qwen4exp.ple.layer_multipliers"
                    | "qwen4exp.ple.head_offsets"
                    | "qwen4exp.ple.head_vocab_sizes"
            )
        {
            out.insert(key, c.json_value(ty)?);
        } else {
            c.skip_value(ty, 0)?;
        }
    }
    Ok(out)
}

pub(crate) fn tensor_inventory(path: &Path) -> Result<HashMap<String, (Vec<usize>, GgufDtype)>> {
    let file = GgufFile::open(&path)?;
    Ok(file
        .tensors
        .iter()
        .map(|(name, t)| (name.clone(), (t.shape.clone(), t.dtype)))
        .collect())
}

pub fn read_gguf_model_config(path: impl AsRef<Path>) -> Result<ModelConfig> {
    let paths = resolve_gguf_paths(path.as_ref())?;
    let path = paths
        .first()
        .context("GGUF path resolution returned no files")?;
    let file = File::open(path)
        .with_context(|| format!("failed to open GGUF metadata source {}", path.display()))?;
    // SAFETY: this temporary read-only mapping is used only for header metadata.
    let bytes = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("failed to map GGUF metadata source {}", path.display()))?;
    let mut config = parse_gguf_model_config(&bytes)
        .with_context(|| format!("failed to parse model metadata from {}", path.display()))?;
    config.output_weight_tied = true;
    for path in paths {
        let gguf = GgufFile::open(&path)?;
        ensure!(
            gguf.tensors
                .values()
                .all(|tensor| tensor.dtype != GgufDtype::F16),
            "language GGUF weights must be BF16/F32; F16 is supported only for vision tensors"
        );
        if gguf.tensors.contains_key("output.weight") {
            config.output_weight_tied = false;
        }
    }
    Ok(config)
}

/// Validate every tensor header in a shard set without registering or reading
/// the tensor payloads.
pub fn validate_gguf_tensors(path: impl AsRef<Path>, config: &ModelConfig) -> Result<()> {
    let path = path.as_ref();
    let specs = if config.qwen4.is_some() {
        crate::qwen4_checkpoint::gguf_inventory(path, config)?
    } else {
        weight_specs(config)?
    };
    let files = open_gguf_files(path)?;
    validate_files(&files, &specs, Some(config), &[])?;
    Ok(())
}

#[derive(Debug)]
enum ScalarMetadata {
    Unsigned(usize),
    Float(f32),
}

fn parse_gguf_model_config(bytes: &[u8]) -> Result<ModelConfig> {
    let mut cursor = Cursor::new(bytes);
    ensure!(cursor.u32()? == GGUF_MAGIC, "file does not have GGUF magic");
    ensure!(
        cursor.u32()? == GGUF_VERSION,
        "only GGUF version {GGUF_VERSION} is supported"
    );
    let _tensor_count = cursor.usize_u64("tensor count")?;
    let metadata_count = cursor.usize_u64("metadata count")?;
    let mut lfm_arrays = HashMap::new();
    let mut qwen4_arrays = HashMap::new();
    let mut mrope_sections = None;
    let mut architecture = None;
    let mut model_name = None;
    let mut values = HashMap::new();
    let mut eos_token_id = None;
    let mut tokenizer_vocabulary_size = None;
    for _ in 0..metadata_count {
        let key = cursor.string("metadata key")?.to_owned();
        let ty = ValueType::from_u32(cursor.u32()?)?;
        if key == "general.architecture" {
            architecture = Some(cursor.string_value(ty, &key)?.to_owned());
        } else if key == "general.name" {
            model_name = Some(cursor.string_value(ty, &key)?.to_owned());
        } else if key == "tokenizer.ggml.tokens" {
            let (element_type, len) = cursor.array_header(ty, &key)?;
            ensure!(
                matches!(element_type, ValueType::String),
                "GGUF tokenizer.ggml.tokens is not a string array"
            );
            tokenizer_vocabulary_size = Some(len);
            for _ in 0..len {
                cursor.skip_value(element_type, 1)?;
            }
        } else if key == "tokenizer.ggml.eos_token_id" {
            eos_token_id = Some(cursor.unsigned_value(ty, &key)? as u64);
        } else if key.ends_with("rope.dimension_sections") {
            let value = cursor.json_value(ty)?;
            let array = value.as_array().context("RoPE sections must be an array")?;
            ensure!(
                array.len() == 3 || (array.len() == 4 && array[3].as_u64() == Some(0)),
                "unsupported RoPE sections"
            );
            let mut sections = [0; 3];
            for i in 0..3 {
                sections[i] = usize::try_from(array[i].as_u64().context("invalid RoPE section")?)?;
            }
            mrope_sections = Some(sections);
        } else if matches!(
            key.as_str(),
            "qwen4exp.attention.compress_ratios"
                | "qwen4exp.attention.recurrent_layers"
                | "qwen4exp.ple.layers"
        ) {
            qwen4_arrays.insert(key, cursor.json_value(ty)?);
        } else if key == "lfm3.attention.causal" {
            lfm_arrays.insert(key, cursor.json_value(ty)?);
        } else if key == "lfm3.attention.head_count_kv"
            || key == "lfm3.attention.sliding_window_pattern"
        {
            lfm_arrays.insert(key, cursor.json_value(ty)?);
        } else if is_model_scalar_key(&key) {
            let value = match ty {
                ValueType::F32 => ScalarMetadata::Float(cursor.f32()?),
                ValueType::F64 => ScalarMetadata::Float(cursor.f64()? as f32),
                _ => ScalarMetadata::Unsigned(cursor.unsigned_value(ty, &key)?),
            };
            values.insert(key, value);
        } else {
            cursor.skip_value(ty, 0)?;
        }
    }
    let architecture_name = architecture.context("GGUF is missing general.architecture")?;
    let architecture = match architecture_name.as_str() {
        "lfm3" => ModelArchitecture::Lfm3,
        "qwen3" => ModelArchitecture::Qwen3Dense,
        "qwen35" => ModelArchitecture::Qwen35Dense,
        "qwen35moe" => ModelArchitecture::Qwen35Moe,
        "qwen4exp" => ModelArchitecture::Qwen4Moe,
        other => {
            bail!(
                "unsupported GGUF architecture {other:?}; expected qwen3, qwen35, qwen35moe, qwen4exp, or lfm3"
            )
        }
    };
    let prefix = architecture_name.as_str();
    let u = |suffix: &str| -> Result<usize> {
        let key = format!("{prefix}.{suffix}");
        match values.get(&key) {
            Some(ScalarMetadata::Unsigned(value)) => Ok(*value),
            Some(ScalarMetadata::Float(_)) => bail!("GGUF {key} is not an integer"),
            None => bail!("GGUF is missing {key}"),
        }
    };
    let optional_u = |suffix: &str| -> Result<Option<usize>> {
        let key = format!("{prefix}.{suffix}");
        match values.get(&key) {
            Some(ScalarMetadata::Unsigned(value)) => Ok(Some(*value)),
            Some(ScalarMetadata::Float(_)) => bail!("GGUF {key} is not an integer"),
            None => Ok(None),
        }
    };
    let f = |suffix: &str| -> Result<f32> {
        let key = format!("{prefix}.{suffix}");
        match values.get(&key) {
            Some(ScalarMetadata::Float(value)) => Ok(*value),
            Some(ScalarMetadata::Unsigned(value)) => Ok(*value as f32),
            None => bail!("GGUF is missing {key}"),
        }
    };
    let head_dim = optional_u("attention.key_length")?
        .unwrap_or(u("embedding_length")? / u("attention.head_count")?);
    let total_layers = u("block_count")?;
    let num_nextn_layers = optional_u("nextn_predict_layers")?.unwrap_or(0);
    ensure!(
        num_nextn_layers < total_layers,
        "GGUF next-token layer count must be smaller than block count"
    );
    let lfm3 = if architecture == ModelArchitecture::Lfm3 {
        let heads = lfm_arrays
            .get("lfm3.attention.head_count_kv")
            .context("missing LFM3 KV-head array")?
            .as_array()
            .context("LFM3 KV heads must be an array")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .context("invalid LFM3 KV head count")
            })
            .collect::<Result<Vec<_>>>()?;
        let sliding_layers = lfm_arrays
            .get("lfm3.attention.sliding_window_pattern")
            .context("missing LFM3 sliding pattern")?
            .as_array()
            .context("LFM3 sliding pattern must be an array")?
            .iter()
            .map(|v| v.as_bool().context("invalid LFM3 sliding flag"))
            .collect::<Result<Vec<_>>>()?;
        Some(crate::spec::Lfm3Config {
            causal_attention: lfm_arrays
                .get("lfm3.attention.causal")
                .map(|v| v.as_bool().context("invalid LFM3 causal flag"))
                .transpose()?
                .unwrap_or(true),
            kv_heads: heads,
            sliding_layers,
            sliding_window: u("attention.sliding_window")?,
            sliding_rope_theta: f("rope.freq_base_swa")?,
            conv_kernel: u("shortconv.l_cache")?,
        })
    } else {
        None
    };
    let num_layers = total_layers - num_nextn_layers;
    let qwen4 = if architecture == ModelArchitecture::Qwen4Moe {
        let array = |key| -> Result<&Vec<serde_json::Value>> {
            qwen4_arrays
                .get(key)
                .and_then(|value| value.as_array())
                .with_context(|| format!("GGUF is missing array {key}"))
        };
        let interval = u("full_attention_interval")?;
        let ratios = array("qwen4exp.attention.compress_ratios")?;
        let recurrent = array("qwen4exp.attention.recurrent_layers")?;
        ensure!(
            interval >= 2 && ratios.len() == total_layers && recurrent.len() == total_layers,
            "invalid Qwen4 GGUF attention metadata"
        );
        let compress_ratio = ratios
            .get(interval - 1)
            .and_then(|value| value.as_u64())
            .context("missing Qwen4 GGUF indexer compression ratio")?;
        for layer in 0..num_layers {
            let linear = (layer + 1) % interval != 0;
            ensure!(
                recurrent[layer].as_bool() == Some(linear)
                    && ratios[layer].as_u64() == Some(if linear { 0 } else { compress_ratio }),
                "unsupported Qwen4 GGUF attention layout at layer {layer}"
            );
        }
        let ple_layer_ids = array("qwen4exp.ple.layers")?
            .iter()
            .map(|value| {
                let layer = value.as_u64().context("invalid Qwen4 GGUF PLE layer")?;
                usize::try_from(layer)?
                    .checked_add(1)
                    .context("Qwen4 GGUF PLE layer overflow")
            })
            .collect::<Result<Vec<_>>>()?;
        let ple_eos = u("ple.eos_token_id")? as u64;
        let stop_token_ids = eos_token_id.into_iter().chain([ple_eos]).collect();
        eos_token_id = Some(ple_eos);
        let ngram_size = u("ple.ngram_size")?;
        let heads_per_ngram = u("ple.heads_per_ngram")?;
        let row_width = u("embedding_length_per_layer_input")?;
        let ple_embed_dim = ngram_size
            .checked_sub(1)
            .and_then(|orders| orders.checked_mul(heads_per_ngram))
            .and_then(|heads| heads.checked_mul(row_width))
            .context("invalid Qwen4 GGUF PLE embedding size")?;
        Some(crate::spec::Qwen4Config {
            hc_count: u("hyper_connection.count")?,
            hc_lowrank: u("hyper_connection.low_rank")?,
            indexer_n_heads: u("attention.indexer.head_count")?,
            indexer_kv_heads: 1,
            indexer_head_dim: u("attention.indexer.key_length")?,
            indexer_budget: u("attention.indexer.top_k")?,
            indexer_compress_ratio: usize::try_from(compress_ratio)?,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size: u("ple.conv_kernel")?,
            ngram_size,
            heads_per_ngram,
            split_ngram_parts: 1,
            // The GGUF exporter omits these PLE settings from its metadata.
            make_ngram_vocab_size_divisible_by: 512,
            ngram_vocab_size_base: 10_000_000,
            stop_token_ids,
        })
    } else {
        None
    };
    let config = ModelConfig {
        qwen4,
        model_name,
        architecture,
        vocabulary_size: optional_u("vocab_size")?
            .or(tokenizer_vocabulary_size)
            .context("GGUF has neither architecture vocab_size nor tokenizer tokens")?,
        hidden_size: u("embedding_length")?,
        intermediate_size: if matches!(
            architecture,
            ModelArchitecture::Lfm3
                | ModelArchitecture::Qwen3Dense
                | ModelArchitecture::Qwen35Dense
        ) {
            u("feed_forward_length")?
        } else {
            u("expert_feed_forward_length")?
        },
        num_layers,
        num_nextn_layers,
        num_attention_heads: u("attention.head_count")?,
        num_key_value_heads: if let Some(l) = &lfm3 {
            *l.kv_heads.iter().max().context("empty LFM3 layers")?
        } else {
            u("attention.head_count_kv")?
        },
        lfm3,
        head_dim,
        max_position_embeddings: u("context_length")?,
        rms_norm_eps: f("attention.layer_norm_rms_epsilon")?,
        rope_theta: f("rope.freq_base")?,
        rope_dimension_count: optional_u("rope.dimension_count")?.unwrap_or(head_dim),
        mrope_sections: if matches!(
            architecture,
            ModelArchitecture::Qwen35Dense
                | ModelArchitecture::Qwen35Moe
                | ModelArchitecture::Qwen4Moe
        ) {
            mrope_sections.unwrap_or([11, 11, 10])
        } else {
            [0; 3]
        },
        num_experts: optional_u("expert_count")?.unwrap_or(0),
        experts_per_token: optional_u("expert_used_count")?.unwrap_or(0),
        shared_expert_intermediate_size: optional_u("expert_shared_feed_forward_length")?,
        full_attention_interval: optional_u("full_attention_interval")?,
        linear_conv_kernel: optional_u("ssm.conv_kernel")?,
        linear_state_size: optional_u("ssm.state_size")?,
        linear_group_count: optional_u("ssm.group_count")?,
        linear_time_step_rank: optional_u("ssm.time_step_rank")?,
        linear_inner_size: optional_u("ssm.inner_size")?,
        output_weight_tied: matches!(
            architecture,
            ModelArchitecture::Lfm3
                | ModelArchitecture::Qwen3Dense
                | ModelArchitecture::Qwen35Dense
        ),
        eos_token_id,
    };
    ensure!(
        config.qwen4.as_ref().is_none_or(|q| q
            .stop_token_ids
            .iter()
            .all(|&id| id < config.vocabulary_size as u64)),
        "invalid Qwen4 GGUF stop token ID"
    );
    config.validate()?;
    Ok(config)
}

fn is_model_scalar_key(key: &str) -> bool {
    [
        ".attention.sliding_window",
        ".rope.freq_base_swa",
        ".shortconv.l_cache",
        ".vocab_size",
        ".embedding_length",
        ".feed_forward_length",
        ".expert_feed_forward_length",
        ".block_count",
        ".nextn_predict_layers",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".attention.key_length",
        ".context_length",
        ".attention.layer_norm_rms_epsilon",
        ".rope.freq_base",
        ".rope.dimension_count",
        ".expert_count",
        ".expert_used_count",
        ".expert_shared_feed_forward_length",
        ".full_attention_interval",
        ".ssm.conv_kernel",
        ".ssm.state_size",
        ".ssm.group_count",
        ".ssm.time_step_rank",
        ".ssm.inner_size",
        ".hyper_connection.count",
        ".hyper_connection.low_rank",
        ".attention.indexer.head_count",
        ".attention.indexer.key_length",
        ".attention.indexer.top_k",
        ".ple.ngram_size",
        ".ple.heads_per_ngram",
        ".ple.conv_kernel",
        ".ple.eos_token_id",
        ".embedding_length_per_layer_input",
    ]
    .iter()
    .any(|suffix| key.ends_with(suffix))
}

fn validate_files(
    files: &[GgufFile],
    specs: &[TensorSpec],
    config: Option<&ModelConfig>,
    auxiliary_prefixes: &[&str],
) -> Result<HashMap<String, usize>> {
    let mut tensor_files = HashMap::with_capacity(specs.len());
    for (file_index, file) in files.iter().enumerate() {
        for name in file.tensors.keys() {
            if let Some(previous_index) = tensor_files.insert(name.clone(), file_index) {
                bail!(
                    "duplicate GGUF tensor {name} in {} and {}",
                    files[previous_index].path.display(),
                    file.path.display()
                );
            }
        }
    }

    let expected_names = specs
        .iter()
        .map(|spec| spec.gguf_name.as_str())
        .collect::<BTreeSet<_>>();
    let actual_names = tensor_files
        .keys()
        .filter(|name| {
            !config.is_some_and(|config| is_auxiliary_nextn_tensor(name, config))
                && !auxiliary_prefixes
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
        })
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if expected_names != actual_names {
        let missing = expected_names
            .difference(&actual_names)
            .take(16)
            .copied()
            .collect::<Vec<_>>();
        let unexpected = actual_names
            .difference(&expected_names)
            .take(16)
            .copied()
            .collect::<Vec<_>>();
        bail!(
            "GGUF tensor inventory mismatch ({} actual, {} expected); missing(first 16)={missing:?}, unexpected(first 16)={unexpected:?}",
            actual_names.len(),
            expected_names.len()
        );
    }

    for (file_index, file) in files.iter().enumerate() {
        let mut ranges = Vec::new();
        let mut seen = HashSet::new();
        for spec in specs.iter().filter(|spec| {
            tensor_files[&spec.gguf_name] == file_index && seen.insert(spec.gguf_name.as_str())
        }) {
            let view = file.tensor_view(spec, file_index)?;
            ranges.push((
                view.file_offset,
                view.file_offset + view.byte_len,
                &spec.gguf_name,
            ));
        }
        ranges.sort_by_key(|range| range.0);
        for pair in ranges.windows(2) {
            ensure!(
                pair[0].1 <= pair[1].0,
                "GGUF tensors {} and {} overlap in {}",
                pair[0].2,
                pair[1].2,
                file.path.display()
            );
        }
    }
    Ok(tensor_files)
}

fn is_auxiliary_nextn_tensor(name: &str, config: &ModelConfig) -> bool {
    if config.num_nextn_layers == 0 {
        return false;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer, _)) = rest.split_once('.') else {
        return false;
    };
    let Ok(layer) = layer.parse::<usize>() else {
        return false;
    };
    (config.num_layers..config.num_layers + config.num_nextn_layers).contains(&layer)
}

impl GgufFile {
    fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .with_context(|| format!("failed to open GGUF checkpoint {}", path.display()))?;
        // SAFETY: this is a read-only mapping and the model file must remain
        // immutable for the lifetime of the loaded model.
        let bytes = unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("failed to map GGUF checkpoint {}", path.display()))?;
        let (data_start, tensors) = parse_gguf(&bytes)
            .with_context(|| format!("failed to parse GGUF checkpoint {}", path.display()))?;
        Ok(Self {
            path,
            bytes,
            data_start,
            tensors,
        })
    }

    fn tensor_view(&self, spec: &TensorSpec, file_index: usize) -> Result<TensorView> {
        let info = self
            .tensors
            .get(&spec.gguf_name)
            .with_context(|| format!("GGUF is missing {}", spec.gguf_name))?;
        ensure!(
            info.shape == spec.shape,
            "GGUF tensor {} has shape {:?}, expected {:?} for {}",
            spec.gguf_name,
            info.shape,
            spec.shape,
            spec.name
        );
        let expected_dtype = match spec.dtype {
            WeightDtype::F16 => GgufDtype::F16,
            WeightDtype::F32 => GgufDtype::F32,
            WeightDtype::Bf16 => GgufDtype::Bf16,
        };
        ensure!(
            info.dtype == expected_dtype,
            "GGUF tensor {} has dtype {:?}, expected {:?} for {}",
            spec.gguf_name,
            info.dtype,
            expected_dtype,
            spec.name
        );
        let element_count = spec
            .shape
            .iter()
            .try_fold(1_usize, |count, &dimension| count.checked_mul(dimension))
            .with_context(|| format!("tensor {} element count overflowed", spec.gguf_name))?;
        let byte_len = element_count
            .checked_mul(info.dtype.element_size())
            .with_context(|| format!("tensor {} byte count overflowed", spec.gguf_name))?;
        let file_offset = self
            .data_start
            .checked_add(info.relative_offset)
            .with_context(|| format!("tensor {} file offset overflowed", spec.gguf_name))?;
        let end = file_offset
            .checked_add(byte_len)
            .with_context(|| format!("tensor {} range overflowed", spec.gguf_name))?;
        ensure!(
            end <= self.bytes.len(),
            "GGUF tensor {} range {file_offset}..{end} exceeds file length {}",
            spec.gguf_name,
            self.bytes.len()
        );
        Ok(TensorView {
            dtype: info.dtype,
            file_index,
            file_offset,
            byte_len,
        })
    }
}

struct CudaDeviceCopy {
    device_base: NonNull<c_void>,
    byte_len: usize,
    free: DeviceFree,
    error_string: GetErrorString,
    _library: Library,
}

impl CudaDeviceCopy {
    fn new(bytes: &[u8]) -> Result<Self> {
        ensure!(!bytes.is_empty(), "cannot copy an empty GGUF mapping");
        let library = load_gpu_library(GpuDialect::Cuda)?;
        let malloc: DeviceMalloc = load_symbol(&library, b"cudaMalloc\0")?;
        let memcpy: DeviceMemcpy = load_symbol(&library, b"cudaMemcpy\0")?;
        let free: DeviceFree = load_symbol(&library, b"cudaFree\0")?;
        let error_string: GetErrorString = load_symbol(&library, b"cudaGetErrorString\0")?;

        let mut device_base = std::ptr::null_mut();
        // SAFETY: `device_base` is a valid output pointer and `bytes.len()` is
        // the allocation size subsequently used for the copy.
        let status = unsafe { malloc(&mut device_base, bytes.len()) };
        if status != 0 {
            bail!("cudaMalloc failed: {}", gpu_error(error_string, status));
        }
        let device_base =
            NonNull::new(device_base).context("cudaMalloc returned a null pointer")?;

        // SAFETY: the destination is the allocation above, and the source is a
        // live host slice of exactly the copied length.
        let status = unsafe {
            memcpy(
                device_base.as_ptr(),
                bytes.as_ptr().cast(),
                bytes.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if status != 0 {
            // SAFETY: this allocation was returned by cudaMalloc above.
            unsafe { free(device_base.as_ptr()) };
            bail!("cudaMemcpy failed: {}", gpu_error(error_string, status));
        }

        Ok(Self {
            device_base,
            byte_len: bytes.len(),
            free,
            error_string,
            _library: library,
        })
    }

    fn reference(&self, offset: usize, len: usize) -> Result<MemRef<'_>> {
        ensure!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= self.byte_len),
            "CUDA GGUF tensor view out of bounds"
        );
        // SAFETY: the range lies in the live device allocation owned by self.
        Ok(unsafe {
            MemRef::from_raw_parts(
                self.device_base.as_ptr().cast::<u8>().add(offset).cast(),
                len as u64,
                GpuDialect::Cuda,
                self,
            )
        })
    }
}

impl Drop for CudaDeviceCopy {
    fn drop(&mut self) {
        // Runtime calls synchronize before returning, so the allocation is no
        // longer in use when the model is dropped.
        let status = unsafe { (self.free)(self.device_base.as_ptr()) };
        if status != 0 {
            eprintln!(
                "warning: cudaFree failed while dropping GGUF device memory: {}",
                gpu_error(self.error_string, status)
            );
        }
    }
}

pub(crate) struct GpuRegistration {
    dialect: GpuDialect,
    host_base: NonNull<c_void>,
    byte_len: usize,
    device_base: NonNull<c_void>,
    unregister: HostUnregister,
    error_string: GetErrorString,
    _library: Library,
}

impl GpuRegistration {
    pub(crate) fn reference<'a>(&'a self, offset: usize, len: usize) -> Result<MemRef<'a>> {
        ensure!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= self.byte_len),
            "GPU mapping view out of bounds"
        );
        // SAFETY: callers validate ranges against the live backing mapping.
        unsafe {
            Ok(MemRef::from_raw_parts(
                self.device_base.as_ptr().cast::<u8>().add(offset).cast(),
                len as u64,
                self.dialect,
                self,
            ))
        }
    }

    pub(crate) fn new(bytes: &[u8], dialect: GpuDialect) -> Result<Self> {
        ensure!(!bytes.is_empty(), "cannot register an empty GGUF mapping");
        let library = load_gpu_library(dialect)?;
        let (register_symbol, get_pointer_symbol, unregister_symbol, error_symbol) = match dialect {
            GpuDialect::Hip => (
                b"hipHostRegister\0".as_slice(),
                b"hipHostGetDevicePointer\0".as_slice(),
                b"hipHostUnregister\0".as_slice(),
                b"hipGetErrorString\0".as_slice(),
            ),
            GpuDialect::Cuda => (
                b"cudaHostRegister\0".as_slice(),
                b"cudaHostGetDevicePointer\0".as_slice(),
                b"cudaHostUnregister\0".as_slice(),
                b"cudaGetErrorString\0".as_slice(),
            ),
        };
        let register: HostRegister = load_symbol(&library, register_symbol)?;
        let get_device_pointer: HostGetDevicePointer = load_symbol(&library, get_pointer_symbol)?;
        let unregister: HostUnregister = load_symbol(&library, unregister_symbol)?;
        let error_string: GetErrorString = load_symbol(&library, error_symbol)?;
        let host_base = NonNull::new(bytes.as_ptr().cast_mut().cast::<c_void>())
            .context("GGUF mmap returned a null pointer")?;
        let flags = HOST_REGISTER_MAPPED
            | match dialect {
                GpuDialect::Hip => HIP_EXT_HOST_REGISTER_COARSE_GRAINED,
                GpuDialect::Cuda => 0,
            };
        // SAFETY: the private mapping remains live in `Checkpoint` until it
        // is unregistered, and the GPU runtime permits registering host memory.
        let status = unsafe { register(host_base.as_ptr(), bytes.len(), flags) };
        if status != 0 {
            bail!(
                "{}HostRegister failed: {}",
                gpu_runtime_prefix(dialect),
                gpu_error(error_string, status)
            );
        }

        let mut device_base = std::ptr::null_mut();
        // SAFETY: `host_base` was successfully registered immediately above.
        let status = unsafe { get_device_pointer(&mut device_base, host_base.as_ptr(), 0) };
        if status != 0 {
            // SAFETY: registration succeeded and must be undone on this error path.
            unsafe { unregister(host_base.as_ptr()) };
            bail!(
                "{}HostGetDevicePointer failed: {}",
                gpu_runtime_prefix(dialect),
                gpu_error(error_string, status)
            );
        }
        let Some(device_base) = NonNull::new(device_base) else {
            // SAFETY: registration succeeded and must be undone on this error path.
            unsafe { unregister(host_base.as_ptr()) };
            bail!(
                "{}HostGetDevicePointer returned a null pointer",
                gpu_runtime_prefix(dialect)
            );
        };

        Ok(Self {
            dialect,
            host_base,
            byte_len: bytes.len(),
            device_base,
            unregister,
            error_string,
            _library: library,
        })
    }
}

impl Drop for GpuRegistration {
    fn drop(&mut self) {
        // All current Runtime calls synchronize before returning, so no kernel
        // may still be reading the mapping when the model is dropped.
        let status = unsafe { (self.unregister)(self.host_base.as_ptr()) };
        if status != 0 {
            eprintln!(
                "warning: {}HostUnregister failed while dropping GGUF mapping: {}",
                gpu_runtime_prefix(self.dialect),
                gpu_error(self.error_string, status)
            );
        }
    }
}

fn load_gpu_library(dialect: GpuDialect) -> Result<Library> {
    let (library_name, variables, library_dirs): (&str, &[&str], &[&str]) = match dialect {
        GpuDialect::Hip => ("libamdhip64.so", &["ROCM_PATH", "HIP_PATH"], &["lib"]),
        GpuDialect::Cuda => (
            "libcudart.so",
            &["CUDA_PATH", "CUDA_HOME"],
            &["lib64", "lib"],
        ),
    };
    let mut paths = vec![PathBuf::from(library_name)];
    for variable in variables {
        if let Some(root) = env::var_os(variable) {
            for directory in library_dirs {
                let path = PathBuf::from(&root).join(directory).join(library_name);
                if !paths.contains(&path) {
                    paths.push(path);
                }
            }
        }
    }

    let mut errors = Vec::new();
    for path in &paths {
        // SAFETY: this is the official GPU runtime library, and every resolved
        // symbol is invoked with its documented ABI below.
        match unsafe { Library::new(path) } {
            Ok(library) => return Ok(library),
            Err(error) => errors.push(format!("{}: {error}", path.display())),
        }
    }
    bail!(
        "failed to load {dialect:?} runtime library ({})",
        errors.join(", ")
    )
}

fn gpu_runtime_prefix(dialect: GpuDialect) -> &'static str {
    match dialect {
        GpuDialect::Hip => "hip",
        GpuDialect::Cuda => "cuda",
    }
}

fn load_symbol<T: Copy>(library: &Library, symbol: &'static [u8]) -> Result<T> {
    // SAFETY: callers request the exact documented GPU function signature.
    let loaded: Symbol<'_, T> = unsafe { library.get(symbol) }.with_context(|| {
        format!(
            "failed to resolve GPU runtime symbol {}",
            String::from_utf8_lossy(symbol).trim_end_matches('\0')
        )
    })?;
    Ok(*loaded)
}

fn gpu_error(error_string: GetErrorString, status: c_int) -> String {
    // SAFETY: GPU runtimes return a static NUL-terminated string for an error code.
    let pointer = unsafe { error_string(status) };
    if pointer.is_null() {
        format!("status {status}")
    } else {
        // SAFETY: checked non-null and guaranteed NUL-terminated by the runtime.
        format!(
            "{} (status {status})",
            unsafe { CStr::from_ptr(pointer) }.to_string_lossy()
        )
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(u32)]
enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

fn parse_gguf_tokenizer_metadata(bytes: &[u8]) -> Result<Option<GgufTokenizerMetadata>> {
    ensure!(
        cfg!(target_endian = "little"),
        "GGUF tokenizer parsing requires a little-endian host"
    );
    let mut cursor = Cursor::new(bytes);
    ensure!(cursor.u32()? == GGUF_MAGIC, "file does not have GGUF magic");
    ensure!(
        cursor.u32()? == GGUF_VERSION,
        "only GGUF version {GGUF_VERSION} is supported"
    );
    let _tensor_count = cursor.usize_u64("tensor count")?;
    let metadata_count = cursor.usize_u64("metadata count")?;
    ensure!(
        metadata_count <= 1_000_000,
        "unreasonable GGUF metadata count {metadata_count}"
    );

    let mut metadata = GgufTokenizerMetadata::default();
    for _ in 0..metadata_count {
        let key = cursor.string("metadata key")?.to_owned();
        let value_type = ValueType::from_u32(cursor.u32()?)?;
        match key.as_str() {
            "tokenizer.chat_template" => {
                metadata.chat_template = Some(cursor.string_value(value_type, &key)?.to_owned());
            }
            "tokenizer.ggml.model" => {
                metadata.model = Some(cursor.string_value(value_type, &key)?.to_owned());
            }
            "tokenizer.ggml.pre" => {
                metadata.pre = Some(cursor.string_value(value_type, &key)?.to_owned());
            }
            "tokenizer.ggml.tokens" => {
                metadata.tokens = cursor.string_array(value_type, &key)?;
            }
            "tokenizer.ggml.merges" => {
                metadata.merges = cursor.string_array(value_type, &key)?;
            }
            "tokenizer.ggml.token_type" => {
                metadata.token_types = cursor.i32_array(value_type, &key)?;
            }
            "tokenizer.ggml.bos_token_id" => {
                let id = cursor.u32_value(value_type, &key)?;
                metadata.bos_token_id = Some(id);
                metadata.special_token_ids.push(id);
            }
            "tokenizer.ggml.eos_token_id" => {
                let id = cursor.u32_value(value_type, &key)?;
                metadata.eos_token_id = Some(id);
                metadata.special_token_ids.push(id);
            }
            "tokenizer.ggml.unknown_token_id"
            | "tokenizer.ggml.separator_token_id"
            | "tokenizer.ggml.padding_token_id"
            | "tokenizer.ggml.mask_token_id" => {
                metadata
                    .special_token_ids
                    .push(cursor.u32_value(value_type, &key)?);
            }
            "tokenizer.ggml.add_bos_token" => {
                metadata.add_bos_token = cursor.bool_value(value_type, &key)?;
            }
            "tokenizer.ggml.add_eos_token" => {
                metadata.add_eos_token = cursor.bool_value(value_type, &key)?;
            }
            _ => cursor.skip_value(value_type, 0)?,
        }
    }
    Ok((!metadata.tokens.is_empty()).then_some(metadata))
}

impl ValueType {
    fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::U8),
            1 => Ok(Self::I8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I16),
            4 => Ok(Self::U32),
            5 => Ok(Self::I32),
            6 => Ok(Self::F32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::U64),
            11 => Ok(Self::I64),
            12 => Ok(Self::F64),
            other => bail!("unrecognized GGUF metadata value type {other}"),
        }
    }
}

pub(crate) fn parse_gguf(bytes: &[u8]) -> Result<(usize, HashMap<String, TensorInfo>)> {
    ensure!(
        cfg!(target_endian = "little"),
        "GGUF zero-copy requires a little-endian host"
    );
    let mut cursor = Cursor::new(bytes);
    ensure!(cursor.u32()? == GGUF_MAGIC, "file does not have GGUF magic");
    ensure!(
        cursor.u32()? == GGUF_VERSION,
        "only GGUF version {GGUF_VERSION} is supported"
    );
    let tensor_count = cursor.usize_u64("tensor count")?;
    let metadata_count = cursor.usize_u64("metadata count")?;
    ensure!(
        tensor_count <= 1_000_000,
        "unreasonable GGUF tensor count {tensor_count}"
    );
    ensure!(
        metadata_count <= 1_000_000,
        "unreasonable GGUF metadata count {metadata_count}"
    );

    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..metadata_count {
        let key = cursor.string("metadata key")?;
        let value_type = ValueType::from_u32(cursor.u32()?)?;
        if key == "general.alignment" {
            alignment = cursor.unsigned_value(value_type, "general.alignment")?;
        } else {
            cursor.skip_value(value_type, 0)?;
        }
    }
    ensure!(
        alignment > 0 && alignment.is_power_of_two(),
        "GGUF alignment {alignment} is not a positive power of two"
    );

    let mut tensors = HashMap::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cursor.string("tensor name")?.to_owned();
        let dimension_count = cursor.u32()? as usize;
        ensure!(
            dimension_count <= 8,
            "tensor {name} has {dimension_count} dimensions"
        );
        let mut shape = Vec::with_capacity(dimension_count);
        for _ in 0..dimension_count {
            shape.push(cursor.usize_u64("tensor dimension")?);
        }
        shape.reverse();
        let dtype = GgufDtype::from_ggml_type(cursor.u32()?)?;
        let relative_offset = cursor.usize_u64("tensor offset")?;
        ensure!(
            relative_offset.is_multiple_of(alignment),
            "tensor {name} offset {relative_offset} is not aligned to {alignment}"
        );
        ensure!(
            tensors
                .insert(
                    name.clone(),
                    TensorInfo {
                        shape,
                        dtype,
                        relative_offset,
                    },
                )
                .is_none(),
            "duplicate GGUF tensor name {name}"
        );
    }
    let data_start = cursor
        .position()
        .checked_add(alignment - 1)
        .map(|position| position & !(alignment - 1))
        .context("GGUF data alignment overflowed")?;
    ensure!(
        data_start <= bytes.len(),
        "GGUF tensor data begins beyond end of file"
    );
    Ok((data_start, tensors))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn json_value(&mut self, ty: ValueType) -> Result<serde_json::Value> {
        use serde_json::json;
        Ok(match ty {
            ValueType::String => json!(self.string("metadata value")?),
            ValueType::F32 => json!(self.f32()?),
            ValueType::F64 => json!(self.f64()?),
            ValueType::Bool => json!(self.take(1)?[0] != 0),
            ValueType::I8 => json!(self.take(1)?[0] as i8),
            ValueType::I16 => json!(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            ValueType::I32 => json!(i32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            ValueType::I64 => json!(i64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            ValueType::Array => {
                let element = ValueType::from_u32(self.u32()?)?;
                ensure!(
                    !matches!(element, ValueType::Array),
                    "nested metadata arrays unsupported"
                );
                let count = self.usize_u64("array length")?;
                ensure!(count <= 1_000_000, "unreasonable metadata array length");
                let values = (0..count)
                    .map(|_| self.json_value(element))
                    .collect::<Result<Vec<_>>>()?;
                json!(values)
            }
            _ => json!(self.unsigned_value(ty, "metadata integer")?),
        })
    }

    fn position(&self) -> usize {
        self.position
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .context("GGUF cursor overflowed")?;
        let output = self
            .bytes
            .get(self.position..end)
            .context("unexpected end of GGUF metadata")?;
        self.position = end;
        Ok(output)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn usize_u64(&mut self, label: &str) -> Result<usize> {
        usize::try_from(self.u64()?).with_context(|| format!("GGUF {label} exceeds usize"))
    }

    fn string(&mut self, label: &str) -> Result<&'a str> {
        let len = self.usize_u64(&format!("{label} length"))?;
        std::str::from_utf8(self.take(len)?).with_context(|| format!("GGUF {label} is not UTF-8"))
    }

    fn string_value(&mut self, value_type: ValueType, label: &str) -> Result<&'a str> {
        ensure!(
            matches!(value_type, ValueType::String),
            "GGUF {label} is not a string"
        );
        self.string(label)
    }

    fn u32_value(&mut self, value_type: ValueType, label: &str) -> Result<u32> {
        let value = match value_type {
            ValueType::U8 => u64::from(self.u8()?),
            ValueType::U16 => u64::from(self.u16()?),
            ValueType::U32 => u64::from(self.u32()?),
            ValueType::U64 => self.u64()?,
            _ => bail!("GGUF {label} is not an unsigned integer"),
        };
        u32::try_from(value).with_context(|| format!("GGUF {label} exceeds u32"))
    }

    fn bool_value(&mut self, value_type: ValueType, label: &str) -> Result<bool> {
        ensure!(
            matches!(value_type, ValueType::Bool),
            "GGUF {label} is not a boolean"
        );
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            value => bail!("GGUF {label} has invalid boolean value {value}"),
        }
    }

    fn array_header(&mut self, value_type: ValueType, label: &str) -> Result<(ValueType, usize)> {
        ensure!(
            matches!(value_type, ValueType::Array),
            "GGUF {label} is not an array"
        );
        let element_type = ValueType::from_u32(self.u32()?)?;
        let len = self.usize_u64(&format!("{label} array length"))?;
        ensure!(
            len <= 10_000_000,
            "unreasonable GGUF {label} array length {len}"
        );
        Ok((element_type, len))
    }

    fn string_array(&mut self, value_type: ValueType, label: &str) -> Result<Vec<String>> {
        let (element_type, len) = self.array_header(value_type, label)?;
        ensure!(
            matches!(element_type, ValueType::String),
            "GGUF {label} is not a string array"
        );
        (0..len)
            .map(|_| self.string(label).map(str::to_owned))
            .collect()
    }

    fn i32_array(&mut self, value_type: ValueType, label: &str) -> Result<Vec<i32>> {
        let (element_type, len) = self.array_header(value_type, label)?;
        ensure!(
            matches!(element_type, ValueType::I32),
            "GGUF {label} is not an i32 array"
        );
        (0..len)
            .map(|_| Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())))
            .collect()
    }

    fn unsigned_value(&mut self, value_type: ValueType, label: &str) -> Result<usize> {
        let value = match value_type {
            ValueType::U8 => u64::from(self.u8()?),
            ValueType::U16 => u64::from(self.u16()?),
            ValueType::U32 => u64::from(self.u32()?),
            ValueType::U64 => self.u64()?,
            _ => bail!("GGUF {label} is not an unsigned integer"),
        };
        usize::try_from(value).with_context(|| format!("GGUF {label} exceeds usize"))
    }

    fn skip_value(&mut self, value_type: ValueType, depth: usize) -> Result<()> {
        ensure!(depth <= 8, "GGUF metadata arrays are nested too deeply");
        match value_type {
            ValueType::U8 | ValueType::I8 | ValueType::Bool => {
                self.take(1)?;
            }
            ValueType::U16 | ValueType::I16 => {
                self.take(2)?;
            }
            ValueType::U32 | ValueType::I32 | ValueType::F32 => {
                self.take(4)?;
            }
            ValueType::U64 | ValueType::I64 | ValueType::F64 => {
                self.take(8)?;
            }
            ValueType::String => {
                let len = self.usize_u64("metadata string length")?;
                self.take(len)?;
            }
            ValueType::Array => {
                let element_type = ValueType::from_u32(self.u32()?)?;
                let len = self.usize_u64("metadata array length")?;
                ensure!(
                    len <= 10_000_000,
                    "unreasonable GGUF metadata array length {len}"
                );
                for _ in 0..len {
                    self.skip_value(element_type, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn signed_metadata_arrays_preserve_mrope_sections() -> Result<()> {
        let mut bytes = Vec::new();
        bytes.extend((ValueType::I32 as u32).to_le_bytes());
        bytes.extend(4_u64.to_le_bytes());
        for value in [11_i32, 11, 10, 0] {
            bytes.extend(value.to_le_bytes());
        }
        let mut cursor = Cursor::new(&bytes);
        assert_eq!(
            cursor.json_value(ValueType::Array)?,
            serde_json::json!([11, 11, 10, 0])
        );
        assert_eq!(cursor.position(), bytes.len());
        assert_eq!(
            Cursor::new(&(-7_i32).to_le_bytes()).json_value(ValueType::I32)?,
            serde_json::json!(-7)
        );
        Ok(())
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend(value.as_bytes());
    }

    fn push_metadata_key(bytes: &mut Vec<u8>, key: &str, value_type: ValueType) {
        push_string(bytes, key);
        push_u32(bytes, value_type as u32);
    }

    fn push_string_metadata(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_metadata_key(bytes, key, ValueType::String);
        push_string(bytes, value);
    }

    fn push_u32_metadata(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_metadata_key(bytes, key, ValueType::U32);
        push_u32(bytes, value);
    }

    fn push_f32_metadata(bytes: &mut Vec<u8>, key: &str, value: f32) {
        push_metadata_key(bytes, key, ValueType::F32);
        bytes.extend(value.to_le_bytes());
    }

    fn push_string_array_metadata(bytes: &mut Vec<u8>, key: &str, values: &[&str]) {
        push_metadata_key(bytes, key, ValueType::Array);
        push_u32(bytes, ValueType::String as u32);
        push_u64(bytes, values.len() as u64);
        for value in values {
            push_string(bytes, value);
        }
    }

    #[test]
    fn resolves_every_file_from_any_standard_shard() -> Result<()> {
        let paths = resolve_gguf_paths(Path::new("fixture/checkpoint-BF16-00002-of-00003.gguf"))?;
        assert_eq!(
            paths,
            [
                "fixture/checkpoint-BF16-00001-of-00003.gguf",
                "fixture/checkpoint-BF16-00002-of-00003.gguf",
                "fixture/checkpoint-BF16-00003-of-00003.gguf",
            ]
            .map(PathBuf::from)
        );
        Ok(())
    }

    #[test]
    fn resolves_a_directory_to_sorted_gguf_files_only() -> Result<()> {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "catena-qwen3-gguf-paths-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir(&directory)?;
        for name in ["part-00002.gguf", "tokenizer.json", "part-00001.gguf"] {
            File::create(directory.join(name))?;
        }
        let paths = resolve_gguf_paths(&directory)?;
        fs::remove_dir_all(&directory)?;
        assert_eq!(
            paths,
            ["part-00001.gguf", "part-00002.gguf"].map(|name| directory.join(name))
        );
        Ok(())
    }

    #[test]
    fn gguf_prefix_selects_globals_and_retained_tensors_across_shards() -> Result<()> {
        let mut full = ModelConfig::qwen3_0_6b();
        full.num_layers = 2;
        full.num_nextn_layers = 1;
        full.vocabulary_size = 16;
        full.hidden_size = 64;
        full.intermediate_size = 128;
        full.num_attention_heads = 1;
        full.num_key_value_heads = 1;
        full.head_dim = 64;
        full.rope_dimension_count = 64;
        let mut prefix = full.clone();
        prefix.num_layers = 1;
        prefix.num_nextn_layers = 0;

        let mut specs = weight_specs(&full)?;
        specs.push(TensorSpec {
            name: "nextn".into(),
            gguf_name: "blk.2.nextn.weight".into(),
            dtype: WeightDtype::F32,
            shape: vec![1],
            sources: Vec::new(),
        });
        let write_shard = |path: &Path, specs: &[&TensorSpec]| -> Result<()> {
            let mut bytes = Vec::new();
            push_u32(&mut bytes, GGUF_MAGIC);
            push_u32(&mut bytes, GGUF_VERSION);
            push_u64(&mut bytes, specs.len() as u64);
            push_u64(&mut bytes, 0);
            let mut offset = 0;
            for spec in specs {
                push_string(&mut bytes, &spec.gguf_name);
                push_u32(&mut bytes, spec.shape.len() as u32);
                for &dim in spec.shape.iter().rev() {
                    push_u64(&mut bytes, dim as u64);
                }
                let (dtype, size) = if spec.dtype == WeightDtype::F32 {
                    (0, 4)
                } else {
                    (30, 2)
                };
                push_u32(&mut bytes, dtype);
                push_u64(&mut bytes, offset as u64);
                offset += (spec.element_count() * size).next_multiple_of(DEFAULT_ALIGNMENT);
            }
            bytes.resize(bytes.len().next_multiple_of(DEFAULT_ALIGNMENT) + offset, 0);
            fs::write(path, bytes)?;
            Ok(())
        };
        let unique = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let temp = std::env::temp_dir();
        let paths = [1, 2].map(|n| temp.join(format!("gguf-prefix-{unique}-{n:05}-of-00002.gguf")));
        let mut seen = HashSet::new();
        let (first, second) = specs
            .iter()
            .filter(|spec| seen.insert(&spec.gguf_name))
            .partition::<Vec<_>, _>(|spec| spec.gguf_name.starts_with("blk.0."));
        write_shard(&paths[0], &first)?;
        write_shard(&paths[1], &second)?;
        let result = open_gguf_files(&paths[0])
            .and_then(|files| select_prefix_views(&files, &full, &weight_specs(&prefix)?));
        for path in paths {
            fs::remove_file(path)?;
        }
        let (selected, views) = result?;
        assert_eq!(selected["token_embd.weight"], 1);
        assert_eq!(selected["output_norm.weight"], 1);
        assert_eq!(selected["blk.0.attn_q.weight"], 0);
        assert!(
            selected
                .keys()
                .all(|name| !name.starts_with("blk.1.") && !name.starts_with("blk.2."))
        );
        assert_eq!(views.iter().map(Vec::len).sum::<usize>(), selected.len());
        Ok(())
    }

    #[test]
    fn parses_embedded_tokenizer_metadata_without_tensor_data() -> Result<()> {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, GGUF_MAGIC);
        push_u32(&mut bytes, GGUF_VERSION);
        push_u64(&mut bytes, 42);
        push_u64(&mut bytes, 8);
        push_string_metadata(&mut bytes, "tokenizer.ggml.model", "gpt2");
        push_string_metadata(&mut bytes, "tokenizer.ggml.pre", "qwen2");
        push_string_array_metadata(&mut bytes, "tokenizer.ggml.tokens", &["h", "i", "hi"]);
        push_string_array_metadata(&mut bytes, "tokenizer.ggml.merges", &["h i"]);
        push_metadata_key(&mut bytes, "tokenizer.ggml.token_type", ValueType::Array);
        push_u32(&mut bytes, ValueType::I32 as u32);
        push_u64(&mut bytes, 3);
        for token_type in [1_i32, 1, 3] {
            bytes.extend(token_type.to_le_bytes());
        }
        push_metadata_key(&mut bytes, "tokenizer.ggml.eos_token_id", ValueType::U32);
        push_u32(&mut bytes, 2);
        push_metadata_key(&mut bytes, "tokenizer.ggml.add_eos_token", ValueType::Bool);
        bytes.push(1);
        push_string_metadata(&mut bytes, "unrelated.metadata", "ignored");

        let metadata =
            parse_gguf_tokenizer_metadata(&bytes)?.context("tokenizer metadata was not found")?;
        assert_eq!(metadata.model.as_deref(), Some("gpt2"));
        assert_eq!(metadata.pre.as_deref(), Some("qwen2"));
        assert_eq!(metadata.tokens, ["h", "i", "hi"]);
        assert_eq!(metadata.merges, ["h i"]);
        assert_eq!(metadata.token_types, [1, 1, 3]);
        assert_eq!(metadata.eos_token_id, Some(2));
        assert!(metadata.add_eos_token);
        Ok(())
    }

    #[test]
    fn parses_dense_qwen3_configuration() -> Result<()> {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, GGUF_MAGIC);
        push_u32(&mut bytes, GGUF_VERSION);
        push_u64(&mut bytes, 0);
        push_u64(&mut bytes, 13);
        push_string_metadata(&mut bytes, "general.architecture", "qwen3");
        push_string_metadata(&mut bytes, "general.name", "Qwen3-0.6B");
        for (key, value) in [
            ("qwen3.vocab_size", 151_936),
            ("qwen3.embedding_length", 1_024),
            ("qwen3.feed_forward_length", 3_072),
            ("qwen3.block_count", 28),
            ("qwen3.attention.head_count", 16),
            ("qwen3.attention.head_count_kv", 8),
            ("qwen3.attention.key_length", 128),
            ("qwen3.context_length", 40_960),
            ("qwen3.rope.dimension_count", 128),
        ] {
            push_u32_metadata(&mut bytes, key, value);
        }
        push_f32_metadata(&mut bytes, "qwen3.attention.layer_norm_rms_epsilon", 1.0e-6);
        push_f32_metadata(&mut bytes, "qwen3.rope.freq_base", 1_000_000.0);

        let config = parse_gguf_model_config(&bytes)?;
        assert_eq!(config.architecture, ModelArchitecture::Qwen3Dense);
        assert_eq!(config.hidden_size, 1_024);
        assert_eq!(config.intermediate_size, 3_072);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.num_experts, 0);
        assert_eq!(weight_specs(&config)?.len(), 311);
        Ok(())
    }
}
