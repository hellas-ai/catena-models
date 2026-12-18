use std::{
    env,
    ffi::{CStr, OsString, c_char, c_int, c_uint, c_void},
    fs::File,
    path::PathBuf,
    ptr::NonNull,
    sync::OnceLock,
};

use anyhow::{Context, Result, bail, ensure};
use catena_lang::{codegen::GpuDialect, runtime::MemRef};
use libloading::{Library, Symbol};
use memmap2::{Mmap, MmapOptions};

const HOST_REGISTER_MAPPED: c_uint = 0x2;
// AMD-specific: immutable weights need only kernel-boundary coherence and can
// use the cache-friendly coarse-grained mapping.
const HIP_EXT_HOST_REGISTER_COARSE_GRAINED: c_uint = 0x8;
const CUDA_HOST_REGISTER_READ_ONLY: c_uint = 0x8;

// Device attribute values from the HIP and CUDA runtime headers.
const HIP_INTEGRATED: c_int = 16;
const HIP_CAN_MAP_HOST_MEMORY: c_int = 3;
const HIP_HOST_REGISTER_SUPPORTED: c_int = 90;
const CUDA_INTEGRATED: c_int = 18;
const CUDA_CAN_MAP_HOST_MEMORY: c_int = 19;
const CUDA_HOST_REGISTER_SUPPORTED: c_int = 99;
const CUDA_HOST_PAGE_TABLES: c_int = 100;
const CUDA_READ_ONLY_REGISTRATION: c_int = 113;

type GetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
type GetDeviceAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type HostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type HostGetDevicePointer = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int;
type HostUnregister = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

pub(crate) struct WeightPlacement {
    dialect: GpuDialect,
    mapping_flags: Option<c_uint>,
}

impl WeightPlacement {
    pub(crate) fn new(dialect: GpuDialect) -> Result<Self> {
        static PLACEMENT: OnceLock<Option<OsString>> = OnceLock::new();
        const VARIABLE: &str = "CATENA_WEIGHT_PLACEMENT";

        let mapping_flags = match PLACEMENT.get_or_init(|| env::var_os(VARIABLE)).as_deref() {
            Some(value) if value == "device" => None,
            Some(value) if value != "auto" => {
                bail!("invalid {VARIABLE} value {value:?}, expected auto or device")
            }
            _ => detected_mapping_flags(dialect),
        };
        Ok(Self {
            dialect,
            mapping_flags,
        })
    }

    pub(crate) fn maps_host(&self) -> bool {
        self.mapping_flags.is_some()
    }

    /// # Safety
    ///
    /// Keep the mapping live and immutable until the registration is dropped.
    pub(crate) unsafe fn register(&mut self, bytes: &Mmap) -> Option<GpuRegistration> {
        let flags = self.mapping_flags?;
        // SAFETY: the caller keeps the backing mapping alive.
        match unsafe { GpuRegistration::new(bytes, self.dialect, flags) } {
            Ok(registration) => Some(registration),
            Err(error) => {
                eprintln!("weight mapping failed, uploading remaining weights: {error:#}");
                self.mapping_flags = None;
                None
            }
        }
    }
}

fn detected_mapping_flags(dialect: GpuDialect) -> Option<c_uint> {
    let library = load_gpu_library(dialect).ok()?;
    let (get_device, get_attribute): (GetDevice, GetDeviceAttribute) = match dialect {
        GpuDialect::Hip => (
            load_symbol(&library, b"hipGetDevice\0").ok()?,
            load_symbol(&library, b"hipDeviceGetAttribute\0").ok()?,
        ),
        GpuDialect::Cuda => (
            load_symbol(&library, b"cudaGetDevice\0").ok()?,
            load_symbol(&library, b"cudaDeviceGetAttribute\0").ok()?,
        ),
    };
    let mut device = 0;
    // SAFETY: the runtime writes a device ordinal to device.
    if unsafe { get_device(&mut device) } != 0 {
        return None;
    }
    mapping_flags(dialect, |attribute| {
        let mut value = 0;
        // SAFETY: attribute comes from the matching runtime enum and value is writable.
        unsafe { get_attribute(&mut value, attribute, device) == 0 && value == 1 }
    })
}

fn mapping_flags(dialect: GpuDialect, has_attribute: impl Fn(c_int) -> bool) -> Option<c_uint> {
    let (integrated, can_map, can_register) = match dialect {
        GpuDialect::Hip => (
            HIP_INTEGRATED,
            HIP_CAN_MAP_HOST_MEMORY,
            HIP_HOST_REGISTER_SUPPORTED,
        ),
        GpuDialect::Cuda => (
            CUDA_INTEGRATED,
            CUDA_CAN_MAP_HOST_MEMORY,
            CUDA_HOST_REGISTER_SUPPORTED,
        ),
    };
    if !(has_attribute(integrated) && has_attribute(can_map) && has_attribute(can_register)) {
        return None;
    }
    match dialect {
        GpuDialect::Hip => Some(HOST_REGISTER_MAPPED | HIP_EXT_HOST_REGISTER_COARSE_GRAINED),
        GpuDialect::Cuda if has_attribute(CUDA_READ_ONLY_REGISTRATION) => {
            Some(HOST_REGISTER_MAPPED | CUDA_HOST_REGISTER_READ_ONLY)
        }
        GpuDialect::Cuda => has_attribute(CUDA_HOST_PAGE_TABLES).then_some(HOST_REGISTER_MAPPED),
    }
}

pub(crate) struct MappedWeight {
    // Drop the registration before unmapping its host memory.
    registration: GpuRegistration,
    _bytes: Mmap,
    offset: usize,
    len: usize,
}

impl MappedWeight {
    pub(crate) fn from_file(
        file: &File,
        offset: usize,
        len: usize,
        placement: &mut WeightPlacement,
    ) -> Result<Option<Self>> {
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
        Ok(Self::new(bytes, within_page, len, placement).ok())
    }

    pub(crate) fn new(
        bytes: Mmap,
        offset: usize,
        len: usize,
        placement: &mut WeightPlacement,
    ) -> std::result::Result<Self, Mmap> {
        // SAFETY: the owner keeps bytes alive until after registration is dropped.
        let Some(registration) = (unsafe { placement.register(&bytes) }) else {
            return Err(bytes);
        };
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

    /// # Safety
    ///
    /// The mapping must remain live and immutable until the registration is dropped.
    unsafe fn new(bytes: &Mmap, dialect: GpuDialect, flags: c_uint) -> Result<Self> {
        ensure!(!bytes.is_empty(), "cannot register an empty weight mapping");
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
            .context("weight mmap returned a null pointer")?;
        // SAFETY: the caller keeps the mapping alive until it is unregistered.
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
                "warning: {}HostUnregister failed while dropping weight mapping: {}",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_registration_disables_mapping_for_the_rest_of_the_load() -> Result<()> {
        let mut placement = WeightPlacement {
            dialect: GpuDialect::Hip,
            mapping_flags: Some(HOST_REGISTER_MAPPED),
        };
        let empty = memmap2::MmapMut::map_anon(0)?.make_read_only()?;
        // The empty range fails validation before any GPU call.
        // SAFETY: the mapping stays live through the registration attempt.
        assert!(unsafe { placement.register(&empty) }.is_none());
        assert!(!placement.maps_host());
        Ok(())
    }

    #[test]
    fn mapping_requires_integrated_memory_and_read_only_registration_support() {
        let flags = |dialect, supported: &[c_int]| {
            mapping_flags(dialect, |attribute| supported.contains(&attribute))
        };
        assert_eq!(
            flags(
                GpuDialect::Hip,
                &[HIP_CAN_MAP_HOST_MEMORY, HIP_HOST_REGISTER_SUPPORTED]
            ),
            None
        );
        assert_eq!(
            flags(GpuDialect::Hip, &[HIP_INTEGRATED, HIP_CAN_MAP_HOST_MEMORY]),
            None
        );
        assert_eq!(
            flags(
                GpuDialect::Hip,
                &[
                    HIP_INTEGRATED,
                    HIP_CAN_MAP_HOST_MEMORY,
                    HIP_HOST_REGISTER_SUPPORTED
                ]
            ),
            Some(HOST_REGISTER_MAPPED | HIP_EXT_HOST_REGISTER_COARSE_GRAINED)
        );

        let mut cuda = vec![
            CUDA_INTEGRATED,
            CUDA_CAN_MAP_HOST_MEMORY,
            CUDA_HOST_REGISTER_SUPPORTED,
        ];
        assert_eq!(flags(GpuDialect::Cuda, &cuda), None);
        cuda.push(CUDA_HOST_PAGE_TABLES);
        assert_eq!(flags(GpuDialect::Cuda, &cuda), Some(HOST_REGISTER_MAPPED));
        cuda.push(CUDA_READ_ONLY_REGISTRATION);
        assert_eq!(
            flags(GpuDialect::Cuda, &cuda),
            Some(HOST_REGISTER_MAPPED | CUDA_HOST_REGISTER_READ_ONLY)
        );
    }
}
