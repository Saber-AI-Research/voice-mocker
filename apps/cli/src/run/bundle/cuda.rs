//! Windows x64 offline test bundle. Never search PATH or use a system ORT.
use super::super::FileJob;
use super::{Paths, Run};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    env,
    ffi::OsString,
    fs, io,
    os::windows::{ffi::OsStringExt, fs::MetadataExt},
    path::{Path, PathBuf},
};
use voice_backend_cuda::{Options, Tiny};
use voice_core::Library;
use voice_engine::Encoder;
use windows_sys::Win32::System::{
    LibraryLoader::{
        LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, SetDefaultDllDirectories,
    },
    SystemInformation::GetSystemDirectoryW,
};

const CUBIN: &str = "5764061762eeeda8f22afbe8bf70e4ec64cf00a5d503151bbdef8f613d48bfe7";
const LT: &str = "c3a05ea244c937314afec09f87b91f814c7e27977681f6c67eb51bb06ced3a4a";
const ORT: &str = "c23ac24e40ef4f94201d2b9265482ec211a28dfbf2c480273de35db97a38adbb";
const REPARSE_POINT: u32 = 0x400;

impl Paths {
    pub(super) fn locate() -> Result<Self> {
        let exe = env::current_exe()?.canonicalize()?;
        let resources = exe.parent().context("缺少应用目录")?.join("Resources");
        let meta = resources.symlink_metadata()?;
        ensure!(
            meta.is_dir() && meta.file_attributes() & REPARSE_POINT == 0,
            "需要包内 Resources 目录"
        );
        for name in [
            "mixed.vmpack",
            "manifest.json",
            "prepare.onnx",
            "tiny.cubin",
            "onnxruntime.dll",
            "cublasLt64_12.dll",
        ] {
            let meta = resources
                .join(name)
                .symlink_metadata()
                .with_context(|| name)?;
            ensure!(
                meta.is_file() && meta.file_attributes() & REPARSE_POINT == 0,
                "需要常规文件 {name}"
            );
        }
        Ok(Self {
            ort: resources.join("onnxruntime.dll"),
            resources,
        })
    }
}

pub(super) fn verify(root: &Path) -> Result<Vec<u8>> {
    let path = root.join("tiny.cubin");
    ensure!(path.metadata()?.len() == 160352, "tiny.cubin 长度错误");
    let image = fs::read(path)?;
    ensure!(
        voice_pack::sha256_hex(&image) == CUBIN,
        "tiny.cubin 摘要错误"
    );
    for (file, len, pin) in [
        ("onnxruntime.dll", 15709728, ORT),
        ("cublasLt64_12.dll", 668669952, LT),
    ] {
        let mut input = fs::File::open(root.join(file))?;
        let mut hash = Sha256::new();
        ensure!(
            input.metadata()?.len() == len
                && io::copy(&mut input, &mut hash)? == len
                && format!("{:x}", hash.finalize()) == pin,
            "{file} 摘要错误"
        );
    }
    Ok(image)
}

fn system_driver() -> Result<PathBuf> {
    let mut dir = [0u16; 512];
    // SAFETY: per-process loader policy in this single-job CLI, then a writable buffer of the supplied length.
    let n = unsafe {
        ensure!(
            SetDefaultDllDirectories(
                LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
            ) != 0,
            "无法限制 DLL 搜索目录"
        );
        GetSystemDirectoryW(dir.as_mut_ptr(), dir.len() as u32) as usize
    };
    ensure!(n > 0 && n < dir.len(), "无法定位 Windows 系统目录");
    Ok(PathBuf::from(OsString::from_wide(&dir[..n])).join("nvcuda.dll"))
}

pub(in crate::run) fn render(run: &Run, lib: &mut Library, job: FileJob<'_>) -> Result<()> {
    let root = &run.model.model;
    let image = verify(root)?;
    let pack = run.pack()?;
    let encoder = Encoder::inspect(root, &run.model.sha256)?;
    let driver = system_driver()?;
    let (encoded, preparation) = encoder.prepare(
        &run.ort,
        lib.current()?,
        run.cache_pack.as_ref().map(|_| &pack),
    )?;
    // SAFETY: trusted system driver and pinned CUDA 12.9 library and sm_89 image.
    // As on macOS, the application directory must remain trusted and immutable during use.
    let mut backend = unsafe {
        Tiny::load(
            &driver,
            &root.join("cublasLt64_12.dll"),
            &image,
            CUBIN,
            &pack,
            encoded.prepared_voice(),
            Options {
                crop: false,
                fused: true,
                ..Default::default()
            },
        )?
    };
    backend.capture()?;
    job.render(lib, backend, preparation, false, "mixed", None)
}
