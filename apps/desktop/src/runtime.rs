//! Native local model runtime, bundle integrity verification, and testable audio driver abstraction.
//! Never opens audio hardware or loads GPU weights at startup; all model work runs on worker threads.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
use std::path::Path;
use std::{path::PathBuf, sync::Arc, time::Instant};
use voice_audio::{
    BlockObservation, LiveStopReason, LiveTelemetry, Meter, StreamReport, Volume,
    devices::{self, ManagedLive},
    effects::{EffectsConfig, LiveEffects},
    simulate_realtime_stream,
};
use voice_core::{Clip, Stop, Voice};
#[cfg(not(any(vm_mlx_bundle, vm_cuda_bundle)))]
use voice_engine::Bundle;
use voice_engine::{Decoder, RealtimeTier, Session};
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
use voice_pack::Pack;

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
pub const BUNDLE_MANIFEST_SHA256: &str =
    "135e449226ecb47f9732b0cedeaaba1036fa05a101b485b844f508969579aecb";
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
pub const BUNDLE_MIXED_PACK_SHA256: &str =
    "185da74ab021999e3187bbfafc1135d6db8fc754bd3d801152bf81eb171ff65f";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const BUNDLE_ORT_SHA256: &str =
    "c1440b79237783705e156956469f207d51d03d74003886197972af76b966c04c";
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const BUNDLE_METAL_SHA256: &str =
    "338de2de6f54c2febe78e7907f1ca64d3ee179c6337c8e0be29bdaa390b10b87";
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const BUNDLE_PLIST: &[u8] = include_bytes!("../resources/macos/Info.plist");

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const BUNDLE_CUDA_CUBIN_SHA256: &str =
    "5764061762eeeda8f22afbe8bf70e4ec64cf00a5d503151bbdef8f613d48bfe7";
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const BUNDLE_WIN_ORT_SHA256: &str =
    "c23ac24e40ef4f94201d2b9265482ec211a28dfbf2c480273de35db97a38adbb";
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const BUNDLE_WIN_CUBLASLT_SHA256: &str =
    "c3a05ea244c937314afec09f87b91f814c7e27977681f6c67eb51bb06ced3a4a";
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const WIN_REPARSE_POINT: u32 = 0x400;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BUNDLE_WIN_CRT_PINS: [(&str, &str); 4] = [
    (
        "msvcp140.dll",
        "0f885b509a685d2bbfa652fed26b5fb31d88fbdab0a978c641d1c7b8aa460aa9",
    ),
    (
        "msvcp140_1.dll",
        "bfad5aef4c63a669e3c140655cdfdf395b6c979b400a447bd5dcb65ed8826c3d",
    ),
    (
        "vcruntime140.dll",
        "d5e4d9a3e835fa679450145d6a7d94e36573a509317111904d9b3712c30d9066",
    ),
    (
        "vcruntime140_1.dll",
        "1f2d41c4aa5db0bc33ebf7b66d72943a817d7ce6cbe880502a9403823633093f",
    ),
];

pub const WINDOWS_SUPPORTED_TIERS: [RealtimeTier; 5] = RealtimeTier::ALL;

/// Restrict dynamic library loading before opening windows, audio devices, ORT, or CUDA.
pub fn init_platform_security() -> Result<()> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        use windows_sys::Win32::System::LibraryLoader::{
            LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
            SetDefaultDllDirectories,
        };
        // SAFETY: process-wide loader policy restricting DLL searches to the trusted
        // application directory and Windows System32 (never CWD or PATH).
        let ok = unsafe {
            SetDefaultDllDirectories(
                LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        ensure!(ok != 0, "无法限制 Windows DLL 搜索目录");
    }
    Ok(())
}

/// Attach to the parent console ONLY when invoked with CLI arguments and stdout/stderr are not
/// already redirected to pipes (preserving pipe capture while avoiding a console window in GUI mode).
pub fn attach_parent_console_for_cli() {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetStdHandle(nstdhandle: u32) -> isize;
            fn AttachConsole(dwprocessid: u32) -> i32;
        }
        const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
        const STD_ERROR_HANDLE: u32 = -12i32 as u32;
        const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
        // SAFETY: read-only handle check; attaches to parent console only when no pipe/handle exists.
        unsafe {
            let out = GetStdHandle(STD_OUTPUT_HANDLE);
            let err = GetStdHandle(STD_ERROR_HANDLE);
            if (out == 0 || out == -1) && (err == 0 || err == -1) {
                let _ = AttachConsole(ATTACH_PARENT_PROCESS);
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct EngineConfig {
    pub model: Option<PathBuf>,
    pub sha256: Option<String>,
    pub pack: Option<PathBuf>,
    pub pack_sha256: Option<String>,
    pub ort: Option<PathBuf>,
    pub device: Option<String>,
}

impl EngineConfig {
    pub fn validate_cli(&self) -> Result<()> {
        if cfg!(any(vm_mlx_bundle, vm_cuda_bundle))
            && (self.model.is_some()
                || self.sha256.is_some()
                || self.pack.is_some()
                || self.pack_sha256.is_some()
                || self.ort.is_some()
                || self.device.is_some())
        {
            bail!(
                "随包构建固定使用包内已校验的模型与运行库，禁止通过命令行覆盖模型、权重或设备参数"
            );
        }
        Ok(())
    }

    pub fn is_configured(&self) -> bool {
        if cfg!(any(vm_mlx_bundle, vm_cuda_bundle)) {
            return true;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.model.is_none() && locate_mac_bundle().is_ok() {
            return true;
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if self.model.is_none() && locate_win_cuda_bundle().is_ok() {
            return true;
        }
        self.model.is_some() && self.sha256.is_some() && self.ort.is_some()
    }

    pub fn supported_tiers(&self) -> &'static [RealtimeTier] {
        if cfg!(target_os = "windows") || self.device.as_deref() == Some("cuda") {
            &WINDOWS_SUPPORTED_TIERS
        } else {
            &RealtimeTier::ALL
        }
    }

    pub fn backend_summary(&self) -> &'static str {
        if cfg!(vm_mlx_bundle) {
            return "MLX Metal · Apple Silicon 随包混精";
        }
        if cfg!(vm_cuda_bundle) {
            return "CUDA sm_89 · Windows 随包混精融合图";
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.model.is_none() && locate_mac_bundle().is_ok() {
            return "MLX Metal · Apple Silicon 随包混精";
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if self.model.is_none() && locate_win_cuda_bundle().is_ok() {
            return "CUDA sm_89 · Windows 随包混精融合图";
        }
        match self.device.as_deref() {
            Some("mlx") if self.pack.is_some() && self.pack_sha256.is_some() => {
                "MLX Metal · 本地显式权重"
            }
            Some("mlx") => "MLX Metal · 缺少权重包参数",
            Some("cuda") if self.pack.is_some() && self.pack_sha256.is_some() => {
                "CUDA sm_89 · 本地显式权重"
            }
            Some("cuda") => "CUDA sm_89 · 缺少权重包参数",
            Some("cpu") => "ORT CPU · 研发对照（不支持实时监听）",
            _ if self.is_configured() => "本地显式模型包",
            _ => "未绑定实时模型（仅可管理与试听参考音）",
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub struct MacBundlePaths {
    pub resources: PathBuf,
    pub ort: PathBuf,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn locate_mac_bundle() -> Result<MacBundlePaths> {
    ensure!(
        !std::env::vars_os().any(|(key, _)| key.as_encoded_bytes().starts_with(b"DYLD_")),
        "安全限制：禁止在设置 DYLD_ 动态库覆盖的环境中加载随包模型"
    );
    let exe = std::env::current_exe()?.canonicalize()?;
    let contents = exe
        .parent()
        .and_then(Path::parent)
        .context("不在 macOS 应用包 Contents 目录内")?;
    ensure!(
        contents.ends_with("Contents") && exe.ends_with("MacOS/voice-mocker-desktop"),
        "原生主窗入口必须位于 Contents/MacOS/voice-mocker-desktop"
    );
    for dir in ["Resources", "Frameworks"] {
        ensure!(
            contents
                .join(dir)
                .symlink_metadata()
                .with_context(|| format!("缺少包内目录 {dir}"))?
                .is_dir(),
            "包内目录 {dir} 无效，禁止符号链接"
        );
    }
    let plist = contents.join("Info.plist");
    let meta = plist.symlink_metadata().context("缺少 Info.plist")?;
    ensure!(
        meta.is_file()
            && meta.len() == BUNDLE_PLIST.len() as u64
            && std::fs::read(&plist)? == BUNDLE_PLIST,
        "包内 Info.plist 校验不匹配，应用包可能已损坏"
    );
    Ok(MacBundlePaths {
        resources: contents.join("Resources"),
        ort: contents.join("Frameworks/libonnxruntime.1.23.2.dylib"),
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn check_pinned_file(path: &Path, size: u64, expected: &str) -> Result<()> {
    use std::io::Read;
    let meta = path
        .symlink_metadata()
        .with_context(|| format!("缺少文件 {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() == size,
        "文件大小异常或为符号链接：{}",
        path.display()
    );
    let mut bytes = Vec::with_capacity(size as usize + 1);
    std::fs::File::open(path)?
        .take(size + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == size && voice_pack::sha256_hex(&bytes) == expected,
        "SHA-256 摘要校验失败：{}",
        path.display()
    );
    Ok(())
}

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
fn verify_mixed_pack_layout(pack: &Pack) -> Result<()> {
    use voice_pack::Dtype;
    ensure!(
        pack.layout().len() == 1377
            && pack.layout().all(|(name, shape, dtype)| {
                let half = (name.starts_with("xlsr.") || name.starts_with("dit."))
                    && name.ends_with(".weight")
                    && shape.len() >= 2;
                dtype == if half { Dtype::F16 } else { Dtype::F32 }
            }),
        "Tiny 混精权重包张量布局或精度不匹配"
    );
    Ok(())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn bind_mac_bundle_runtime(paths: &MacBundlePaths) -> Result<()> {
    let metal = paths.resources.join("mlx.metallib");
    check_pinned_file(&metal, 1_455_256, BUNDLE_METAL_SHA256).context("校验 mlx.metallib 失败")?;
    check_pinned_file(&paths.ort, 27_623_992, BUNDLE_ORT_SHA256).context("校验 ORT 动态库失败")?;
    voice_backend_mlx::set_metallib_path(metal.to_str().context("应用路径需为有效 UTF-8")?)
        .context("绑定包内 Metal 库失败")?;
    Ok(())
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub struct WinBundlePaths {
    pub app_dir: PathBuf,
    pub resources: PathBuf,
    pub ort: PathBuf,
    pub cublas_lt: PathBuf,
    pub check_crt: bool,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn reject_prebundled_voices_in_dir(dir: &Path) -> Result<()> {
    use std::os::windows::fs::MetadataExt;
    for entry in
        std::fs::read_dir(dir).with_context(|| format!("无法扫描应用目录 {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let meta = path.symlink_metadata()?;
        ensure!(
            meta.file_attributes() & WIN_REPARSE_POINT == 0,
            "安全限制：应用目录内禁止符号链接或重解析点 {}",
            path.display()
        );
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            ensure!(
                !ext.eq_ignore_ascii_case("wav") && !ext.eq_ignore_ascii_case("vmv"),
                "安全限制：随包目录禁止预装任何 WAV 参考录音或 .vmv 音色文件（{}）",
                path.display()
            );
        }
    }
    Ok(())
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub fn locate_win_cuda_bundle() -> Result<WinBundlePaths> {
    use std::os::windows::fs::MetadataExt;
    let raw_exe = std::env::current_exe()?;
    let raw_meta = raw_exe.symlink_metadata().context("无法读取主程序属性")?;
    ensure!(
        raw_meta.is_file() && raw_meta.file_attributes() & WIN_REPARSE_POINT == 0,
        "安全限制：主程序路径禁止使用符号链接或重解析点"
    );
    let exe = raw_exe.canonicalize()?;
    if cfg!(vm_cuda_bundle) {
        let exe_name = exe
            .file_name()
            .and_then(|n| n.to_str())
            .context("无效主程序文件名")?;
        ensure!(
            exe_name.eq_ignore_ascii_case("voice-mocker-desktop.exe"),
            "Windows 原生主窗入口必须为 voice-mocker-desktop.exe"
        );
    }
    let app_dir = exe.parent().context("缺少应用目录")?.to_path_buf();
    let app_meta = app_dir.symlink_metadata().context("无法读取应用目录属性")?;
    ensure!(
        app_meta.is_dir() && app_meta.file_attributes() & WIN_REPARSE_POINT == 0,
        "安全限制：应用目录禁止重解析点"
    );
    let resources = app_dir.join("Resources");
    let res_meta = resources
        .symlink_metadata()
        .context("缺少包内 Resources 目录")?;
    ensure!(
        res_meta.is_dir() && res_meta.file_attributes() & WIN_REPARSE_POINT == 0,
        "需要常规包内 Resources 目录（禁止符号链接或 Junction）"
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
            .with_context(|| format!("缺少随包资源 {name}"))?;
        ensure!(
            meta.is_file() && meta.file_attributes() & WIN_REPARSE_POINT == 0,
            "需要常规文件 {name}（禁止符号链接或重解析点）"
        );
    }
    reject_prebundled_voices_in_dir(&resources)?;
    if cfg!(vm_cuda_bundle) {
        reject_prebundled_voices_in_dir(&app_dir)?;
        for (dll, _) in BUNDLE_WIN_CRT_PINS {
            let meta = app_dir
                .join(dll)
                .symlink_metadata()
                .with_context(|| format!("缺少随包运行库 {dll}"))?;
            ensure!(
                meta.is_file() && meta.file_attributes() & WIN_REPARSE_POINT == 0,
                "需要常规运行库文件 {dll}"
            );
        }
    }
    Ok(WinBundlePaths {
        ort: resources.join("onnxruntime.dll"),
        cublas_lt: resources.join("cublasLt64_12.dll"),
        app_dir,
        resources,
        check_crt: cfg!(vm_cuda_bundle),
    })
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn verify_streamed_sha256(
    path: &Path,
    expected_len: Option<u64>,
    expected_pin: &str,
    label: &str,
) -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::os::windows::fs::MetadataExt;
    let meta = path
        .symlink_metadata()
        .with_context(|| format!("缺少 {label}"))?;
    ensure!(
        meta.is_file() && meta.file_attributes() & WIN_REPARSE_POINT == 0,
        "需要常规文件 {label}"
    );
    let mut input = std::fs::File::open(path).with_context(|| format!("无法读取 {label}"))?;
    let actual_len = input.metadata()?.len();
    if let Some(len) = expected_len {
        ensure!(
            actual_len == len,
            "{label} 长度错误（预期 {len} 字节，实际 {actual_len} 字节）"
        );
    }
    let mut hash = Sha256::new();
    let copied = std::io::copy(&mut input, &mut hash)?;
    ensure!(
        copied == actual_len && format!("{:x}", hash.finalize()) == expected_pin,
        "{label} SHA-256 摘要错误"
    );
    Ok(())
}

/// Aligns with `apps/cli/src/run/bundle/cuda.rs`: verifies exact byte lengths and SHA-256 pins for
/// `tiny.cubin`, `onnxruntime.dll`, `cublasLt64_12.dll` (and bundled MSVC CRT DLLs in bundle builds).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub fn verify_win_cuda_runtime(paths: &WinBundlePaths) -> Result<Vec<u8>> {
    use std::os::windows::fs::MetadataExt;
    init_platform_security()?;
    let cubin_path = paths.resources.join("tiny.cubin");
    let cubin_meta = cubin_path.symlink_metadata().context("缺少 tiny.cubin")?;
    ensure!(
        cubin_meta.is_file()
            && cubin_meta.file_attributes() & WIN_REPARSE_POINT == 0
            && cubin_meta.len() == 160_352,
        "tiny.cubin 长度或文件类型错误"
    );
    let image = std::fs::read(&cubin_path)?;
    ensure!(
        image.len() == 160_352 && voice_pack::sha256_hex(&image) == BUNDLE_CUDA_CUBIN_SHA256,
        "tiny.cubin SHA-256 摘要错误"
    );
    verify_streamed_sha256(
        &paths.ort,
        Some(15_709_728),
        BUNDLE_WIN_ORT_SHA256,
        "onnxruntime.dll",
    )?;
    verify_streamed_sha256(
        &paths.cublas_lt,
        Some(668_669_952),
        BUNDLE_WIN_CUBLASLT_SHA256,
        "cublasLt64_12.dll",
    )?;
    if paths.check_crt {
        for (dll, pin) in BUNDLE_WIN_CRT_PINS {
            verify_streamed_sha256(&paths.app_dir.join(dll), None, pin, dll)?;
        }
    }
    Ok(image)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn system_cuda_driver() -> Result<PathBuf> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
    init_platform_security()?;
    let mut dir = [0u16; 512];
    // SAFETY: writable UTF-16 buffer with exact capacity passed to GetSystemDirectoryW.
    let n = unsafe { GetSystemDirectoryW(dir.as_mut_ptr(), dir.len() as u32) as usize };
    ensure!(n > 0 && n < dir.len(), "无法定位 Windows System32 系统目录");
    let driver = PathBuf::from(OsString::from_wide(&dir[..n])).join("nvcuda.dll");
    ensure!(
        driver.is_file(),
        "未找到系统 NVIDIA CUDA 驱动（System32\\nvcuda.dll），请确认已安装受支持的 NVIDIA 显卡驱动（≥12.9）"
    );
    Ok(driver)
}

pub fn verify_bundle_cli() -> Result<Value> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use voice_engine::Encoder;
        let start = Instant::now();
        let paths = locate_mac_bundle()?;
        let pack = Pack::snapshot(
            &paths.resources.join("mixed.vmpack"),
            BUNDLE_MIXED_PACK_SHA256,
        )?;
        verify_mixed_pack_layout(&pack)?;
        Encoder::inspect(&paths.resources, BUNDLE_MANIFEST_SHA256)?;
        bind_mac_bundle_runtime(&paths)?;
        return Ok(json!({
            "verified": true,
            "entry": "Contents/MacOS/voice-mocker-desktop",
            "mode": "native-persistent-gui",
            "verify_us": start.elapsed().as_micros(),
            "manifest_sha256": BUNDLE_MANIFEST_SHA256,
            "pack_sha256": BUNDLE_MIXED_PACK_SHA256,
            "metallib_sha256": BUNDLE_METAL_SHA256,
            "ort_sha256": BUNDLE_ORT_SHA256,
        }));
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        use voice_engine::Encoder;
        let start = Instant::now();
        let paths = locate_win_cuda_bundle()?;
        let (pack_res, enc_res, rt_res) = std::thread::scope(|scope| {
            let p_handle = std::thread::Builder::new()
                .name("vm-verify-pack".into())
                .spawn_scoped(scope, || {
                    let pack = Pack::snapshot(
                        &paths.resources.join("mixed.vmpack"),
                        BUNDLE_MIXED_PACK_SHA256,
                    )?;
                    verify_mixed_pack_layout(&pack)?;
                    anyhow::Ok(())
                });
            let g_handle = std::thread::Builder::new()
                .name("vm-verify-onnx".into())
                .spawn_scoped(scope, || {
                    Encoder::inspect(&paths.resources, BUNDLE_MANIFEST_SHA256).map(|_| ())
                });
            let rt = verify_win_cuda_runtime(&paths).map(|_| ());
            let p = p_handle
                .and_then(|h| {
                    h.join()
                        .map_err(|_| std::io::Error::other("pack verify panic"))
                })
                .context("权重校验线程异常")
                .and_then(|r| r);
            let g = g_handle
                .and_then(|h| {
                    h.join()
                        .map_err(|_| std::io::Error::other("onnx verify panic"))
                })
                .context("准备图校验线程异常")
                .and_then(|r| r);
            (p, g, rt)
        });
        pack_res?;
        enc_res?;
        rt_res?;
        return Ok(json!({
            "verified": true,
            "entry": "voice-mocker-desktop.exe",
            "mode": "native-persistent-gui",
            "platform": "windows-x64-sm89",
            "supported_tiers": WINDOWS_SUPPORTED_TIERS.map(RealtimeTier::short_label),
            "crt_checked": paths.check_crt,
            "verify_us": start.elapsed().as_micros(),
            "manifest_sha256": BUNDLE_MANIFEST_SHA256,
            "pack_sha256": BUNDLE_MIXED_PACK_SHA256,
            "cubin_sha256": BUNDLE_CUDA_CUBIN_SHA256,
            "ort_sha256": BUNDLE_WIN_ORT_SHA256,
            "cublaslt_sha256": BUNDLE_WIN_CUBLASLT_SHA256,
        }));
    }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64")
    )))]
    {
        bail!("随包校验仅适用于 Windows x64 CUDA 测试包或 Apple Silicon macOS 应用包")
    }
}

pub struct PreparedResult {
    pub session: Box<dyn LiveSession>,
    pub preparation: Option<voice_engine::Preparation>,
    pub prepare_ms: u64,
    pub warmup_ms: u64,
    pub cache_hit: bool,
}

pub trait LiveSession: Send {
    fn provider(&self) -> &'static str;
    fn push_block(&mut self, frame_48k: &[f32]) -> Result<(Vec<f32>, BlockObservation)>;
    fn reset_for_resume(&mut self, stop: Stop, tier: RealtimeTier) -> Result<()>;
    fn cancel(&mut self);
    fn schedule_stats(&self) -> (u8, u64, u64);
}

mod permit;
use permit::ModelPermit;

struct TypedSession<D: Decoder> {
    inner: Session<D>,
    provider: &'static str,
    // Rust drops fields in declaration order. Release only after inner drops.
    _permit: Option<ModelPermit>,
}

impl<D: Decoder + 'static> LiveSession for TypedSession<D> {
    fn provider(&self) -> &'static str {
        self.provider
    }
    fn push_block(&mut self, frame_48k: &[f32]) -> Result<(Vec<f32>, BlockObservation)> {
        let rendered = self.inner.push(frame_48k)?;
        let obs = BlockObservation {
            overran: rendered.overran(),
            steps: rendered.steps(),
            inference_us: rendered.inference_us(),
            sola_us: rendered.sola_us(),
        };
        Ok((rendered.to_vec(), obs))
    }
    fn reset_for_resume(&mut self, stop: Stop, tier: RealtimeTier) -> Result<()> {
        self.inner.reset_live(stop, tier)
    }
    fn cancel(&mut self) {
        self.inner.cancel();
    }
    fn schedule_stats(&self) -> (u8, u64, u64) {
        match self.inner.schedule() {
            Some(s) => (s.current_steps(), s.downgrades, s.overruns),
            None => (10, 0, 0),
        }
    }
}

pub struct LiveRequest {
    pub mic: String,
    pub phones: String,
    pub volume: Volume,
    pub effects: EffectsConfig,
    pub tier: RealtimeTier,
    pub input_meter: Meter,
    pub output_meter: Meter,
    pub telemetry: Arc<LiveTelemetry>,
    pub stop: Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicPermission {
    NotDetermined,
    Authorized,
    Denied,
    Restricted,
}

impl MicPermission {
    pub fn from_av_status(status: isize) -> Self {
        match status {
            0 => Self::NotDetermined,
            1 => Self::Restricted,
            2 => Self::Denied,
            3 => Self::Authorized,
            _ => Self::Denied,
        }
    }

    pub fn recovery_guidance(self) -> &'static str {
        match self {
            Self::Authorized => "",
            Self::NotDetermined => "请在系统弹窗中允许使用麦克风。",
            Self::Denied => {
                "请在「系统设置 → 隐私与安全性 → 麦克风」中允许 Voice Mocker 使用麦克风，然后点击「刷新设备」。"
            }
            Self::Restricted => {
                "麦克风访问受系统策略限制（如屏幕使用时间或设备管理描述文件）：请在「系统设置 → 隐私与安全性 → 麦克风」或访问限制设置中解除限制后再试。"
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub mod macos_tcc {
    use super::MicPermission;
    use anyhow::{Context, Result, ensure};
    use block2::RcBlock;
    use objc2::{
        msg_send,
        runtime::{AnyClass, AnyObject, Bool},
    };
    use std::{
        sync::mpsc::{RecvTimeoutError, sync_channel},
        time::Duration,
    };
    use voice_core::Stop;

    #[link(name = "AVFoundation", kind = "framework")]
    unsafe extern "C" {
        static AVMediaTypeAudio: *const AnyObject;
    }

    /// Read-only TCC query via `+[AVCaptureDevice authorizationStatusForMediaType:]`.
    /// Never triggers the macOS system permission prompt.
    pub fn query_mic_permission() -> Result<MicPermission> {
        let cls =
            AnyClass::get(c"AVCaptureDevice").context("无法加载 macOS AVCaptureDevice 权限接口")?;
        // SAFETY: `AVMediaTypeAudio` is a static NSString* exported by AVFoundation,
        // and `authorizationStatusForMediaType:` is thread-safe and side-effect-free.
        let status: isize = unsafe {
            let media_type = AVMediaTypeAudio;
            ensure!(!media_type.is_null(), "AVMediaTypeAudio 常量为空");
            msg_send![cls, authorizationStatusForMediaType: media_type]
        };
        Ok(MicPermission::from_av_status(status))
    }

    /// Asynchronous first-time TCC request via `+[AVCaptureDevice requestAccessForMediaType:completionHandler:]`.
    /// Requested during GUI startup or on demand. Polls `stop` so cancelling
    /// or closing the window immediately abandons waiting and never opens the microphone later.
    pub fn request_mic_permission(stop: &Stop) -> Result<MicPermission> {
        let current = query_mic_permission()?;
        if current != MicPermission::NotDetermined {
            return Ok(current);
        }
        let cls =
            AnyClass::get(c"AVCaptureDevice").context("无法加载 macOS AVCaptureDevice 权限接口")?;
        let (tx, rx) = sync_channel::<bool>(1);
        let handler = RcBlock::new(move |granted: Bool| {
            let _ = tx.send(granted.as_bool());
        });
        // SAFETY: Objective-C copies `RcBlock` onto the heap for GCD completion delivery;
        // `tx` stays valid inside the copied block even if the caller cancels and returns early.
        unsafe {
            let media_type = AVMediaTypeAudio;
            ensure!(!media_type.is_null(), "AVMediaTypeAudio 常量为空");
            let _: () = msg_send![
                cls,
                requestAccessForMediaType: media_type,
                completionHandler: &*handler
            ];
        }
        loop {
            if stop.cancelled() {
                return Ok(MicPermission::NotDetermined);
            }
            match rx.recv_timeout(Duration::from_millis(25)) {
                Ok(true) => return Ok(MicPermission::Authorized),
                Ok(false) => {
                    let refreshed = query_mic_permission().unwrap_or(MicPermission::Denied);
                    return Ok(if refreshed == MicPermission::Restricted {
                        MicPermission::Restricted
                    } else {
                        MicPermission::Denied
                    });
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return query_mic_permission(),
            }
        }
    }
}

pub trait AudioDriver: Send + Sync {
    fn is_model_available(&self) -> bool;
    fn backend_summary(&self) -> &'static str;
    fn supported_tiers(&self) -> &'static [RealtimeTier] {
        &RealtimeTier::ALL
    }
    fn mic_permission(&self) -> Result<MicPermission> {
        Ok(MicPermission::Authorized)
    }
    fn request_mic_permission(&self, _stop: Stop) -> Result<MicPermission> {
        self.mic_permission()
    }
    /// System defaults come first when available.
    fn list_devices(&self) -> (Result<Vec<String>>, Result<Vec<String>>);
    fn test_device(
        &self,
        input: bool,
        name: &str,
        gain: u8,
        stop: Stop,
        meter: Meter,
    ) -> Result<()>;
    fn preview_clip(
        &self,
        clip: &Clip,
        phones: &str,
        gain: u8,
        stop: Stop,
        output_meter: Meter,
    ) -> Result<()>;
    fn prepare_session(
        &self,
        voice: &Voice,
        tier: RealtimeTier,
        stop: Stop,
    ) -> Result<PreparedResult>;
    fn run_live(
        &self,
        session: &mut dyn LiveSession,
        req: LiveRequest,
    ) -> Result<(LiveStopReason, StreamReport)>;
}

pub struct SystemAudioDriver {
    pub config: EngineConfig,
}

impl SystemAudioDriver {
    pub fn new(config: EngineConfig) -> Self {
        Self { config }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn prepare_mlx(
        &self,
        resources: &Path,
        manifest_sha: &str,
        pack_path: &Path,
        pack_sha: &str,
        ort_path: &Path,
        is_bundle: bool,
        voice: &Voice,
        tier: RealtimeTier,
        stop: Stop,
    ) -> Result<PreparedResult> {
        use voice_backend_mlx::{Dit, Options, Tiny};
        use voice_engine::Encoder;

        let t0 = Instant::now();
        ensure!(!stop.cancelled(), "已取消准备");
        let permit = ModelPermit::acquire(&stop)?;
        let (pack, encoder) = std::thread::scope(|scope| -> Result<(Pack, Encoder)> {
            let g = std::thread::Builder::new()
                .name("vm-verify-graph".into())
                .spawn_scoped(scope, || Encoder::inspect(resources, manifest_sha))?;
            let p = Pack::snapshot(pack_path, pack_sha).and_then(|pack| {
                verify_mixed_pack_layout(&pack)?;
                Ok(pack)
            });
            let enc = g
                .join()
                .map_err(|_| anyhow::anyhow!("模型准备图校验线程异常"))?;
            Ok((p?, enc?))
        })?;
        ensure!(!stop.cancelled(), "已取消准备");

        if is_bundle {
            let bundle_paths = MacBundlePaths {
                resources: resources.to_path_buf(),
                ort: ort_path.to_path_buf(),
            };
            bind_mac_bundle_runtime(&bundle_paths)?;
        } else if let Some(contents) = std::env::current_exe()?.parent().and_then(Path::parent)
            && contents.ends_with("Contents")
        {
            // The preview app carries MLX shaders but loads the user's external graphs.
            let metal = contents.join("Resources/mlx.metallib");
            voice_backend_mlx::set_metallib_path(metal.to_str().context("应用路径需为有效 UTF-8")?)
                .context("绑定应用 Metal 库失败")?;
        }

        let cache_opt = voice.saved().then_some(&pack);
        let (encoded, prep) = if is_bundle {
            encoder.prepare_mlx_bundle(ort_path, voice, cache_opt)?
        } else {
            encoder.prepare(ort_path, voice, cache_opt)?
        };
        ensure!(!stop.cancelled(), "已取消准备");

        let backend = Tiny::load_live(
            pack,
            encoded.prepared_voice(),
            Options {
                mixed: true,
                compiled: true,
                dit: Dit::Packed,
            },
            tier,
        )
        .context("初始化 Apple Silicon MLX Metal 引擎失败")?;
        drop(encoded);
        ensure!(!stop.cancelled(), "已取消准备");

        let provider = backend.caps().provider;
        let prepare_ms = t0.elapsed().as_millis() as u64;
        let t_warm = Instant::now();
        let mut session = Session::prepare(backend, stop.clone());
        session.start_live_tier(tier)?;
        let warmup_ms = t_warm.elapsed().as_millis() as u64;

        let cache_hit = prep.cache_hit == Some(true);
        Ok(PreparedResult {
            session: Box::new(TypedSession {
                inner: session,
                provider,
                _permit: Some(permit),
            }),
            preparation: Some(prep),
            prepare_ms,
            warmup_ms,
            cache_hit,
        })
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    fn prepare_cuda(
        &self,
        paths: &WinBundlePaths,
        manifest_sha: &str,
        pack_path: &Path,
        pack_sha: &str,
        voice: &Voice,
        tier: RealtimeTier,
        stop: Stop,
    ) -> Result<PreparedResult> {
        use voice_backend_cuda::{Options, Tiny};
        use voice_engine::Encoder;

        let t0 = Instant::now();
        ensure!(!stop.cancelled(), "已取消准备");

        let permit = ModelPermit::acquire(&stop)?;
        let (pack_res, enc_res, rt_res) = std::thread::scope(|scope| {
            let p_handle = std::thread::Builder::new()
                .name("vm-cuda-pack".into())
                .spawn_scoped(scope, || -> Result<Pack> {
                    let pack = Pack::snapshot(pack_path, pack_sha)?;
                    verify_mixed_pack_layout(&pack)?;
                    Ok(pack)
                });
            let g_handle = std::thread::Builder::new()
                .name("vm-cuda-onnx".into())
                .spawn_scoped(scope, || Encoder::inspect(&paths.resources, manifest_sha));
            let rt = verify_win_cuda_runtime(paths);
            let p = p_handle
                .and_then(|h| {
                    h.join()
                        .map_err(|_| std::io::Error::other("pack thread panic"))
                })
                .context("模型权重校验线程异常")
                .and_then(|r| r);
            let g = g_handle
                .and_then(|h| {
                    h.join()
                        .map_err(|_| std::io::Error::other("onnx thread panic"))
                })
                .context("模型准备图校验线程异常")
                .and_then(|r| r);
            (p, g, rt)
        });
        let pack = pack_res?;
        let encoder = enc_res?;
        let cubin_image = rt_res?;
        ensure!(!stop.cancelled(), "已取消准备");

        let driver = system_cuda_driver()?;
        let cache_opt = voice.saved().then_some(&pack);
        let (encoded, prep) = encoder.prepare(&paths.ort, voice, cache_opt)?;
        ensure!(!stop.cancelled(), "已取消准备");

        // SAFETY: DLL search directories are restricted to the application folder and System32;
        // `nvcuda.dll` comes from GetSystemDirectoryW, and `cublasLt64_12.dll` + `tiny.cubin`
        // were verified against their pinned SHA-256 digests above.
        let mut backend = unsafe {
            Tiny::load(
                &driver,
                &paths.cublas_lt,
                &cubin_image,
                BUNDLE_CUDA_CUBIN_SHA256,
                &pack,
                encoded.prepared_voice(),
                Options {
                    crop: false,
                    fused: true,
                    tier,
                },
            )
        }
        .context("初始化本机 NVIDIA CUDA sm_89 实时引擎失败")?;
        drop((encoded, pack, cubin_image));
        ensure!(!stop.cancelled(), "已取消准备");

        backend
            .capture()
            .context("录制 CUDA Graph 实时推理图失败")?;
        ensure!(!stop.cancelled(), "已取消准备");

        let provider = backend.caps().provider;
        let prepare_ms = t0.elapsed().as_millis() as u64;
        let t_warm = Instant::now();
        let mut session = Session::prepare(backend, stop);
        session.start_live_tier(tier)?;
        let warmup_ms = t_warm.elapsed().as_millis() as u64;
        let cache_hit = prep.cache_hit == Some(true);

        Ok(PreparedResult {
            session: Box::new(TypedSession {
                inner: session,
                provider,
                _permit: Some(permit),
            }),
            preparation: Some(prep),
            prepare_ms,
            warmup_ms,
            cache_hit,
        })
    }
}

impl AudioDriver for SystemAudioDriver {
    fn is_model_available(&self) -> bool {
        self.config.is_configured()
    }

    fn backend_summary(&self) -> &'static str {
        self.config.backend_summary()
    }

    fn supported_tiers(&self) -> &'static [RealtimeTier] {
        self.config.supported_tiers()
    }

    fn mic_permission(&self) -> Result<MicPermission> {
        #[cfg(target_os = "macos")]
        {
            macos_tcc::query_mic_permission()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(MicPermission::from_av_status(3))
        }
    }

    fn request_mic_permission(&self, stop: Stop) -> Result<MicPermission> {
        #[cfg(target_os = "macos")]
        {
            macos_tcc::request_mic_permission(&stop)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = stop;
            Ok(MicPermission::Authorized)
        }
    }

    fn list_devices(&self) -> (Result<Vec<String>>, Result<Vec<String>>) {
        (devices::list(true), devices::list(false))
    }

    fn test_device(
        &self,
        input: bool,
        name: &str,
        gain: u8,
        stop: Stop,
        meter: Meter,
    ) -> Result<()> {
        if input {
            let permission = self.mic_permission()?;
            ensure!(
                permission == MicPermission::Authorized,
                "{}",
                permission.recovery_guidance()
            );
            devices::test_input(name, stop, meter)
        } else {
            devices::test_output(name, gain, stop, meter)
        }
    }

    fn preview_clip(
        &self,
        clip: &Clip,
        phones: &str,
        gain: u8,
        stop: Stop,
        output_meter: Meter,
    ) -> Result<()> {
        devices::preview_metered(clip, phones, gain, stop, output_meter)
    }

    fn prepare_session(
        &self,
        voice: &Voice,
        tier: RealtimeTier,
        stop: Stop,
    ) -> Result<PreparedResult> {
        self.config.validate_cli()?;
        let supported = self.supported_tiers();
        ensure!(
            supported.contains(&tier),
            "当前平台后端不支持档位「{}」（可用档位：{}），绝不自动降级",
            tier.short_label(),
            supported
                .iter()
                .map(|t| t.short_label())
                .collect::<Vec<_>>()
                .join("、")
        );

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if cfg!(vm_mlx_bundle) || self.config.model.is_none() {
                let paths = locate_mac_bundle().context(
                    "未能定位随包本地模型资源（请从完整的 Voice Mocker.app 启动，或通过命令行显式指定模型包）",
                )?;
                let pack_path = paths.resources.join("mixed.vmpack");
                return self.prepare_mlx(
                    &paths.resources,
                    BUNDLE_MANIFEST_SHA256,
                    &pack_path,
                    BUNDLE_MIXED_PACK_SHA256,
                    &paths.ort,
                    true,
                    voice,
                    tier,
                    stop,
                );
            }
            if self.config.device.as_deref() == Some("mlx") {
                let model = self.config.model.as_deref().context("缺少 --model")?;
                let sha = self.config.sha256.as_deref().context("缺少 --sha256")?;
                let pack = self.config.pack.as_deref().context("MLX 需要 --pack")?;
                let pack_sha = self
                    .config
                    .pack_sha256
                    .as_deref()
                    .context("MLX 需要 --pack-sha256")?;
                let ort = self.config.ort.as_deref().context("缺少 --ort")?;
                return self.prepare_mlx(model, sha, pack, pack_sha, ort, false, voice, tier, stop);
            }
        }

        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            if cfg!(vm_cuda_bundle) || self.config.model.is_none() {
                let paths = locate_win_cuda_bundle().context(
                    "未能定位随包 Windows Resources 模型与运行库目录（请从完整解压的应用目录启动 voice-mocker-desktop.exe）",
                )?;
                let pack_path = paths.resources.join("mixed.vmpack");
                return self.prepare_cuda(
                    &paths,
                    BUNDLE_MANIFEST_SHA256,
                    &pack_path,
                    BUNDLE_MIXED_PACK_SHA256,
                    voice,
                    tier,
                    stop,
                );
            }
            if self.config.device.as_deref() == Some("cuda") {
                let model = self.config.model.as_deref().context("缺少 --model")?;
                let sha = self.config.sha256.as_deref().context("缺少 --sha256")?;
                let pack = self.config.pack.as_deref().context("CUDA 需要 --pack")?;
                let pack_sha = self
                    .config
                    .pack_sha256
                    .as_deref()
                    .context("CUDA 需要 --pack-sha256")?;
                let ort = self.config.ort.as_deref().context("缺少 --ort")?;
                ensure!(
                    ort.is_absolute() && model.is_absolute() && pack.is_absolute(),
                    "CUDA 显式模型与动态库参数须为受信任的绝对路径"
                );
                let paths = WinBundlePaths {
                    app_dir: model.to_path_buf(),
                    resources: model.to_path_buf(),
                    ort: ort.to_path_buf(),
                    cublas_lt: model.join("cublasLt64_12.dll"),
                    check_crt: false,
                };
                return self.prepare_cuda(&paths, sha, pack, pack_sha, voice, tier, stop);
            }
        }

        #[cfg(vm_mlx_bundle)]
        bail!("随包 MLX 构建仅支持 Apple Silicon macOS");
        #[cfg(vm_cuda_bundle)]
        bail!("随包 CUDA 构建仅支持 64 位 Windows（sm_89）");

        #[cfg(not(any(vm_mlx_bundle, vm_cuda_bundle)))]
        {
            let t0 = Instant::now();
            let permit = ModelPermit::acquire(&stop)?;
            let bundle = Bundle::inspect(
                self.config
                    .model
                    .as_deref()
                    .context("尚未配置受信任的本地模型包")?,
                self.config.sha256.as_deref().context("缺少模型摘要")?,
            )?;
            ensure!(!bundle.manifest.synthetic, "合成测试图不可用于实时麦克风");
            let backend = bundle.prepare(
                self.config.ort.as_deref().context("缺少 ORT 动态库路径")?,
                self.config
                    .device
                    .as_deref()
                    .context("请显式指定推理设备")?,
                &voice.clip(),
            )?;
            let provider = backend.caps().provider;
            let prepare_ms = t0.elapsed().as_millis() as u64;
            let t_warm = Instant::now();
            let mut session = Session::prepare(backend, stop);
            session.start_live_tier(tier)?;
            let warmup_ms = t_warm.elapsed().as_millis() as u64;
            Ok(PreparedResult {
                session: Box::new(TypedSession {
                    inner: session,
                    provider,
                    _permit: Some(permit),
                }),
                preparation: None,
                prepare_ms,
                warmup_ms,
                cache_hit: false,
            })
        }
    }

    fn run_live(
        &self,
        session: &mut dyn LiveSession,
        req: LiveRequest,
    ) -> Result<(LiveStopReason, StreamReport)> {
        let perm = self.mic_permission()?;
        if perm != MicPermission::Authorized {
            session.cancel();
            bail!("{}", perm.recovery_guidance());
        }
        let LiveRequest {
            mic,
            phones,
            volume,
            effects,
            tier,
            input_meter,
            output_meter,
            telemetry,
            stop,
        } = req;
        // Each worker (including a resumed stream) owns fresh effect histories.
        let mut effects = LiveEffects::new(effects);
        let res = devices::monitor_live(
            ManagedLive {
                mic: &mic,
                phones: &phones,
                volume,
                adaptive: tier.adaptive(),
                input_meter,
                output_meter,
                telemetry,
                stop,
            },
            |frame| effects.push(frame, |input| session.push_block(input)),
        );
        session.cancel();
        let (reason, report) = res?;
        Ok((reason, effects.finish(report)))
    }
}

/// Pure deterministic harmonic wave generator for headless synthetic testing (never uses user audio).
pub fn generate_synthetic_harmonics(samples: usize, rate: u32, base_hz: f64) -> Vec<f32> {
    use std::f64::consts::TAU;
    (0..samples)
        .map(|n| {
            let t = n as f64 / rate as f64;
            let phase = TAU * (base_hz * t + 3.0 * (7.0 * t).sin() + 0.4 * (31.0 * t).sin());
            let mut y = 0.0;
            for k in 1..=16 {
                y += (k as f64 * phase).sin() / k as f64;
            }
            let env = 0.14 + 0.11 * (23.0 * t).sin();
            ((y * env * 32767.0).round() / 32768.0).clamp(-0.99, 0.99) as f32
        })
        .collect()
}

fn percentiles_u64(values: &[u64]) -> Value {
    if values.is_empty() {
        return json!({"count": 0, "p50": null, "p95": null, "p99": null, "max": null});
    }
    let mut v = values.to_vec();
    v.sort_unstable();
    let pick = |pct: usize| v[(v.len() * pct).div_ceil(100).saturating_sub(1)];
    json!({
        "count": v.len(),
        "p50": pick(50),
        "p95": pick(95),
        "p99": pick(99),
        "max": v.last().copied(),
    })
}

fn percentiles_f64(values: &[f64]) -> Value {
    if values.is_empty() {
        return json!({"count": 0, "p50": null, "p95": null, "max": null});
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let pick =
        |pct: usize| (v[(v.len() * pct).div_ceil(100).saturating_sub(1)] * 100.0).round() / 100.0;
    let max = (v.last().copied().unwrap_or(0.0) * 100.0).round() / 100.0;
    json!({
        "count": v.len(),
        "p50": pick(50),
        "p95": pick(95),
        "max": max,
    })
}

#[cfg(test)]
mod effects_test;

#[cfg(test)]
pub fn run_headless_synthetic_live(
    driver: &dyn AudioDriver,
    tier: RealtimeTier,
    seconds: u32,
) -> Result<Value> {
    simulate_with_effects(driver, tier, seconds, EffectsConfig::default())
}

/// Synthetic live-cadence test against a local model with a discarding playback double.
/// Never opens a GUI window, microphone, or speaker/headphone output.
pub fn simulate_with_effects(
    driver: &dyn AudioDriver,
    tier: RealtimeTier,
    seconds: u32,
    config: EffectsConfig,
) -> Result<Value> {
    ensure!((1..=60).contains(&seconds), "测试时长需在 1–60 秒之间");
    let supported = driver.supported_tiers();
    ensure!(
        supported.contains(&tier),
        "当前后端不支持档位「{}」（可用档位：{}）",
        tier.short_label(),
        supported
            .iter()
            .map(|t| t.short_label())
            .collect::<Vec<_>>()
            .join("、")
    );
    let tmp = tempfile::tempdir()?;
    let ref_wav = tmp.path().join("synthetic_ref.wav");
    let ref_pcm = generate_synthetic_harmonics(16000 * 5, 16000, 212.0);
    voice_core::write_output(&ref_wav, 16000, &ref_pcm)?;
    let clip = voice_core::Recording::open(&ref_wav)?.select(0, true)?;
    let mut lib = voice_core::Library::default();
    lib.add("合成基准参考", clip, false)?;
    let voice = lib.current()?.clone();

    let stop = Stop::default();
    let prepared = driver.prepare_session(&voice, tier, stop.clone())?;
    let mut session = prepared.session;
    let provider = session.provider();

    let live_pcm = generate_synthetic_harmonics(48000 * seconds as usize, 48000, 135.0);
    let telemetry = Arc::new(LiveTelemetry::default());
    let init = Instant::now();
    let mut effects = LiveEffects::new(config);
    let effects_init_us = init.elapsed().as_micros() as u64;
    let result = simulate_realtime_stream(
        &live_pcm,
        48000,
        48000,
        tier.adaptive(),
        stop,
        telemetry,
        |frame| effects.push(frame, |input| session.push_block(input)),
    );
    let (final_steps, downgrades, overruns) = session.schedule_stats();
    session.cancel();
    let (_, report) = result?;
    let report = effects.finish(report);
    let (denoise_time, natural_time) = effects.processing_time();

    let joined_us: Vec<u64> = report
        .inference_us
        .iter()
        .zip(&report.sola_us)
        .map(|(a, b)| a + b)
        .collect();
    let steady_start = joined_us.len().min(1);

    Ok(json!({
        "mode": "headless_synthetic_realtime_double",
        "hardware_audio_opened": false,
        "ui_opened": false,
        "media": "pure_synthetic_harmonics_only",
        "effects": config,
        "effects_init_us": effects_init_us,
        "denoise_total_us": denoise_time.as_micros() as u64,
        "natural_total_us": natural_time.as_micros() as u64,
        "provider": provider,
        "tier": tier.short_label(),
        "initial_steps": tier.initial_steps(),
        "final_steps": final_steps,
        "adaptive": tier.adaptive(),
        "duration_s": seconds,
        "prepare_ms": prepared.prepare_ms,
        "warmup_ms": prepared.warmup_ms,
        "feature_cache_hit": prepared.cache_hit,
        "stop_reason": report.stop_reason,
        "blocks_rendered": report.blocks_rendered,
        "downgrades": downgrades,
        "schedule_overruns": overruns,
        "overrun_silenced_blocks": report.overrun_blocks,
        "dropped_backlog_blocks": report.dropped_blocks,
        "underrun_frames": report.underrun_frames,
        "first_queued_ms": report.first_queued_us.map(|u| u as f64 / 1000.0),
        "first_non_silent_play_ms": report.first_non_silent_play_us.map(|u| u as f64 / 1000.0),
        "first_output_before_input_end": report.first_output_before_input_end,
        "feed_resample_us": percentiles_u64(&report.feed_resample_us),
        "inference_us": percentiles_u64(&report.inference_us),
        "steady_inference_us": percentiles_u64(&report.inference_us[steady_start..]),
        "sola_us": percentiles_u64(&report.sola_us),
        "steady_block_with_sola_us": percentiles_u64(&joined_us[steady_start..]),
        "playback_push_us": percentiles_u64(&report.playback_push_us),
        "input_queue_ms": percentiles_f64(&report.input_queue_ms),
        "output_cushion_ms": percentiles_f64(&report.output_cushion_ms),
        "output_queue_ms": percentiles_f64(&report.output_queue_ms),
        "total_output_samples": report.total_output_samples,
        "silent_output_samples": report.silent_output_samples,
        "silence_ratio": (report.silence_ratio * 10000.0).round() / 10000.0,
        "estimated_steady_e2e_ms": report.estimated_steady_e2e_ms.map(|v| (v * 10.0).round() / 10.0),
    }))
}
