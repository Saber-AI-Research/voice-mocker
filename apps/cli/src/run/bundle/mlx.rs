use super::Paths;
use anyhow::{Context, Result, ensure};
use std::{env, fs, io::Read, path::Path};

const ORT: &str = "c1440b79237783705e156956469f207d51d03d74003886197972af76b966c04c";
const METAL: &str = "338de2de6f54c2febe78e7907f1ca64d3ee179c6337c8e0be29bdaa390b10b87";
const PLIST: &[u8] = include_bytes!("../../../../../research/mlx/Info.plist");

impl Paths {
    pub(super) fn locate() -> Result<Self> {
        ensure!(
            !env::vars_os().any(|(key, _)| key.as_encoded_bytes().starts_with(b"DYLD_")),
            "禁止 DYLD_ 加载路径覆盖"
        );
        let exe = env::current_exe()?.canonicalize()?;
        let contents = exe
            .parent()
            .and_then(Path::parent)
            .context("缺少 Contents")?;
        ensure!(
            contents.ends_with("Contents") && exe.ends_with("MacOS/voice-mocker"),
            "入口必须位于 Contents/MacOS/voice-mocker"
        );
        for dir in ["Resources", "Frameworks"] {
            ensure!(
                contents.join(dir).symlink_metadata()?.is_dir(),
                "需要包内目录 {dir}，禁止符号链接"
            );
        }
        let plist = contents.join("Info.plist");
        let meta = plist.symlink_metadata()?;
        ensure!(
            meta.is_file() && meta.len() == PLIST.len() as u64 && fs::read(plist)? == PLIST,
            "Info.plist 不匹配"
        );
        Ok(Self {
            resources: contents.join("Resources"),
            ort: contents.join("Frameworks/libonnxruntime.1.23.2.dylib"),
        })
    }
}

fn check_library(path: &Path, size: u64, expected: &str) -> Result<()> {
    let meta = path.symlink_metadata()?;
    ensure!(
        meta.is_file() && meta.len() == size,
        "需要正确大小的常规文件"
    );
    // Use the same ARM SHA-2 implementation as the model snapshots. The
    // larger of these two bounded buffers is 27.7 MB and drops before ORT.
    let mut bytes = Vec::with_capacity(size as usize + 1);
    fs::File::open(path)?
        .take(size + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == size && voice_pack::sha256_hex(&bytes) == expected,
        "SHA-256 不匹配"
    );
    Ok(())
}

// Call after both model snapshots have passed verification and immediately
// before ORT initialization. This CLI creates only one MLX session per process.
pub(in crate::run) fn bind_runtime(ort: &Path, resources: &Path) -> Result<()> {
    let metal = resources.join("mlx.metallib");
    check_library(&metal, 1_455_256, METAL).context("mlx.metallib")?;
    check_library(ort, 27_623_992, ORT).context("ORT dylib")?;
    voice_backend_mlx::set_metallib_path(metal.to_str().context("需要 UTF-8 路径")?)?;
    Ok(())
}
