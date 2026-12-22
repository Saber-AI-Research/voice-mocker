//! Offline-only CLI surface. Only the trusted executable supplies paths and pins.
use super::{Model, Run};
use anyhow::{Result, ensure};
use clap::Args;
use std::path::PathBuf;
use voice_core::Library;
use voice_engine::Encoder;
use voice_pack::Pack;

#[cfg(feature = "devices")]
compile_error!("The offline bundle must be built without devices");

// Reference pins for the optional offline bundle.
// The pinned manifest in turn pins the in-memory prepare.onnx snapshot.
const MANIFEST: &str = "135e449226ecb47f9732b0cedeaaba1036fa05a101b485b844f508969579aecb";
const MIXED: &str = "185da74ab021999e3187bbfafc1135d6db8fc754bd3d801152bf81eb171ff65f";

struct Paths {
    resources: PathBuf,
    ort: PathBuf,
}

#[cfg(vm_mlx_bundle)]
mod mlx;
#[cfg(vm_mlx_bundle)]
pub(super) use mlx::bind_runtime;
#[cfg(vm_cuda_bundle)]
pub(super) mod cuda;

pub fn verify() -> Result<()> {
    let paths = Paths::locate()?;
    Pack::snapshot(&paths.resources.join("mixed.vmpack"), MIXED)?;
    Encoder::inspect(&paths.resources, MANIFEST)?;
    #[cfg(vm_mlx_bundle)]
    bind_runtime(&paths.ort, &paths.resources)?;
    #[cfg(vm_cuda_bundle)]
    cuda::verify(&paths.resources)?;
    println!("随包资源校验通过");
    Ok(())
}

#[derive(Args)]
pub struct Offline {
    #[cfg_attr(vm_mlx_bundle, arg(long, default_value = "mlx", value_parser = ["mlx"]))]
    #[cfg_attr(vm_cuda_bundle, arg(long, default_value = "cuda", value_parser = ["cuda"]))]
    device: String,
    /// 显式允许读写已保存音色的加密特征缓存
    #[arg(long, conflicts_with = "reference")]
    cache: bool,
    #[arg(long, conflicts_with = "reference")]
    voice: Option<u64>,
    /// 临时参考音，不写库
    #[arg(long, requires = "authorized")]
    reference: Option<PathBuf>,
    /// 确认使用本人或已获授权的录音
    #[arg(long, requires = "reference")]
    authorized: bool,
    #[arg(long, requires = "reference")]
    start_ms: Option<u32>,
}
impl Offline {
    pub fn validate(&self, live: bool) -> Result<()> {
        ensure!(!live, "仅支持随包离线转换");
        Ok(())
    }
    pub fn file(
        self,
        lib: &mut Library,
        input: PathBuf,
        output: Option<PathBuf>,
        entered: std::time::Instant,
    ) -> Result<()> {
        let paths = Paths::locate()?;
        let pack = paths.resources.join("mixed.vmpack");
        let run = Run {
            model: Model {
                model: paths.resources,
                sha256: MANIFEST.into(),
            },
            device: self.device,
            pack: (!self.cache).then(|| pack.clone()),
            cache_pack: self.cache.then_some(pack),
            pack_sha256: Some(MIXED.into()),
            precision: None,
            ort: paths.ort,
            voice: self.voice,
            reference: self.reference,
            authorized: self.authorized,
            start_ms: self.start_ms,
        };
        run.validate(false)?;
        run.file(lib, input, output, entered)
    }
}
