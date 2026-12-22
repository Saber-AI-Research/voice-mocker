use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};
use voice_core::{Library, Recording, write_output};
use voice_engine::{Backend, Bundle, Decoder, FRAME, Preparation, Session};
use voice_pack::Pack;
use zeroize::Zeroizing;

#[cfg(any(vm_mlx_bundle, vm_cuda_bundle))]
pub mod bundle;

#[derive(Args)]
pub struct Model {
    #[arg(long)]
    model: PathBuf,
    /// 从可信渠道独立取得的 manifest SHA-256
    #[arg(long)]
    sha256: String,
}
impl Model {
    fn load(&self) -> Result<Bundle> {
        Bundle::inspect(&self.model, &self.sha256)
    }
    #[cfg(not(any(vm_mlx_bundle, vm_cuda_bundle)))]
    pub fn inspect(&self) -> Result<()> {
        println!("{}", serde_json::to_string(&self.load()?.manifest)?);
        Ok(())
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    Mixed,
    F32,
}

#[derive(Args)]
pub struct Run {
    #[command(flatten)]
    model: Model,
    /// cpu 或 mlx（仅 Apple Silicon 离线），不自动降级
    #[arg(long)]
    device: String,
    /// MLX 本地 vm-pack/2，只用于推理，不读写特征缓存
    #[arg(long, group = "pack_source", requires = "pack_sha256")]
    pack: Option<PathBuf>,
    /// 显式启用已保存音色的加密特征缓存。MLX 使用同一包推理，代替 --pack
    #[arg(
        long,
        group = "pack_source",
        requires = "pack_sha256",
        conflicts_with = "reference"
    )]
    cache_pack: Option<PathBuf>,
    /// 从可信渠道独立取得的整包 SHA-256
    #[arg(long, requires = "pack_source")]
    pack_sha256: Option<String>,
    /// 仅 MLX，默认为 mixed，须与权重包一致
    #[arg(long, value_enum)]
    precision: Option<Precision>,
    /// 受信任的本地 ORT 库绝对路径。MLX 仅用 ORT CPU 准备参考
    #[arg(long)]
    ort: PathBuf,
    /// 本地库音色 ID，省略则使用上次选择
    #[arg(long, conflicts_with = "reference")]
    voice: Option<u64>,
    /// 临时参考音，不写库
    #[arg(long, requires = "authorized")]
    reference: Option<PathBuf>,
    #[arg(long, requires = "reference")]
    authorized: bool,
    #[arg(long, requires = "reference")]
    start_ms: Option<u32>,
}
impl Run {
    pub fn validate(&self, live: bool) -> Result<()> {
        match self.device.as_str() {
            "cpu" => ensure!(
                self.pack.is_none() && self.precision.is_none(),
                "--pack 和 --precision 仅供 MLX 使用"
            ),
            #[cfg(vm_cuda_bundle)]
            "cuda" => ensure!(!live, "CUDA 仅支持随包离线转换"),
            "mlx" => {
                ensure!(!live, "MLX 仅支持离线转换，禁止实时监听");
                ensure!(
                    cfg!(all(target_os = "macos", target_arch = "aarch64")),
                    "MLX 仅支持 Apple Silicon macOS，不自动降级"
                );
                ensure!(
                    self.pack.is_some() || self.cache_pack.is_some(),
                    "MLX 需要 --pack 或 --cache-pack 以及 --pack-sha256"
                );
            }
            _ => anyhow::bail!("不支持的设备，请显式选择 cpu 或 mlx，不自动降级"),
        }
        for pin in std::iter::once(&self.model.sha256).chain(&self.pack_sha256) {
            ensure!(
                pin.len() == 64
                    && pin
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "请提供 64 位小写十六进制 SHA-256"
            );
        }
        Ok(())
    }
    fn select(&self, lib: &mut Library) -> Result<()> {
        if let Some(id) = self.voice {
            lib.select(id)?;
        }
        if let Some(path) = &self.reference {
            lib.add(
                "CLI 临时参考",
                Recording::open(path)?.select(self.start_ms.unwrap_or(0), self.authorized)?,
                false,
            )?;
        }
        ensure!(
            lib.current()?.saved() || self.cache_pack.is_none(),
            "临时音色不允许持久化特征"
        );
        Ok(())
    }
    fn pack(&self) -> Result<Pack> {
        let path = self
            .pack
            .as_ref()
            .or(self.cache_pack.as_ref())
            .context("缺少权重包")?;
        Pack::snapshot(path, self.pack_sha256.as_deref().context("缺少权重包摘要")?)
    }
    fn cpu(&self, lib: &Library, live: bool) -> Result<(Backend, Preparation, bool)> {
        let bundle = self.model.load()?;
        let synthetic = bundle.manifest.synthetic;
        ensure!(!(synthetic && live), "合成夹具禁止开启麦克风");
        let cache = self.cache_pack.as_ref().map(|_| self.pack()).transpose()?;
        let (backend, preparation) =
            bundle.prepare_voice(&self.ort, &self.device, lib.current()?, cache.as_ref())?;
        Ok((backend, preparation, synthetic))
    }
    pub fn file(
        &self,
        lib: &mut Library,
        input: PathBuf,
        output: Option<PathBuf>,
        entered: Instant,
    ) -> Result<()> {
        if let Some(path) = &output {
            ensure!(
                !path.try_exists()? && !path.is_symlink(),
                "输出已存在，拒绝覆盖"
            );
        }
        let decode = Instant::now();
        let mut recording = Recording::open(&input)?;
        let samples = voice_audio::resample(&recording.decode_input()?, recording.rate(), 48000)?;
        ensure!(samples.len() * 441 / 960 > 0, "输入过短");
        let job = FileJob {
            samples: &samples,
            entered,
            output,
            decode_us: decode.elapsed().as_micros(),
            start: Instant::now(),
        };
        self.select(lib)?;
        match self.device.as_str() {
            "cpu" => {
                let (backend, preparation, synthetic) = self.cpu(lib, false)?;
                job.render(lib, backend, preparation, synthetic, "f32", None)
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            "mlx" => self.mlx(lib, job),
            #[cfg(vm_cuda_bundle)]
            "cuda" => bundle::cuda::render(self, lib, job),
            _ => anyhow::bail!("设备不可用，不自动降级"),
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn mlx_pack(&self, mixed: bool) -> Result<Pack> {
        use voice_pack::Dtype;
        let pack = self.pack()?;
        // Reject dual-precision and experimental packs even if all requested tensors exist.
        ensure!(
            pack.layout().len() == 1377
                && pack.layout().all(|(name, shape, dtype)| {
                    let half = mixed
                        && (name.starts_with("xlsr.") || name.starts_with("dit."))
                        && name.ends_with(".weight")
                        && shape.len() >= 2;
                    dtype == if half { Dtype::F16 } else { Dtype::F32 }
                }),
            "Tiny 权重包布局或精度不匹配"
        );
        Ok(pack)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn mlx(&self, lib: &mut Library, job: FileJob<'_>) -> Result<()> {
        use voice_backend_mlx::{Dit, Options, Tiny};
        use voice_engine::Encoder;
        fn timed<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, u128)> {
            let start = Instant::now();
            Ok((f()?, start.elapsed().as_micros()))
        }
        let mixed = matches!(self.precision.unwrap_or(Precision::Mixed), Precision::Mixed);
        let read_pack = || timed(|| self.mlx_pack(mixed));
        let read_graph = || timed(|| Encoder::inspect(&self.model.model, &self.model.sha256));
        let inspect = Instant::now();
        // Independent owned snapshots. Always join before binding either runtime,
        // even when one pin fails or the encrypted feature cache is enabled.
        #[cfg(vm_mlx_bundle)]
        let ((pack, pack_us), (encoder, graph_us)) = std::thread::scope(|scope| -> Result<_> {
            let graph = std::thread::Builder::new().spawn_scoped(scope, read_graph)?;
            let pack = read_pack();
            let encoder = graph
                .join()
                .map_err(|_| anyhow::anyhow!("准备图校验线程异常"))?;
            Ok((pack?, encoder?))
        })?;
        #[cfg(not(vm_mlx_bundle))]
        let ((pack, pack_us), (encoder, graph_us)) = (read_pack()?, read_graph()?);
        let inspect_us = inspect.elapsed().as_micros();
        #[cfg(vm_mlx_bundle)]
        let bind_us = {
            let bind = Instant::now();
            bundle::bind_runtime(&self.ort, &self.model.model)?;
            Some(bind.elapsed().as_micros())
        };
        #[cfg(not(vm_mlx_bundle))]
        let bind_us = None;
        let reference = Instant::now();
        #[cfg(vm_mlx_bundle)]
        let prepare = Encoder::prepare_mlx_bundle;
        #[cfg(not(vm_mlx_bundle))]
        let prepare = Encoder::prepare;
        let (encoded, preparation) = prepare(
            encoder,
            &self.ort,
            lib.current()?,
            self.cache_pack.as_ref().map(|_| &pack),
        )?;
        let reference_us = reference.elapsed().as_micros();
        let load = Instant::now();
        let backend = Tiny::load(
            pack,
            encoded.prepared_voice(),
            Options {
                mixed,
                compiled: true,
                dit: Dit::for_precision(mixed),
            },
        )
        .context("MLX Metal 初始化失败")?;
        let load_us = load.elapsed().as_micros();
        drop(encoded);
        job.render(
            lib,
            backend,
            preparation,
            false,
            if mixed { "mixed" } else { "f32" },
            Some(MlxStartup {
                pack_us,
                graph_us,
                inspect_us,
                bind_us,
                reference_us,
                load_us,
            }),
        )
    }
    #[cfg(feature = "devices")]
    pub fn live(
        &self,
        lib: &mut Library,
        mic: String,
        phones: String,
        test_port: Option<String>,
    ) -> Result<()> {
        use voice_audio::devices::{Live, monitor};
        self.select(lib)?;
        let (backend, _, _) = self.cpu(lib, true)?;
        let stop = lib.begin();
        let mut session = Session::prepare(backend, stop.clone());
        session.start_live(false)?;
        let cancel = stop.clone();
        std::thread::spawn(move || {
            let _ = std::io::stdin().read_line(&mut String::new());
            cancel.cancel();
        });
        if test_port.is_some() {
            eprintln!("诊断模式 · 将向虚拟设备发送模型输出，尚未通过会议验收。");
        } else {
            eprintln!("仅耳机监听。");
        }
        eprintln!("按回车停止采集、静音并退出。");
        let (volume, level) = lib.current()?.levels();
        let missing = monitor(
            Live {
                mic: &mic,
                phones: &phones,
                volume,
                meter: Default::default(),
                port: test_port.as_deref().map(|p| (p, level)),
                stop,
            },
            |x| session.push(x),
        )?;
        session.cancel();
        println!("{}", json!({"stopped":true,"underrun_frames":missing}));
        Ok(())
    }
}

struct MlxStartup {
    pack_us: u128,
    graph_us: u128,
    inspect_us: u128,
    bind_us: Option<u128>,
    reference_us: u128,
    load_us: u128,
}
struct FileJob<'a> {
    entered: Instant,
    samples: &'a [f32],
    output: Option<PathBuf>,
    decode_us: u128,
    start: Instant,
}
fn percentiles(v: &mut [u64]) -> Value {
    v.sort_unstable();
    let p = |pct: usize| {
        v.get((v.len() * pct).div_ceil(100).saturating_sub(1))
            .copied()
    };
    json!({"count":v.len(),"p50":p(50),"p95":p(95),"p99":p(99),"max":v.last()})
}
impl FileJob<'_> {
    fn render<D: Decoder>(
        self,
        lib: &mut Library,
        backend: D,
        preparation: Preparation,
        synthetic: bool,
        precision: &str,
        mlx: Option<MlxStartup>,
    ) -> Result<()> {
        let provider = backend.caps().provider;
        let mut session = Session::prepare(backend, lib.begin());
        let prepare_us = self.start.elapsed().as_micros();
        let start = Instant::now();
        let mut pcm = Zeroizing::new(Vec::with_capacity(self.samples.len() * 441 / 960));
        let (chunks, tail) = self.samples.as_chunks::<FRAME>();
        for chunk in chunks {
            pcm.extend_from_slice(&session.push(chunk)?);
        }
        let pushed = session.inference_us.len();
        let before = pcm.len();
        let drain = Instant::now();
        let rest = Zeroizing::new(session.drain(tail)?);
        pcm.extend_from_slice(&rest);
        let drain_us = drain.elapsed().as_micros();
        let render = start.elapsed();
        ensure!(pcm.len() == self.samples.len() * 441 / 960, "输出长度异常");
        if let Some(path) = self.output {
            write_output(&path, 22050, &pcm)?;
        }
        let cache_hit = preparation.cache_hit;
        let encoder_us = preparation.encoder_us;
        let mlx_load_us = mlx.as_ref().map(|m| m.load_us);
        let mut startup = mlx.map(|m| {
            json!({
                "main_to_prepare": self.start.duration_since(self.entered).as_micros(),
                "inspect": m.inspect_us, "pack": m.pack_us, "graph": m.graph_us,
                "bind": m.bind_us, "reference": m.reference_us,
                "ort_session": preparation.session_us, "ort_run": preparation.run_us,
            })
        });
        preparation.commit(lib)?;
        if let Some(hit) = cache_hit {
            eprintln!("feature_cache_hit={hit}");
        }
        let cold = session.inference_us.first().copied();
        let mut joined: Vec<_> = session
            .inference_us
            .iter()
            .zip(&session.sola_us)
            .map(|(a, b)| a + b)
            .collect();
        let first_joined = joined.first().copied();
        let drain_blocks = joined.len() - pushed;
        let steady = percentiles(&mut session.inference_us[pushed.min(1)..pushed]);
        let steady_joined = percentiles(&mut joined[pushed.min(1)..pushed]);
        let stages = (!session.stage_us[0].is_empty()).then(|| {
            let [xlsr, regulator, dit, hift] = session.stage_us.each_mut().map(|v| percentiles(v));
            json!({"xlsr":xlsr,"regulator":regulator,"dit":dit,"hift":hift})
        });
        if let Some(times) = &mut startup {
            times["main_to_metrics"] = json!(self.entered.elapsed().as_micros());
        }
        println!(
            "{}",
            json!({
                "startup_us":startup,
                "schema":voice_engine::METRICS_SCHEMA, "profile":"120/60/10/0.7", "synthetic":synthetic,
                "provider":provider, "precision":precision, "stage_us":stages,
                "reference_provider":if cache_hit == Some(true) {"encrypted_cache"} else {"CPUExecutionProvider"},
                "feature_cache_hit":cache_hit, "ort_encoder_us":encoder_us, "mlx_load_us":mlx_load_us,
                "rate":22050, "samples":pcm.len(), "tail_samples":pcm.len()-before, "input_48k":self.samples.len(),
                "prepare_us":prepare_us, "decode_resample_us":self.decode_us, "first_graph_us":cold,
                "first_with_sola_us":first_joined, "steady_block_us":steady, "steady_with_sola_us":steady_joined,
                "drain_us":drain_us, "drain_blocks":drain_blocks, "render_us":render.as_micros(),
                "block_us":percentiles(&mut session.inference_us), "sola_us":percentiles(&mut session.sola_us),
                "block_with_sola_us":percentiles(&mut joined), "render_rtf":render.as_secs_f64()*48000./self.samples.len() as f64,
                "kernel_launches":null, "autotune_us":null, "thermal_state":null, "background_load":null,
                "downgrades":0, "peak_memory":null, "listening_review":null
            })
        );
        Ok(())
    }
}
