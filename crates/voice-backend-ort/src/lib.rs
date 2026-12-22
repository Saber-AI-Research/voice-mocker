//! Local, pinned, self-contained ORT graphs. No model or provider downloads.
mod stages;
use anyhow::{Context, Result, ensure};
use ort::environment::Environment;
use ort::{session::Session, value::TensorRef};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use stages::Stages;
use std::{fs::File, io::Read, path::Path, sync::Arc, time::Instant};
use voice_core::{Clip, FeatureCache, Library, Voice};
use voice_dsp::CROP;
use voice_infer::{BlockInput, BlockStats, Budget, Caps, HISTORY, Noise, Profile};
use voice_pack::Pack;
use zeroize::Zeroizing;

#[derive(Serialize, Deserialize)]
pub struct Manifest {
    schema: String,
    version: String,
    pub synthetic: bool,
    prepare_sha256: String,
    #[serde(flatten)]
    graphs: GraphPins,
}
#[derive(Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum GraphPins {
    Legacy {
        block_sha256: String,
    },
    Staged {
        xlsr_sha256: String,
        regulator_sha256: String,
        dit_sha256: String,
        hift_sha256: String,
    },
}
enum Graphs<T> {
    Legacy(T),
    Staged(Box<[T; 4]>),
}
pub struct Bundle {
    pub manifest: Manifest,
    encoder: Encoder,
    block: Graphs<Vec<u8>>,
}
pub struct Encoder {
    prepare: Vec<u8>,
    legacy: bool,
    identity: [u8; 32],
}
fn read(dir: &Path, file: &str, limit: u64, expected: &str) -> Result<Vec<u8>> {
    let path = dir.join(file);
    ensure!(
        path.symlink_metadata()
            .with_context(|| format!("缺少 {file}"))?
            .is_file(),
        "需要常规文件 {file}"
    );
    let file_handle = File::open(path)?;
    ensure!(file_handle.metadata()?.len() <= limit, "文件过大 {file}");
    let mut bytes = vec![];
    file_handle.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit && voice_pack::sha256_hex(&bytes) == expected,
        "{file} SHA-256 不匹配"
    );
    Ok(bytes)
}
fn read_model(dir: &Path, pin: &str) -> Result<(Manifest, Encoder)> {
    let bytes = read(dir, "manifest.json", 8192, pin)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    let legacy = match (&*manifest.schema, &*manifest.version, &manifest.graphs) {
        ("vm-ort/1", "tiny-120-60-10-07-f32-v1", GraphPins::Legacy { .. }) => true,
        (
            "vm-ort/2",
            "tiny-120-60-10-07-f32-v2",
            GraphPins::Staged {
                xlsr_sha256,
                regulator_sha256,
                dit_sha256,
                hift_sha256,
            },
        ) if !manifest.synthetic => {
            for pin in [xlsr_sha256, regulator_sha256, dit_sha256, hift_sha256] {
                ensure!(
                    pin.len() == 64 && pin.bytes().all(|b| b.is_ascii_hexdigit()),
                    "生成图摘要格式错误"
                );
            }
            false
        }
        _ => anyhow::bail!("模型包版本不兼容"),
    };
    let prepare = read(dir, "prepare.onnx", 1_000_000_000, &manifest.prepare_sha256)?;
    Ok((
        manifest,
        Encoder {
            prepare,
            legacy,
            identity: Sha256::digest(&bytes).into(),
        },
    ))
}
/// ort permits a single environment per process for its whole lifetime: a second `build()` fails
/// even after the first environment was dropped. Keep the one environment alive and hand out
/// clones so a second session (stop then start, or switching voice) can prepare again.
fn environment(runtime: &Path) -> Result<Environment> {
    static SHARED: std::sync::Mutex<Option<(std::path::PathBuf, Environment)>> =
        std::sync::Mutex::new(None);
    ensure!(
        runtime.is_absolute() && runtime.is_file(),
        "请指定受信任的本地 ORT 动态库绝对路径"
    );
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((loaded, env)) = shared.as_ref() {
        // The dynamic library cannot be swapped once loaded into the process.
        ensure!(
            loaded == runtime,
            "本进程已加载另一路径的 ORT 动态库，请重启应用后再切换"
        );
        return Ok(env.clone());
    }
    let env = ort::init_from(runtime)?.with_telemetry(false).build()?;
    *shared = Some((runtime.to_path_buf(), env.clone()));
    Ok(env)
}
fn session(env: &Environment, bytes: Vec<u8>) -> Result<Session> {
    session_with_threads(env, bytes, 1)
}
fn session_with_threads(env: &Environment, bytes: Vec<u8>, threads: usize) -> Result<Session> {
    let mut builder = Session::builder(env)?
        .with_intra_threads(threads)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(builder.commit_from_memory(&bytes)?)
}
impl Bundle {
    pub fn inspect(dir: &Path, pin: &str) -> Result<Self> {
        let (manifest, encoder) = read_model(dir, pin)?;
        let graph = |file, pin: &String| read(dir, file, 1_000_000_000, pin);
        let block = match &manifest.graphs {
            GraphPins::Legacy { block_sha256 } => {
                Graphs::Legacy(graph("block.onnx", block_sha256)?)
            }
            GraphPins::Staged {
                xlsr_sha256,
                regulator_sha256,
                dit_sha256,
                hift_sha256,
            } => Graphs::Staged(Box::new([
                graph("xlsr.onnx", xlsr_sha256)?,
                graph("regulator.onnx", regulator_sha256)?,
                graph("dit.onnx", dit_sha256)?,
                graph("hift.onnx", hift_sha256)?,
            ])),
        };
        Ok(Self {
            manifest,
            encoder,
            block,
        })
    }
    /// Only load explicitly supplied, trusted local CPU ORT binaries. No provider fallback.
    pub fn prepare(self, runtime: &Path, device: &str, clip: &Clip) -> Result<Backend> {
        self.prepare_inner(runtime, device, clip, None)
            .map(|(backend, _)| backend)
    }
    /// Opt-in for saved voices only. The ONNX pins and independently pinned production
    /// pack must both match. A changed binding regenerates, never reuses, old data.
    pub fn prepare_cached(
        self,
        runtime: &Path,
        device: &str,
        lib: &mut Library,
        pack: &Path,
        pin: &str,
    ) -> Result<Backend> {
        let pack = Pack::snapshot(pack, pin)?;
        let (backend, preparation) =
            self.prepare_voice(runtime, device, lib.current()?, Some(&pack))?;
        preparation.commit(lib)?;
        Ok(backend)
    }
    pub fn prepare_voice(
        self,
        runtime: &Path,
        device: &str,
        voice: &Voice,
        cache: Option<&Pack>,
    ) -> Result<(Backend, Preparation)> {
        ensure!(
            cache.is_none() || !self.manifest.synthetic,
            "合成夹具禁止缓存"
        );
        self.prepare_inner(
            runtime,
            device,
            &voice.clip(),
            cache.map(|p| (voice, p.digest())),
        )
    }
    fn prepare_inner(
        self,
        runtime: &Path,
        device: &str,
        clip: &Clip,
        cache: Option<(&Voice, [u8; 32])>,
    ) -> Result<(Backend, Preparation)> {
        ensure!(device == "cpu", "ORT 仅接受显式 cpu，不自动降级");
        let env = environment(runtime)?;
        let (encoded, preparation) = self.encoder.encode(&env, clip, cache, 1)?;
        let block = match self.block {
            Graphs::Legacy(bytes) => Graphs::Legacy(session(&env, bytes)?),
            Graphs::Staged(bytes) => {
                let [x, r, d, h] = *bytes;
                Graphs::Staged(Box::new([
                    session(&env, x)?,
                    session(&env, r)?,
                    session(&env, d)?,
                    session(&env, h)?,
                ]))
            }
        };
        Ok((
            Backend {
                cache_hit: preparation.cache_hit == Some(true),
                block,
                features: encoded.0,
                noise: Noise::default(),
                normalized: Zeroizing::new(vec![0.; HISTORY]),
            },
            preparation,
        ))
    }
}
/// Private features remain in memory until the caller finishes rendering successfully.
pub struct Preparation {
    pub cache_hit: Option<bool>,
    pub encoder_us: Option<u64>,
    /// Subsets of encoder_us. Both are absent on a feature cache hit.
    pub session_us: Option<u64>,
    pub run_us: Option<u64>,
    pending: Option<(Arc<Clip>, FeatureCache)>,
}
impl Preparation {
    pub fn commit(self, lib: &mut Library) -> Result<()> {
        if let Some((clip, features)) = self.pending {
            ensure!(Arc::ptr_eq(&clip, &lib.current()?.clip()), "缓存目标已更换");
            lib.cache_features(features)?;
        }
        Ok(())
    }
}
pub struct Encoded(Zeroizing<Vec<f32>>);
impl Encoded {
    pub fn prepared_voice(&self) -> voice_infer::PreparedVoice<'_> {
        split_features(&self.0)
    }
}
fn split_features(features: &[f32]) -> voice_infer::PreparedVoice<'_> {
    let (style, rest) = features.split_at(192);
    let (mel, prompt) = rest.split_at(80 * 430);
    voice_infer::PreparedVoice { style, mel, prompt }
}
impl Encoder {
    /// Verify the complete manifest binding but read only the reference graph.
    pub fn inspect(dir: &Path, pin: &str) -> Result<Self> {
        let (_, encoder) = read_model(dir, pin)?;
        ensure!(!encoder.legacy, "需要真实 vm-ort/2 准备图");
        Ok(encoder)
    }
    pub fn prepare(
        self,
        runtime: &Path,
        voice: &Voice,
        cache: Option<&Pack>,
    ) -> Result<(Encoded, Preparation)> {
        self.encode(
            &environment(runtime)?,
            &voice.clip(),
            cache.map(|p| (voice, p.digest())),
            1,
        )
    }
    /// Only for the pinned Apple Silicon offline bundle. The two-thread session
    /// is local to a miss and drops before MLX starts. Higher counts changed
    /// FP32 feature bytes on the reference fixture with the bundled ORT.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn prepare_mlx_bundle(
        self,
        runtime: &Path,
        voice: &Voice,
        cache: Option<&Pack>,
    ) -> Result<(Encoded, Preparation)> {
        self.encode(
            &environment(runtime)?,
            &voice.clip(),
            cache.map(|p| (voice, p.digest())),
            2,
        )
    }
    fn encode(
        self,
        env: &Environment,
        clip: &Clip,
        cache: Option<(&Voice, [u8; 32])>,
        threads: usize,
    ) -> Result<(Encoded, Preparation)> {
        ensure!(cache.is_none_or(|(v, _)| v.saved()), "仅已保存音色可缓存");
        let mel_name = if self.legacy { "mel" } else { "ref_mel" };
        let reference = voice_audio::resample(clip.samples(), clip.rate(), 16000)?;
        // Cache keys include every ONNX graph, layout, exact clip and (if used) vmpack.
        let mut key = Sha256::new();
        key.update(self.identity);
        key.update(b"f32le/style:1x192/mel:1x80x430/prompt:1x430x384");
        for x in reference.iter() {
            key.update(x.to_le_bytes());
        }
        if let Some((_, pack)) = &cache {
            key.update(pack);
        }
        let binding: [u8; 32] = key.clone().finalize().into();
        let cached = if let Some((voice, _)) = &cache {
            voice.features().filter(|c| c.binding == binding)
        } else {
            None
        };
        let mut preparation = Preparation {
            cache_hit: cache.map(|_| cached.is_some()),
            encoder_us: None,
            session_us: None,
            run_us: None,
            pending: None,
        };
        let features = if let Some(c) = cached {
            reload(key, &c.data, c.digest)?
        } else {
            let start = Instant::now();
            let mut graph = session_with_threads(env, self.prepare, threads)?;
            preparation.session_us = Some(start.elapsed().as_micros() as u64);
            let input = TensorRef::from_array_view(([1, 80000], reference.as_slice()))?;
            let run = Instant::now();
            let outputs = graph.run(ort::inputs!["reference"=>input])?;
            preparation.run_us = Some(run.elapsed().as_micros() as u64);
            let mut packed = Zeroizing::new(Vec::with_capacity(FEATURES * 4));
            for (name, dims) in [
                ("style", &[1, 192][..]),
                (mel_name, &[1, 80, 430]),
                ("prompt", &[1, 430, 384]),
            ] {
                let (shape, data) = outputs
                    .get(name)
                    .context("缺少音色特征")?
                    .try_extract_tensor::<f32>()?;
                ensure!(
                    &shape[..] == dims && data.iter().all(|x| x.is_finite()),
                    "音色特征形状或数值无效"
                );
                for x in data {
                    packed.extend_from_slice(&x.to_le_bytes());
                }
            }
            let digest = key.clone().chain_update(&*packed).finalize().into();
            let features = reload(key, &packed, digest)?;
            preparation.encoder_us = Some(start.elapsed().as_micros() as u64);
            if let Some((voice, _)) = cache {
                preparation.pending = Some((
                    voice.clip(),
                    FeatureCache {
                        binding,
                        digest,
                        data: std::mem::take(&mut *packed),
                    },
                ));
            }
            features
        };
        Ok((Encoded(features), preparation))
    }
}
const FEATURES: usize = 192 + 80 * 430 + 430 * 384;
fn reload(binding: Sha256, bytes: &[u8], expected: [u8; 32]) -> Result<Zeroizing<Vec<f32>>> {
    ensure!(
        bytes.len() == FEATURES * 4 && binding.chain_update(bytes).finalize()[..] == expected,
        "特征缓存校验失败"
    );
    let values = Zeroizing::new(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|s| f32::from_le_bytes(*s))
            .collect::<Vec<_>>(),
    );
    ensure!(values.iter().all(|v| v.is_finite()), "非有限特征");
    Ok(values)
}
pub struct Backend {
    pub cache_hit: bool,
    block: Graphs<Session>,
    features: Zeroizing<Vec<f32>>,
    noise: Noise,
    normalized: Zeroizing<Vec<f32>>,
}
impl Backend {
    /// Bind a device backend without serializing or persisting private features.
    pub fn prepared_voice(&self) -> Result<voice_infer::PreparedVoice<'_>> {
        ensure!(
            matches!(self.block, Graphs::Staged(_)),
            "需要 vm-ort/2 音色特征"
        );
        Ok(split_features(&self.features))
    }
}
impl voice_infer::Backend for Backend {
    fn caps(&self) -> Caps {
        Caps {
            provider: "CPUExecutionProvider",
            realtime: false,
            profile: Profile::P120_60,
            adaptive_steps: matches!(self.block, Graphs::Staged(_)),
        }
    }
    fn reset(&mut self) {
        self.normalized.fill(0.);
    }
    fn block(
        &mut self,
        input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats> {
        ensure!(input.history.len() == HISTORY, "上下文长度错误");
        let normalized = &mut self.normalized;
        voice_dsp::frontend::normalize_xlsr(input.history, normalized);
        self.noise.fill(input.seed, input.index);
        let block = match &mut self.block {
            Graphs::Staged(graphs) => {
                let (crop, stats) = Stages(graphs).run(
                    &self.features,
                    normalized,
                    stages::Draws {
                        noise: &self.noise.cfm,
                        phase: &self.noise.phase,
                        excitation: &self.noise.excitation,
                    },
                    budget.steps,
                    |_, _| Ok(()),
                )?;
                *out = crop;
                return Ok(stats);
            }
            Graphs::Legacy(block) => block,
        };
        ensure!(budget.steps == 10, "旧图固定 10 步");
        let (style, rest) = self.features.split_at(192);
        let (mel, prompt) = rest.split_at(80 * 430);
        let outputs = block.run(ort::inputs![
            "history"=>TensorRef::from_array_view(([1,HISTORY],normalized.as_slice()))?,
            "style"=>TensorRef::from_array_view(([1,192],style))?,
            "mel"=>TensorRef::from_array_view(([1,80,430],mel))?,
            "prompt"=>TensorRef::from_array_view(([1,430,384],prompt))?,
            "noise"=>TensorRef::from_array_view(([1,80,63],&*self.noise.cfm))?
        ])?;
        let (shape, pcm) = outputs
            .get("crop")
            .context("模型缺少 crop")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            shape[..] == [1, CROP as i64] && pcm.iter().all(|x| x.is_finite()),
            "模型输出形状或数值无效"
        );
        out.copy_from_slice(pcm);
        Ok(BlockStats::default())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_binding() {
        let mut data = vec![0; FEATURES * 4];
        let digest = Sha256::digest(&data).into();
        assert!(reload(Sha256::new(), &data, digest).is_ok());
        assert!(reload(Sha256::new().chain_update(b"different"), &data, digest).is_err());
        data[42] = 1;
        assert!(reload(Sha256::new(), &data, digest).is_err());
    }
}
