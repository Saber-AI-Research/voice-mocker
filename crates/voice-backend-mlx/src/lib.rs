//! Seed-VC Tiny P120/60 on Apple Silicon. The MLX compile cache and arrays
//! remain on the owning thread. Session only exchanges host inputs and a crop.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod model;
mod projection;
mod weights;
use anyhow::{Context, Result, ensure};
pub use mlx_rs::metal::set_metallib_path;

/// Read only after a headless session has joined its worker. The MLX peak
/// is process-wide, so reset it for the next run in the same diagnostic.
pub fn diagnostic_memory_bytes() -> Result<(usize, usize, usize)> {
    use mlx_rs::memory;
    let values = (
        memory::peak_memory()?,
        memory::active_memory()?,
        memory::cache_memory()?,
    );
    memory::reset_peak_memory()?;
    Ok(values)
}

use mlx_rs::{Array, Device, DeviceType, error::Exception, transforms::compile::compile};
use model::Model;
use std::{
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread::{self, JoinHandle},
};
use voice_dsp::{CROP, frontend::normalize_xlsr};
use voice_infer::{
    Backend, BlockInput, BlockStats, Budget, Caps, HISTORY, Noise, PreparedVoice, Profile,
    RealtimeTier,
};
use voice_pack::Pack;
use zeroize::{Zeroize, Zeroizing};

/// Packed also changes the mixed XLS-R projection layout. Rounded variants
/// widen the mixed matrices at load time, without recovering any lost bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dit {
    #[default]
    /// Original 32-row Metal tiles. Also used for FP32 controls.
    Baseline,
    /// 16-row DiT projections with full QKV output at every layer.
    Tiles,
    /// Tiles plus a final projection that only emits the 63 used queries.
    Compact,
    /// Compact with SIMD-ordered weight tiles in both transformer stacks.
    Packed,
    Rounded,
    Original,
    EdgeRounded,
    Edge,
    StableRounded,
    Stable,
    Layout,
}

impl Dit {
    pub fn for_precision(mixed: bool) -> Self {
        if mixed { Self::Packed } else { Self::Baseline }
    }
}

/// Precision must match the independently pinned pack. Offline uses 10 steps;
/// real-time tiers may explicitly select 2, 4, 6, 8, or 10 steps.
#[derive(Clone, Copy)]
pub struct Options {
    pub mixed: bool,
    pub compiled: bool,
    pub dit: Dit,
}
type Graph = Box<dyn FnMut(&[Array]) -> Result<Vec<Array>, Exception>>;
#[derive(Clone, Copy)]
enum Part {
    Features,
    Decoder {
        steps: u8,
        first: u8,
        end: u8,
    },
    #[cfg(feature = "parity")]
    Whole,
    #[cfg(feature = "parity")]
    Trace,
}
fn graph(slots: weights::Slots, compiled: bool, part: Part) -> Graph {
    let f = move |args: &[Array]| -> Result<Vec<Array>, Exception> {
        let model = Model {
            slots: &slots,
            inputs: args,
        };
        if matches!(part, Part::Features) {
            let x = model.xlsr(&args[args.len() - 1])?;
            return Ok(vec![model.conditioning(&model.regulator(&x)?)?]);
        }
        let input = &args[args.len() - 4..];
        match part {
            Part::Features => unreachable!(),
            Part::Decoder { steps, first, end } => {
                let mel = model.dit_segment(&input[0], &input[1], steps, first, end)?;
                if end != steps {
                    return Ok(vec![mel]);
                }
                Ok(vec![model.hift(&mel, &input[2], &input[3])?[3].clone()])
            }
            #[cfg(feature = "parity")]
            Part::Whole | Part::Trace => {
                let x = model.xlsr(&input[0])?;
                let reg = model.regulator(&x)?;
                let mut taps = if matches!(part, Part::Trace) {
                    vec![input[0].clone(), x, reg.clone()]
                } else {
                    vec![]
                };
                let steps = 10;
                let trace = !taps.is_empty();
                let mel = model.dit_steps(&reg, &input[1], steps, trace.then_some(&mut taps))?;
                let wave = model.hift(&mel, &input[2], &input[3])?;
                if trace {
                    taps.push(mel);
                    taps.extend(wave);
                } else {
                    taps.push(wave[3].clone());
                }
                Ok(taps)
            }
        }
    };
    if compiled {
        Box::new(compile(f, false))
    } else {
        Box::new(f)
    }
}

fn copy_voice(v: PreparedVoice<'_>) -> Result<Zeroizing<[Vec<f32>; 3]>> {
    ensure!(
        v.style.len() == 192
            && v.mel.len() == 80 * 430
            && v.prompt.len() == 430 * 384
            && v.style
                .iter()
                .chain(v.mel)
                .chain(v.prompt)
                .all(|x| x.is_finite()),
        "invalid prepared voice"
    );
    Ok(Zeroizing::new([
        v.style.to_vec(),
        v.mel.to_vec(),
        v.prompt.to_vec(),
    ]))
}
fn validate(history: &[f32]) -> Result<()> {
    ensure!(
        history.len() == HISTORY && history.iter().all(|x| x.is_finite()),
        "invalid history"
    );
    Ok(())
}
struct Runner {
    args: Vec<Array>,
    features: Graph,
    decoders: Vec<(u8, Vec<Graph>)>,
    #[cfg(feature = "parity")]
    run: Graph,
    #[cfg(feature = "parity")]
    trace: Graph,
    #[cfg(feature = "parity")]
    slots: weights::Slots,
}
impl Runner {
    fn load(
        pack: &Pack,
        v: &[Vec<f32>; 3],
        options: Options,
        tier: Option<RealtimeTier>,
    ) -> Result<Self> {
        for device in [
            Device::try_default()?,
            mlx_rs::Stream::thread_local_or_default().device()?,
        ] {
            ensure!(
                matches!(device.get_type()?, DeviceType::Gpu) && device.get_index()? == 0,
                "MLX requires Metal GPU 0 (device and stream)"
            );
        }
        ensure!(
            options.mixed || options.dit == Dit::Baseline,
            "unexpected FP32 variant"
        );
        let grids = tier.map_or(&[2, 4, 6, 8, 10][..], RealtimeTier::warmup_steps);
        let (slots, args) = weights::load(pack, options, v, grids)?;
        let decoders = grids
            .iter()
            .map(|&steps| {
                let width = if tier.is_some() { 4 } else { steps };
                let stages = (0..steps)
                    .step_by(usize::from(width))
                    .map(|first| {
                        graph(
                            slots.clone(),
                            options.compiled,
                            Part::Decoder {
                                steps,
                                first,
                                end: (first + width).min(steps),
                            },
                        )
                    })
                    .collect();
                (steps, stages)
            })
            .collect();
        Ok(Self {
            args,
            features: graph(slots.clone(), options.compiled, Part::Features),
            decoders,
            #[cfg(feature = "parity")]
            run: graph(slots.clone(), options.compiled, Part::Whole),
            #[cfg(feature = "parity")]
            trace: graph(slots.clone(), options.compiled, Part::Trace),
            #[cfg(feature = "parity")]
            slots,
        })
    }
    fn noise_inputs(&mut self, noise: &Noise) {
        self.args.extend([
            Array::from_slice(&noise.cfm, &[1, 80, 63]),
            Array::from_slice(&noise.phase, &[9]),
            Array::from_slice(&noise.excitation, &[9, 16128]),
        ]);
    }
    // Only overlap independent work from this block. No speculative draws
    // for the next block and no MLX arrays crossing threads.
    fn session(&mut self, b: &mut Buffers) -> Result<()> {
        self.args
            .push(Array::from_slice(&b.normalized, &[1, HISTORY as i32, 1]));
        let conditioning = (self.features)(&self.args);
        self.args.pop();
        let conditioning = conditioning?.pop().context("missing conditioning")?;
        mlx_rs::transforms::async_eval([&conditioning])?;
        b.noise.fill(b.seed, b.index);
        self.args.push(conditioning);
        self.noise_inputs(&b.noise);
        let decoder = self
            .decoders
            .iter_mut()
            .find_map(|(s, g)| (*s == b.steps).then_some(g))
            .with_context(|| format!("unsupported MLX step count: {}", b.steps))?;
        let base = self.args.len() - 4;
        let stage_count = decoder.len();
        let result = (|| -> Result<()> {
            for (i, stage) in decoder.iter_mut().enumerate() {
                let y = stage(&self.args)?.pop().context("missing decoder output")?;
                if i + 1 == stage_count {
                    return Self::read(&y, &mut b.out);
                }
                // Finish at most four Euler steps before constructing the next
                // lazy graph. Do not read the 80x63 carry back to host memory.
                y.eval()?;
                self.args[base + 1] = y;
            }
            anyhow::bail!("missing MLX decoder")
        })();
        self.args.truncate(base);
        result
    }
    #[cfg(feature = "parity")]
    fn inputs(&mut self, normalized: &[f32], noise: &Noise) {
        self.args
            .push(Array::from_slice(normalized, &[1, HISTORY as i32, 1]));
        self.noise_inputs(noise);
    }
    #[cfg(feature = "parity")]
    fn submit(&mut self, normalized: &[f32], noise: &Noise) -> Result<Array> {
        self.inputs(normalized, noise);
        let y = (self.run)(&self.args);
        self.args.truncate(self.args.len() - 4);
        y?.pop().context("MLX returned no crop")
    }
    fn read(y: &Array, out: &mut [f32; CROP]) -> Result<()> {
        // try_as_slice evaluates the entire lazy graph and waits for Metal.
        let samples = y.try_as_slice::<f32>()?;
        ensure!(
            samples.len() == CROP && samples.iter().all(|s| s.is_finite()),
            "invalid MLX crop"
        );
        out.copy_from_slice(samples);
        Ok(())
    }
}

struct Buffers {
    normalized: Box<[f32]>,
    seed: u64,
    index: u64,
    steps: u8,
    noise: Noise,
    out: [f32; CROP],
}
impl Drop for Buffers {
    fn drop(&mut self) {
        self.normalized.zeroize();
        self.out.zeroize();
    }
}
// MLX's buffer cache is process-wide. The desktop reserves a single GPU
// session before loading a pack and releases it after the worker joins.
struct CacheBudget(usize);
impl CacheBudget {
    fn enter() -> Result<Self> {
        const LIMIT: usize = 128 * 1024 * 1024;
        let previous = mlx_rs::memory::set_cache_limit(LIMIT)?;
        let budget = Self(previous);
        if previous < LIMIT {
            mlx_rs::memory::set_cache_limit(previous)?;
        }
        Ok(budget)
    }
}
impl Drop for CacheBudget {
    fn drop(&mut self) {
        let _ = mlx_rs::memory::clear_cache();
        let _ = mlx_rs::memory::set_cache_limit(self.0);
    }
}

pub struct Tiny {
    tier: Option<RealtimeTier>,
    tx: Option<SyncSender<Box<Buffers>>>,
    rx: Receiver<Result<Box<Buffers>>>,
    worker: Option<JoinHandle<()>>,
    buffers: Option<Box<Buffers>>,
}
impl Tiny {
    pub fn load(pack: Pack, voice: PreparedVoice<'_>, options: Options) -> Result<Self> {
        Self::load_inner(pack, voice, options, None)
    }
    pub fn load_live(
        pack: Pack,
        voice: PreparedVoice<'_>,
        options: Options,
        tier: RealtimeTier,
    ) -> Result<Self> {
        Self::load_inner(pack, voice, options, Some(tier))
    }
    fn load_inner(
        pack: Pack,
        voice: PreparedVoice<'_>,
        options: Options,
        tier: Option<RealtimeTier>,
    ) -> Result<Self> {
        let voice = copy_voice(voice)?;
        let (tx, requests) = sync_channel::<Box<Buffers>>(1);
        let (replies, rx) = sync_channel(1);
        let (ready, status) = sync_channel(1);
        let worker = thread::Builder::new()
            .name("voice-mlx".into())
            .spawn(move || {
                let _budget = match tier.map(|_| CacheBudget::enter()).transpose() {
                    Ok(b) => b,
                    Err(err) => {
                        let _ = ready.send(Err(err));
                        return;
                    }
                };
                let mut runner = match objc2::rc::autoreleasepool(|_| {
                    Runner::load(&pack, &voice, options, tier)
                }) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                drop((pack, voice));
                if ready.send(Ok(())).is_err() {
                    return;
                }
                for mut b in requests {
                    let result = objc2::rc::autoreleasepool(|_| runner.session(&mut b));
                    if replies.send(result.map(|()| b)).is_err() {
                        break;
                    }
                }
            })?;
        if let Err(err) = status
            .recv()
            .context("MLX initialization thread stopped")
            .and_then(|r| r)
        {
            // Wait for process-wide cache settings to be restored before retrying.
            let _ = worker.join();
            return Err(err);
        }
        let buffers = Box::new(Buffers {
            normalized: vec![0.; HISTORY].into(),
            seed: 0,
            index: 0,
            steps: 10,
            noise: Noise::default(),
            out: [0.; CROP],
        });
        Ok(Self {
            tier,
            tx: Some(tx),
            rx,
            worker: Some(worker),
            buffers: Some(buffers),
        })
    }
}
impl Drop for Tiny {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl Backend for Tiny {
    fn caps(&self) -> Caps {
        Caps {
            provider: "MLX Metal",
            profile: Profile::P120_60,
            adaptive_steps: self.tier.is_none_or(RealtimeTier::adaptive),
            realtime: true,
        }
    }
    fn supports_tier(&self, tier: RealtimeTier) -> bool {
        self.tier.is_none_or(|prepared| prepared == tier)
    }
    fn block(
        &mut self,
        input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats> {
        ensure!(
            self.tier
                .is_none_or(|t| t.warmup_steps().contains(&budget.steps))
                && matches!(budget.steps, 2 | 4 | 6 | 8 | 10),
            "MLX has not prepared the requested step count"
        );
        validate(input.history)?;
        let mut b = self.buffers.take().context("MLX worker unavailable")?;
        normalize_xlsr(input.history, &mut b.normalized);
        b.seed = input.seed;
        b.index = input.index;
        b.steps = budget.steps;
        self.tx
            .as_ref()
            .context("MLX stopped")?
            .send(b)
            .map_err(|_| anyhow::anyhow!("MLX worker stopped"))?;
        let b = self.rx.recv().context("MLX execution thread stopped")??;
        out.copy_from_slice(&b.out);
        self.buffers = Some(b);
        Ok(BlockStats::default())
    }
    fn reset(&mut self) {
        if let Some(b) = self.buffers.as_mut() {
            b.normalized.fill(0.);
            b.out.fill(0.);
        }
    }
}

#[cfg(feature = "parity")]
pub mod parity;
