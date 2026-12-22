//! Bounded single-producer channels. Only the worker resamples or runs inference.
use anyhow::{Result, ensure};
pub use rtrb::RingBuffer;
use rtrb::{Consumer, Producer};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use serde::Serialize;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use voice_core::Stop;
use zeroize::Zeroizing;
#[cfg(feature = "devices")]
pub mod devices;
pub mod effects;

pub struct Converter {
    sinc: SincFixedIn<f32>,
    output: Zeroizing<Vec<f32>>,
    size: usize,
}
impl Converter {
    pub fn new(from: u32, to: u32, size: usize) -> Result<Self> {
        ensure!(from > 0 && to > 0 && size > 0, "无效采样率或块长");
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.92,
            oversampling_factor: 128,
            interpolation: SincInterpolationType::Linear,
            window: WindowFunction::BlackmanHarris2,
        };
        let sinc = SincFixedIn::new(to as f64 / from as f64, 1.01, params, size, 1)?;
        Ok(Self {
            output: Zeroizing::new(vec![0.; sinc.output_frames_max()]),
            sinc,
            size,
        })
    }
    /// Positive backlog reduces the output ratio. Slew at most ±0.2% from nominal.
    pub fn process(&mut self, input: &[f32], backlog: f64) -> Result<&[f32]> {
        ensure!(
            input.len() == self.size && backlog.is_finite(),
            "重采样块长度或队列状态错误"
        );
        self.sinc
            .set_resample_ratio_relative(1. - backlog.clamp(-1., 1.) * 0.002, true)?;
        let (_, n) =
            self.sinc
                .process_into_buffer(&[input], &mut [self.output.as_mut_slice()], None)?;
        Ok(&self.output[..n])
    }
}
/// File path only: compensate filter delay and flush exactly the requested duration.
pub fn resample(input: &[f32], from: u32, to: u32) -> Result<Zeroizing<Vec<f32>>> {
    if from == to {
        return Ok(Zeroizing::new(input.to_vec()));
    }
    let mut converter = Converter::new(from, to, 1024)?;
    let mut skip = converter.sinc.output_delay();
    let n = (input.len() as u64 * to as u64 / from as u64) as usize;
    let mut result = Zeroizing::new(Vec::with_capacity(n));
    let mut chunks = input.chunks(1024);
    while result.len() < n {
        let mut block = Zeroizing::new([0.; 1024]);
        if let Some(chunk) = chunks.next() {
            block[..chunk.len()].copy_from_slice(chunk);
        }
        let converted = converter.process(&block[..], 0.)?;
        let offset = skip.min(converted.len());
        skip -= offset;
        let remaining = n - result.len();
        result.extend(converted[offset..].iter().take(remaining));
    }
    Ok(result)
}

/// Lock-free monitor gain in 0..=100%, adjustable live without stopping playback.
#[derive(Clone)]
pub struct Volume(Arc<AtomicU8>);
impl Default for Volume {
    fn default() -> Self {
        Self::new(65)
    }
}
impl Volume {
    pub fn new(percent: u8) -> Self {
        Self(Arc::new(AtomicU8::new(percent.min(100))))
    }
    pub fn set(&self, percent: u8) {
        self.0.store(percent.min(100), Ordering::Relaxed);
    }
    pub fn get(&self) -> u8 {
        self.0.load(Ordering::Relaxed)
    }
    pub fn gain(&self) -> f32 {
        self.get() as f32 / 100.
    }
}

pub struct Sink {
    tx: Producer<f32>,
    stop: Stop,
    volume: Volume,
    capacity: usize,
}
/// Maximum absolute audio value since the UI last sampled it; no waveform history.
#[derive(Default, Clone)]
pub struct Meter(Arc<AtomicU32>);
impl Meter {
    pub fn take(&self) -> f32 {
        f32::from_bits(self.0.swap(0, Ordering::Relaxed))
    }
    pub fn clear(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
    pub fn observe(&self, samples: &[f32]) {
        let mut peak = 0f32;
        for &s in samples {
            if s.is_finite() {
                peak = peak.max(s.abs());
            }
        }
        self.0.fetch_max(peak.to_bits(), Ordering::Relaxed);
    }
}
pub struct Playback {
    meter: Meter,
    rx: Consumer<f32>,
    stop: Stop,
    underruns: Arc<AtomicUsize>,
}
pub fn route(capacity: usize, gain: u8, stop: Stop) -> (Sink, Playback) {
    route_dynamic(capacity, Volume::new(gain), stop)
}
pub fn route_dynamic(capacity: usize, volume: Volume, stop: Stop) -> (Sink, Playback) {
    let (tx, rx) = RingBuffer::new(capacity);
    (
        Sink {
            tx,
            stop: stop.clone(),
            volume,
            capacity,
        },
        Playback {
            rx,
            stop,
            underruns: Arc::default(),
            meter: Meter::default(),
        },
    )
}
impl Sink {
    pub fn queued(&self) -> usize {
        self.capacity - self.tx.slots()
    }
    /// Samples that can still be queued before `feed` would overflow and stop the stream.
    pub fn free(&self) -> usize {
        self.tx.slots()
    }
    pub fn feed(&mut self, data: &[f32]) -> Result<()> {
        ensure!(!self.stop.cancelled(), "已停止");
        if self.tx.slots() < data.len() || data.iter().any(|x| !x.is_finite()) {
            self.stop.cancel();
            anyhow::bail!("输出积压或样点无效，已停流");
        }
        let gain = self.volume.gain();
        for x in data {
            let _ = self.tx.push((x * gain).clamp(-1., 1.));
        }
        Ok(())
    }
}
impl Playback {
    pub fn set_meter(&mut self, meter: Meter) {
        self.meter = meter;
    }
    pub fn is_empty(&self) -> bool {
        self.rx.is_empty()
    }
    pub fn underruns(&self) -> Arc<AtomicUsize> {
        self.underruns.clone()
    }
    pub fn render<T: Copy>(&mut self, out: &mut [T], channels: usize, convert: impl Fn(f32) -> T) {
        let mut missing = 0;
        let mut peak = 0f32;
        for frame in out.chunks_mut(channels) {
            let sample = if self.stop.cancelled() {
                0.
            } else {
                self.rx.pop().unwrap_or_else(|_| {
                    missing += 1;
                    0.
                })
            };
            peak = peak.max(sample.abs());
            frame.fill(convert(sample));
        }
        self.meter.0.fetch_max(peak.to_bits(), Ordering::Relaxed);
        if missing > 0 {
            self.underruns.fetch_add(missing, Ordering::Relaxed);
        }
    }
}

/// Detect virtual audio routing cables to prevent feedback loops or dry leaks.
pub fn is_virtual_device(name: &str) -> bool {
    let name = name.to_lowercase();
    [
        "blackhole",
        "cable input",
        "cable output",
        "vb-audio",
        "voicemeeter",
        "virtual",
        "loopback",
        "立体声混音",
        "soundflower",
    ]
    .iter()
    .any(|p| name.contains(p))
}

/// Heuristic warning for open-air speakers where monitoring risks acoustic feedback/echo.
pub fn has_speaker_echo_risk(output_name: &str) -> bool {
    let lower = output_name.to_lowercase();
    if [
        "headphone",
        "headset",
        "耳机",
        "耳麦",
        "airpods",
        "earpods",
        "buds",
    ]
    .iter()
    .any(|k| lower.contains(k))
    {
        return false;
    }
    [
        "speaker",
        "扬声器",
        "外放",
        "内建输出",
        "built-in output",
        "hdmi",
        "displayport",
    ]
    .iter()
    .any(|k| lower.contains(k))
}

/// Atomic fault tag distinguishing hardware disconnect or buffer overflow from user-initiated stop.
#[derive(Default, Clone)]
pub struct FaultFlag(Arc<AtomicU8>);
impl FaultFlag {
    const NONE: u8 = 0;
    const INPUT_LOST: u8 = 1;
    const OUTPUT_LOST: u8 = 2;
    const INPUT_OVERFLOW: u8 = 3;
    const INPUT_INVALID: u8 = 4;
    const OUTPUT_STALLED: u8 = 5;

    pub fn mark_input_lost(&self) {
        let _ = self.0.compare_exchange(
            Self::NONE,
            Self::INPUT_LOST,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    pub fn mark_output_lost(&self) {
        let _ = self.0.compare_exchange(
            Self::NONE,
            Self::OUTPUT_LOST,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    pub fn mark_input_overflow(&self) {
        let _ = self.0.compare_exchange(
            Self::NONE,
            Self::INPUT_OVERFLOW,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    pub fn mark_input_invalid(&self) {
        let _ = self.0.compare_exchange(
            Self::NONE,
            Self::INPUT_INVALID,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    /// The playback device stopped pulling audio and the bounded playout queue filled up.
    pub fn mark_output_stalled(&self) {
        let _ = self.0.compare_exchange(
            Self::NONE,
            Self::OUTPUT_STALLED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    pub fn stop_reason(&self) -> Option<LiveStopReason> {
        match self.0.load(Ordering::Acquire) {
            Self::INPUT_LOST => Some(LiveStopReason::DeviceLost(
                "麦克风输入设备已断开或无响应".into(),
            )),
            Self::OUTPUT_LOST => Some(LiveStopReason::DeviceLost(
                "耳机输出设备已断开或无响应".into(),
            )),
            Self::OUTPUT_STALLED => Some(LiveStopReason::DeviceLost(
                "耳机输出设备无响应，待播缓冲已满".into(),
            )),
            Self::INPUT_OVERFLOW => Some(LiveStopReason::InputOverflow),
            Self::INPUT_INVALID => Some(LiveStopReason::InputInvalid),
            _ => None,
        }
    }
}

/// Push one captured microphone sample into the bounded input ring buffer, recording an explicit
/// `FaultFlag` before cancelling `stop` on overflow or non-finite input so it never exits silently.
pub fn push_input_sample(
    tx: &mut Producer<f32>,
    sample: f32,
    stop: &Stop,
    fault: &FaultFlag,
) -> bool {
    if !sample.is_finite() {
        fault.mark_input_invalid();
        stop.cancel();
        return false;
    }
    if tx.push(sample).is_err() {
        fault.mark_input_overflow();
        stop.cancel();
        return false;
    }
    true
}

/// Lock-free live diagnostics polled by the UI without blocking the audio worker.
#[derive(Default)]
pub struct LiveTelemetry {
    pub listening: AtomicBool,
    pub active_steps: AtomicU8,
    pub blocks_rendered: AtomicU64,
    pub overrun_blocks: AtomicU64,
    pub dropped_blocks: AtomicU64,
    pub last_infer_us: AtomicU64,
    pub p95_infer_us: AtomicU64,
    pub input_queue_ms: AtomicU32,
    pub output_queue_ms: AtomicU32,
    pub first_queued_us: AtomicU64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveStopReason {
    Cancelled,
    InputCompleted,
    DeviceLost(String),
    InputOverflow,
    InputInvalid,
    Overloaded { last_block_ms: u64, steps: u8 },
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockObservation {
    pub overran: bool,
    pub steps: u8,
    pub inference_us: u64,
    pub sola_us: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamReport {
    pub stop_reason: String,
    pub input_rate: u32,
    pub output_rate: u32,
    pub adaptive: bool,
    pub blocks_rendered: usize,
    pub overrun_blocks: u64,
    pub dropped_blocks: u64,
    pub underrun_frames: usize,
    pub first_queued_us: Option<u64>,
    pub first_non_silent_play_us: Option<u64>,
    pub first_output_before_input_end: bool,
    pub feed_resample_us: Vec<u64>,
    pub inference_us: Vec<u64>,
    pub sola_us: Vec<u64>,
    pub playback_push_us: Vec<u64>,
    pub input_queue_ms: Vec<f64>,
    pub output_cushion_ms: Vec<f64>,
    pub output_queue_ms: Vec<f64>,
    pub final_steps: u8,
    pub total_output_samples: u64,
    pub silent_output_samples: u64,
    pub silence_ratio: f64,
    pub estimated_steady_e2e_ms: Option<f64>,
}

fn p95_slice(values: &[u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut copy = values.to_vec();
    copy.sort_unstable();
    let idx = (copy.len() * 95).div_ceil(100).saturating_sub(1);
    copy[idx]
}

pub struct StreamEndpoints {
    pub input_rate: u32,
    pub output_rate: u32,
    pub adaptive: bool,
    /// When true, exit cleanly once input producer signals EOF and remaining full frames finish.
    pub drain_until_eof: Option<Arc<AtomicBool>>,
    pub input_rx: Consumer<f32>,
    pub output_sink: Sink,
    pub output_underruns: Arc<AtomicUsize>,
    pub input_meter: Meter,
    pub telemetry: Arc<LiveTelemetry>,
    pub fault: FaultFlag,
    pub stop: Stop,
}

/// Sustained-overload window: stop once this many of the most recent blocks missed the period,
/// even when the misses are not consecutive (alternating late blocks still drop half the audio).
const OVERLOAD_WINDOW: usize = 20;
const OVERLOAD_WINDOW_LIMIT: usize = 8;

/// Queue converted audio. `Sink::feed` cancels the shared stop token on overflow, which would be
/// indistinguishable from a user stop, so a stalled playback device is tagged as a fault first.
/// Returns the terminal stop reason when the stream must end.
fn feed_output(
    sink: &mut Sink,
    data: &[f32],
    fault: &FaultFlag,
    stop: &Stop,
) -> Result<Option<LiveStopReason>> {
    ensure!(
        data.iter().all(|x| x.is_finite()),
        "变声输出含无效样点，已停流"
    );
    if stop.cancelled() {
        return Ok(Some(
            fault.stop_reason().unwrap_or(LiveStopReason::Cancelled),
        ));
    }
    if sink.free() < data.len() {
        fault.mark_output_stalled();
        stop.cancel();
        return Ok(Some(
            fault.stop_reason().unwrap_or(LiveStopReason::Cancelled),
        ));
    }
    match sink.feed(data) {
        Ok(()) => Ok(None),
        Err(e) => match fault.stop_reason() {
            Some(reason) => Ok(Some(reason)),
            None if stop.cancelled() => Ok(Some(LiveStopReason::Cancelled)),
            None => Err(e),
        },
    }
}

/// Shared real-time worker loop used by both CPAL hardware monitoring and synthetic device-double tests.
/// Never passes dry input to `output_sink`, bounds input backlog to <240 ms, and starts playback only
/// when the first converted model block actually enters `output_sink`.
pub fn run_live_worker<B>(
    mut endpoints: StreamEndpoints,
    mut on_start_output: impl FnMut() -> Result<()>,
    mut convert: impl FnMut(&[f32]) -> Result<(B, BlockObservation)>,
) -> Result<(LiveStopReason, StreamReport)>
where
    B: AsRef<[f32]>,
{
    let _mode = voice_dsp::flush_denormals();
    let started_at = Instant::now();
    let in_chunk = (endpoints.input_rate / 50) as usize;
    ensure!(in_chunk > 0, "无效输入采样率");
    let mut in_conv = (endpoints.input_rate != 48000)
        .then(|| Converter::new(endpoints.input_rate, 48000, in_chunk))
        .transpose()?;
    let mut out_conv = Converter::new(22050, endpoints.output_rate, 2646)?;
    let cushion_samples = (endpoints.output_rate as usize * 48) / 1000;
    let target_out_queued = endpoints.output_rate as f64 * 0.054;

    let mut raw = Zeroizing::new(vec![0.; in_chunk]);
    let extra_cap = in_conv.as_ref().map_or(in_chunk, |c| c.output.len());
    let mut frame = Zeroizing::new(Vec::with_capacity(960 + extra_cap));
    let mut last_input = Instant::now();
    let mut output_started = false;
    let mut consecutive_overruns = 0u32;
    let mut recent_overruns = std::collections::VecDeque::with_capacity(OVERLOAD_WINDOW);

    let mut feed_resample_us = Vec::with_capacity(512);
    let mut inference_us = Vec::with_capacity(512);
    let mut sola_us = Vec::with_capacity(512);
    let mut playback_push_us = Vec::with_capacity(512);
    let mut input_queue_ms = Vec::with_capacity(512);
    let mut output_cushion_ms = Vec::with_capacity(512);
    let mut output_queue_ms = Vec::with_capacity(512);
    let mut feed_acc_us = 0u64;
    let mut final_steps = 10u8;
    let mut first_queued_us = None;

    let reason = loop {
        if endpoints.stop.cancelled() {
            if let Some(fault_reason) = endpoints.fault.stop_reason() {
                break fault_reason;
            }
            break LiveStopReason::Cancelled;
        }
        let available = endpoints.input_rx.slots();
        if available < in_chunk {
            if endpoints
                .drain_until_eof
                .as_ref()
                .is_some_and(|eof| eof.load(Ordering::Acquire))
            {
                break LiveStopReason::InputCompleted;
            }
            if last_input.elapsed() >= Duration::from_secs(2) {
                endpoints.fault.mark_input_lost();
                endpoints.stop.cancel();
                break LiveStopReason::DeviceLost("麦克风输入设备无响应或已拔出".into());
            }
            thread::sleep(Duration::from_millis(2));
            continue;
        }
        last_input = Instant::now();
        let t_feed = Instant::now();
        for x in raw.iter_mut() {
            *x = endpoints.input_rx.pop()?;
        }
        endpoints.input_meter.observe(&raw);
        if let Some(conv) = &mut in_conv {
            frame.extend_from_slice(conv.process(&raw, 0.)?);
        } else {
            frame.extend_from_slice(&raw);
        }
        feed_acc_us += t_feed.elapsed().as_micros() as u64;

        let mut terminal_stop = None;
        while frame.len() >= 960 && !endpoints.stop.cancelled() {
            let (converted, obs) = match convert(&frame[..960]) {
                Ok(pair) => pair,
                Err(e) => {
                    if let Some(fault_reason) = endpoints.fault.stop_reason() {
                        terminal_stop = Some(fault_reason);
                        break;
                    }
                    if endpoints.stop.cancelled() {
                        terminal_stop = Some(LiveStopReason::Cancelled);
                        break;
                    }
                    return Err(e);
                }
            };
            let pcm = converted.as_ref();
            frame.drain(..960);
            if pcm.is_empty() {
                continue;
            }
            ensure!(pcm.len() <= 2646, "无效推理块");
            final_steps = obs.steps;
            endpoints
                .telemetry
                .active_steps
                .store(obs.steps, Ordering::Relaxed);
            endpoints
                .telemetry
                .last_infer_us
                .store(obs.inference_us, Ordering::Relaxed);

            feed_resample_us.push(feed_acc_us);
            feed_acc_us = 0;
            inference_us.push(obs.inference_us);
            sola_us.push(obs.sola_us);
            let p95 = p95_slice(&inference_us[inference_us.len().saturating_sub(32)..]);
            endpoints.telemetry.p95_infer_us.store(p95, Ordering::Relaxed);

            if obs.overran {
                consecutive_overruns += 1;
                endpoints
                    .telemetry
                    .overrun_blocks
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                consecutive_overruns = 0;
            }

            if recent_overruns.len() == OVERLOAD_WINDOW {
                recent_overruns.pop_front();
            }
            recent_overruns.push_back(obs.overran);
            let windowed_overruns = recent_overruns.iter().filter(|&&late| late).count();

            // Check sustained overload before allowing perpetual dropouts or unbounded lag.
            // An adaptive session above its 4-step floor is still stepping down, so only the
            // floor (or a fixed tier) can be declared overloaded.
            let at_floor = !endpoints.adaptive || obs.steps <= 4;
            if (!endpoints.adaptive && consecutive_overruns >= 4)
                || (obs.steps <= 4 && consecutive_overruns >= 5)
                || (at_floor && windowed_overruns >= OVERLOAD_WINDOW_LIMIT)
            {
                endpoints.stop.cancel();
                terminal_stop = Some(LiveStopReason::Overloaded {
                    last_block_ms: (obs.inference_us + obs.sola_us) / 1000,
                    steps: obs.steps,
                });
                break;
            }

            // Cap input backlog: if >240 ms (12 x 20 ms chunks) piled up during a spike,
            // drop stale 120 ms (6-chunk) multiples so live latency immediately recovers.
            let mut waiting = endpoints.input_rx.slots();
            let block_samples = in_chunk * 6;
            while waiting >= block_samples * 2 {
                for _ in 0..block_samples {
                    let _ = endpoints.input_rx.pop();
                }
                waiting = endpoints.input_rx.slots();
                endpoints
                    .telemetry
                    .dropped_blocks
                    .fetch_add(1, Ordering::Relaxed);
            }

            let in_q_ms = waiting as f64 * 1000. / endpoints.input_rate as f64;
            endpoints
                .telemetry
                .input_queue_ms
                .store(in_q_ms.round() as u32, Ordering::Relaxed);
            input_queue_ms.push(in_q_ms);

            let t_play = Instant::now();
            let mut block = Zeroizing::new([0.; 2646]);
            block[2646 - pcm.len()..].copy_from_slice(pcm);
            if !output_started
                && cushion_samples > 0
                && let Some(stop_reason) = feed_output(
                    &mut endpoints.output_sink,
                    &vec![0.; cushion_samples],
                    &endpoints.fault,
                    &endpoints.stop,
                )?
            {
                terminal_stop = Some(stop_reason);
                break;
            }
            let pre_push_queued = endpoints.output_sink.queued();
            let pre_push_ms = pre_push_queued as f64 * 1000. / endpoints.output_rate as f64;
            output_cushion_ms.push(pre_push_ms);
            let backlog = pre_push_queued as f64 / target_out_queued - 1.;
            let out_pcm = out_conv.process(&block[..], backlog)?;
            if let Some(stop_reason) = feed_output(
                &mut endpoints.output_sink,
                out_pcm,
                &endpoints.fault,
                &endpoints.stop,
            )? {
                terminal_stop = Some(stop_reason);
                break;
            }
            let out_q_ms =
                endpoints.output_sink.queued() as f64 * 1000. / endpoints.output_rate as f64;
            endpoints
                .telemetry
                .output_queue_ms
                .store(pre_push_ms.round() as u32, Ordering::Relaxed);
            output_queue_ms.push(out_q_ms);

            if !output_started {
                on_start_output()?;
                output_started = true;
                let us = started_at.elapsed().as_micros() as u64;
                first_queued_us = Some(us);
                endpoints
                    .telemetry
                    .first_queued_us
                    .store(us, Ordering::Release);
                endpoints.telemetry.listening.store(true, Ordering::Release);
            }
            playback_push_us.push(t_play.elapsed().as_micros() as u64);
            endpoints
                .telemetry
                .blocks_rendered
                .fetch_add(1, Ordering::Relaxed);
        }

        if let Some(stop_reason) = terminal_stop {
            break stop_reason;
        }
    };

    endpoints.input_meter.clear();
    endpoints.telemetry.listening.store(false, Ordering::Release);
    let steady_infer_ms = if inference_us.len() > 1 {
        let mut joined: Vec<u64> = inference_us[1..]
            .iter()
            .zip(&sola_us[1..])
            .map(|(a, b)| a + b)
            .collect();
        joined.sort_unstable();
        Some(joined[joined.len() / 2] as f64 / 1000.)
    } else {
        inference_us
            .first()
            .zip(sola_us.first())
            .map(|(a, b)| (a + b) as f64 / 1000.)
    };
    let steady_cushion_ms = if output_cushion_ms.len() > 1 {
        output_cushion_ms[1..].iter().sum::<f64>() / (output_cushion_ms.len() - 1) as f64
    } else {
        48.0
    };
    // Every sample in a 120 ms Seed-VC P120_60 block experiences uniform delay:
    // 240 ms window + block inference/SOLA time + remaining pre-push playback cushion.
    let estimated_steady_e2e_ms = steady_infer_ms.map(|inf| 240.0 + inf + steady_cushion_ms);

    let report = StreamReport {
        stop_reason: match &reason {
            LiveStopReason::Cancelled => "cancelled".into(),
            LiveStopReason::InputCompleted => "completed".into(),
            LiveStopReason::DeviceLost(msg) => format!("device_lost: {msg}"),
            LiveStopReason::InputOverflow => "input_ring_overflow".into(),
            LiveStopReason::InputInvalid => "input_invalid_sample".into(),
            LiveStopReason::Overloaded {
                last_block_ms,
                steps,
            } => format!("overloaded: {last_block_ms}ms at {steps} steps"),
        },
        input_rate: endpoints.input_rate,
        output_rate: endpoints.output_rate,
        adaptive: endpoints.adaptive,
        blocks_rendered: inference_us.len(),
        overrun_blocks: endpoints.telemetry.overrun_blocks.load(Ordering::Relaxed),
        dropped_blocks: endpoints.telemetry.dropped_blocks.load(Ordering::Relaxed),
        underrun_frames: endpoints.output_underruns.load(Ordering::Relaxed),
        first_queued_us,
        first_non_silent_play_us: None,
        first_output_before_input_end: false,
        feed_resample_us,
        inference_us,
        sola_us,
        playback_push_us,
        input_queue_ms,
        output_cushion_ms,
        output_queue_ms,
        final_steps,
        total_output_samples: 0,
        silent_output_samples: 0,
        silence_ratio: 0.0,
        estimated_steady_e2e_ms,
    };
    Ok((reason, report))
}

/// Real-time wall-clock device double: feeds synthetic 20 ms chunks at real wall-clock cadence
/// and drains `Playback` on a separate playback-clock thread, never touching hardware audio devices.
pub fn simulate_realtime_stream<B>(
    synthetic_input: &[f32],
    input_rate: u32,
    output_rate: u32,
    adaptive: bool,
    stop: Stop,
    telemetry: Arc<LiveTelemetry>,
    convert: impl FnMut(&[f32]) -> Result<(B, BlockObservation)>,
) -> Result<(LiveStopReason, StreamReport)>
where
    B: AsRef<[f32]>,
{
    let in_chunk = (input_rate / 50) as usize;
    ensure!(
        in_chunk > 0 && synthetic_input.len() >= in_chunk,
        "合成输入长度不足一帧"
    );
    let (mut in_tx, in_rx) = RingBuffer::new(in_chunk * 48);
    let (out_sink, mut out_playback) =
        route_dynamic((output_rate as usize * 72) / 100, Volume::new(80), stop.clone());
    let output_underruns = out_playback.underruns();
    let eof = Arc::new(AtomicBool::new(false));
    let input_finished_us = Arc::new(AtomicU64::new(u64::MAX));
    let output_active = Arc::new(AtomicBool::new(false));
    let first_non_silent_play_us = Arc::new(AtomicU64::new(0));
    let total_out = Arc::new(AtomicU64::new(0));
    let silent_out = Arc::new(AtomicU64::new(0));
    let fault = FaultFlag::default();
    let clock_start = Instant::now();

    std::thread::scope(|scope| -> Result<(LiveStopReason, StreamReport)> {
        // Synthetic microphone thread pacing 20 ms chunks against wall-clock time.
        let mic_stop = stop.clone();
        let mic_fault = fault.clone();
        let mic_eof = eof.clone();
        let mic_done_us = input_finished_us.clone();
        let mic_handle = scope.spawn(move || {
            for (idx, chunk) in synthetic_input.chunks_exact(in_chunk).enumerate() {
                if mic_stop.cancelled() {
                    break;
                }
                let target_time = Duration::from_millis((idx as u64 + 1) * 20);
                let now = clock_start.elapsed();
                if target_time > now {
                    thread::sleep(target_time - now);
                }
                for &sample in chunk {
                    if mic_stop.cancelled() {
                        break;
                    }
                    if !push_input_sample(&mut in_tx, sample, &mic_stop, &mic_fault) {
                        break;
                    }
                }
            }
            mic_done_us.store(clock_start.elapsed().as_micros() as u64, Ordering::Release);
            mic_eof.store(true, Ordering::Release);
        });

        // Discarding playback device-double thread consuming at 10 ms wall-clock cadence once started.
        let spk_stop = stop.clone();
        let spk_eof = eof.clone();
        let spk_active = output_active.clone();
        let spk_first_ns = first_non_silent_play_us.clone();
        let spk_total = total_out.clone();
        let spk_silent = silent_out.clone();
        let worker_done = Arc::new(AtomicBool::new(false));
        let spk_worker_done = worker_done.clone();
        let spk_done = Arc::new(AtomicBool::new(false));
        let spk_done_out = spk_done.clone();
        let spk_handle = scope.spawn(move || {
            let out_step = (output_rate / 100) as usize; // 10 ms callback slice
            let mut buf = vec![0f32; out_step];
            let mut started_clock: Option<Instant> = None;
            let mut ticks = 0u64;
            while !spk_stop.cancelled() {
                if !spk_active.load(Ordering::Acquire) {
                    if spk_worker_done.load(Ordering::Acquire) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                if spk_worker_done.load(Ordering::Acquire)
                    && spk_eof.load(Ordering::Acquire)
                    && out_playback.is_empty()
                {
                    break;
                }
                let t0 = *started_clock.get_or_insert_with(Instant::now);
                ticks += 1;
                let due = Duration::from_millis(ticks * 10);
                let elapsed = t0.elapsed();
                if due > elapsed {
                    thread::sleep(due - elapsed);
                }
                if spk_worker_done.load(Ordering::Acquire)
                    && spk_eof.load(Ordering::Acquire)
                    && out_playback.is_empty()
                {
                    break;
                }
                out_playback.render(&mut buf, 1, |x| x);
                let mut silent = 0u64;
                for &s in &buf {
                    if s.abs() <= 1e-4 {
                        silent += 1;
                    } else if spk_first_ns.load(Ordering::Relaxed) == 0 {
                        let _ = spk_first_ns.compare_exchange(
                            0,
                            clock_start.elapsed().as_micros() as u64,
                            Ordering::Release,
                            Ordering::Relaxed,
                        );
                    }
                }
                spk_total.fetch_add(buf.len() as u64, Ordering::Relaxed);
                spk_silent.fetch_add(silent, Ordering::Relaxed);
            }
            spk_done_out.store(true, Ordering::Release);
        });

        let start_flag = output_active.clone();
        let result = run_live_worker(
            StreamEndpoints {
                input_rate,
                output_rate,
                adaptive,
                drain_until_eof: Some(eof),
                input_rx: in_rx,
                output_sink: out_sink,
                output_underruns,
                input_meter: Meter::default(),
                telemetry,
                fault,
                stop: stop.clone(),
            },
            move || {
                start_flag.store(true, Ordering::Release);
                Ok(())
            },
            convert,
        );
        worker_done.store(true, Ordering::Release);
        let _ = mic_handle.join();
        let drain_wait = Instant::now();
        while !spk_done.load(Ordering::Acquire) && drain_wait.elapsed() < Duration::from_millis(500)
        {
            thread::sleep(Duration::from_millis(5));
        }
        stop.cancel();
        let _ = spk_handle.join();

        let (reason, mut report) = result?;
        let first_ns = first_non_silent_play_us.load(Ordering::Acquire);
        if first_ns > 0 {
            report.first_non_silent_play_us = Some(first_ns);
            report.first_output_before_input_end =
                first_ns < input_finished_us.load(Ordering::Acquire);
        }
        let tot = total_out.load(Ordering::Relaxed);
        let sil = silent_out.load(Ordering::Relaxed);
        report.total_output_samples = tot;
        report.silent_output_samples = sil;
        report.silence_ratio = if tot > 0 { sil as f64 / tot as f64 } else { 0.0 };
        Ok((reason, report))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_routes_mute_lost_and_underflow() {
        let stop = Stop::default();
        let (mut a, mut phones) = route(4, 20, stop.clone());
        let (mut b, mut port) = route(4, 90, stop.clone());
        a.feed(&[1.; 2]).unwrap();
        b.feed(&[1.; 4]).unwrap();
        let mut out = [0.; 6];
        phones.render(&mut out, 2, |x| x);
        assert_eq!(out, [0.2, 0.2, 0.2, 0.2, 0., 0.]);
        assert_eq!(phones.underruns.load(Ordering::Relaxed), 1);
        port.render(&mut out, 2, |x| x);
        assert_eq!(out, [0.9; 6]);
        assert_eq!(port.meter.take(), 0.9);
        assert_eq!(port.meter.take(), 0.);
        stop.cancel();
        port.render(&mut out, 2, |x| x);
        assert_eq!(out, [0.; 6]);
        assert!(a.feed(&[1.]).is_err());
        let (mut sink, mut rx) = route(2, 100, Stop::default());
        sink.feed(&[1.]).unwrap();
        assert!(sink.feed(&[1.; 2]).is_err());
        rx.render(&mut out, 1, |x| x);
        assert_eq!(out, [0.; 6]);
    }
    /// Drives the worker with a self-refilling input ring: every 20 ms frame handed to the
    /// converter pushes one more, so the stream only ends through the path under test.
    fn drive(
        output_capacity: usize,
        mut observe: impl FnMut(usize) -> Result<BlockObservation>,
    ) -> Result<(LiveStopReason, StreamReport)> {
        let stop = Stop::default();
        let fault = FaultFlag::default();
        let (mut in_tx, input_rx) = RingBuffer::new(960 * 8);
        for _ in 0..960 * 6 {
            in_tx.push(0.25).unwrap();
        }
        let (output_sink, playback) = route(output_capacity, 100, stop.clone());
        let mut frames = 0usize;
        run_live_worker(
            StreamEndpoints {
                input_rate: 48000,
                output_rate: 48000,
                adaptive: false,
                drain_until_eof: None,
                input_rx,
                output_sink,
                output_underruns: playback.underruns(),
                input_meter: Meter::default(),
                telemetry: Arc::default(),
                fault,
                stop,
            },
            || Ok(()),
            move |_frame: &[f32]| {
                for _ in 0..960 {
                    in_tx.push(0.25).unwrap();
                }
                frames += 1;
                if !frames.is_multiple_of(6) {
                    let idle = BlockObservation {
                        overran: false,
                        steps: 10,
                        inference_us: 0,
                        sola_us: 0,
                    };
                    return Ok((Vec::new(), idle));
                }
                Ok((vec![-0.5; 2646], observe(frames / 6)?))
            },
        )
    }
    fn block(overran: bool) -> BlockObservation {
        BlockObservation {
            overran,
            steps: 10,
            inference_us: if overran { 130_000 } else { 90_000 },
            sola_us: 1_000,
        }
    }
    #[test]
    fn stalled_playback_is_a_device_fault_not_a_silent_cancel() {
        // Nothing ever drains the 200 ms queue, as with a headset that stopped pulling audio.
        let (reason, report) = drive(9600, |_| Ok(block(false))).unwrap();
        assert!(
            matches!(&reason, LiveStopReason::DeviceLost(msg) if msg.contains("耳机输出")),
            "{reason:?}"
        );
        assert!(report.stop_reason.starts_with("device_lost"));
    }
    #[test]
    fn converter_failure_is_reported_instead_of_cancelled() {
        let err = drive(48000 * 8, |n| {
            ensure!(n < 3, "Metal 推理失败");
            Ok(block(false))
        })
        .unwrap_err();
        assert!(err.to_string().contains("Metal 推理失败"));
    }
    #[test]
    fn intermittent_late_blocks_trip_overload_protection() {
        // Every other block misses the period: never four in a row, yet half the audio is lost.
        let (reason, report) = drive(48000 * 8, |n| Ok(block(n.is_multiple_of(2)))).unwrap();
        assert!(
            matches!(reason, LiveStopReason::Overloaded { steps: 10, .. }),
            "{reason:?}"
        );
        assert_eq!(report.blocks_rendered, 2 * OVERLOAD_WINDOW_LIMIT);
        // An occasional late block (one in ten) keeps streaming until the queue fills.
        let (reason, report) = drive(48000 * 8, |n| Ok(block(n.is_multiple_of(10)))).unwrap();
        assert!(matches!(reason, LiveStopReason::DeviceLost(_)), "{reason:?}");
        assert!(report.blocks_rendered > 60);
    }
    #[test]
    fn rates_and_tail() {
        for (from, to) in [
            (44100, 48000),
            (48000, 22050),
            (22050, 44100),
            (8000, 16000),
        ] {
            let result = resample(&vec![0.4; from], from as u32, to).unwrap();
            assert_eq!(result.len(), to as usize);
            assert!(
                result[256..result.len() - 256]
                    .iter()
                    .all(|x| (x - 0.4).abs() < 0.001)
            );
        }
    }
    #[test]
    fn simulated_independent_clocks() {
        for (rate, ppm) in [(44100, 500), (48000, -500)] {
            let mut conv = Converter::new(22050, rate, 2646).unwrap();
            let target = rate as usize * 120 / 1000;
            let (mut sink, mut rx) = route(target * 3, 65, Stop::default());
            sink.feed(&vec![0.; target]).unwrap();
            let mut phase = 0i64;
            for i in 0..500 {
                let backlog = sink.queued() as f64 / target as f64 - 1.;
                let block = conv.process(&[0.1; 2646], backlog).unwrap();
                sink.feed(block).unwrap();
                phase += target as i64 * (1_000_000 + ppm);
                let mut due = phase / 1_000_000;
                phase %= 1_000_000;
                while due > 0 {
                    let n = due.min([127, 256, 511][i % 3]);
                    rx.render(&mut [0.; 511][..n as usize], 1, |x| x);
                    due -= n;
                }
            }
            assert_eq!(rx.underruns.load(Ordering::Relaxed), 0);
            assert!(sink.queued().abs_diff(target) < target / 4);
        }
    }
}
