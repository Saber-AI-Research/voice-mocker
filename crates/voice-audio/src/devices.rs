//! All device entry points are opt-in. No fallback device, recording or dry monitoring.
use super::*;
use anyhow::{Context, bail};
use cpal::{
    Device, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    thread,
    time::{Duration, Instant},
};
use voice_core::Clip;

pub fn list(input: bool) -> Result<Vec<String>> {
    let host = cpal::default_host();
    let devices = if input {
        host.input_devices()?
    } else {
        host.output_devices()?
    };
    let default = if input {
        host.default_input_device()
    } else {
        host.default_output_device()
    }
    .and_then(|d| d.name().ok());
    let mut names: Vec<_> = devices.filter_map(|d| d.name().ok()).collect();
    names.sort_by_key(|n| Some(n) != default.as_ref());
    Ok(names)
}
fn device(name: &str, input: bool) -> Result<(Device, StreamConfig, SampleFormat)> {
    let host = cpal::default_host();
    let devices = if input {
        host.input_devices()?
    } else {
        host.output_devices()?
    };
    let mut matches = devices.filter(|d| d.name().is_ok_and(|n| n == name));
    let device = matches
        .next()
        .context("设备不存在，请重新选择，不会自动切换扬声器")?;
    ensure!(matches.next().is_none(), "设备名不唯一，请先在系统中重命名");
    let cfg = if input {
        device.default_input_config()?
    } else {
        device.default_output_config()?
    };
    let rate = cfg.sample_rate().0;
    ensure!(
        supported_rate(rate) && cfg.channels() > 0,
        "设备当前采样率 {rate} Hz 不受支持，请在系统音频设置中改为 44.1 或 48 kHz"
    );
    Ok((device, cfg.config(), cfg.sample_format()))
}
/// Every stage resamples to and from the fixed 48 kHz / 22.05 kHz model clocks in whole 20 ms
/// chunks, so any common hardware rate works. Bluetooth headset microphones typically offer only
/// 16 or 24 kHz and cannot be switched to 48 kHz by the user.
fn supported_rate(rate: u32) -> bool {
    matches!(
        rate,
        16000 | 22050 | 24000 | 32000 | 44100 | 48000 | 88200 | 96000
    )
}
fn playback_fault<T: SizedSample + cpal::FromSample<f32>>(
    dev: &Device,
    cfg: &StreamConfig,
    mut rx: Playback,
    fault: FaultFlag,
) -> Result<Stream> {
    let channels = cfg.channels as usize;
    let stop = rx.stop.clone();
    Ok(dev.build_output_stream(
        cfg,
        move |buf: &mut [T], _| {
            let _mode = voice_dsp::flush_denormals();
            rx.render(buf, channels, T::from_sample)
        },
        move |_| {
            fault.mark_output_lost();
            stop.cancel();
        },
        None,
    )?)
}
fn playback<T: SizedSample + cpal::FromSample<f32>>(
    dev: &Device,
    cfg: &StreamConfig,
    rx: Playback,
) -> Result<Stream> {
    playback_fault::<T>(dev, cfg, rx, FaultFlag::default())
}
struct Output {
    stream: Stream,
    tx: Sink,
    rate: u32,
    missing: Arc<AtomicUsize>,
}
impl Output {
    fn open(name: &str, volume: u8, stop: Stop, seconds: usize, meter: Meter) -> Result<Self> {
        let (dev, cfg, fmt) = device(name, false)?;
        let rate = cfg.sample_rate.0;
        let (tx, mut rx) = route(
            if seconds == 0 {
                rate as usize * 36 / 100
            } else {
                rate as usize * seconds
            },
            volume,
            stop,
        );
        rx.meter = meter;
        let missing = rx.underruns();
        let stream = match fmt {
            SampleFormat::F32 => playback::<f32>(&dev, &cfg, rx)?,
            SampleFormat::I16 => playback::<i16>(&dev, &cfg, rx)?,
            SampleFormat::U16 => playback::<u16>(&dev, &cfg, rx)?,
            _ => bail!("不支持该输出采样格式"),
        };
        Ok(Self {
            stream,
            tx,
            rate,
            missing,
        })
    }
}
/// Synchronous worker function. Stop/cancellation is shared with the UI.
pub fn preview(clip: &Clip, phones: &str, gain: u8, stop: Stop) -> Result<()> {
    preview_metered(clip, phones, gain, stop, Meter::default())
}
pub fn preview_metered(
    clip: &Clip,
    phones: &str,
    gain: u8,
    stop: Stop,
    meter: Meter,
) -> Result<()> {
    ensure!(!virtual_device(phones), "禁止向虚拟设备试听参考原音");
    ensure!(!stop.cancelled(), "已停止");
    let mut output = Output::open(phones, gain, stop.clone(), 5, meter)?;
    output
        .tx
        .feed(&resample(clip.samples(), clip.rate(), output.rate)?)?;
    play_queued(output, stop)
}

fn play_queued(output: Output, stop: Stop) -> Result<()> {
    ensure!(!stop.cancelled(), "已停止");
    output.stream.play()?;
    let start = Instant::now();
    while !stop.cancelled() && output.tx.queued() > 0 {
        ensure!(start.elapsed() < Duration::from_secs(7), "试听设备无响应");
        thread::sleep(Duration::from_millis(10));
    }
    ensure!(!stop.cancelled(), "输出已中断，请检查设备连接");
    thread::sleep(Duration::from_millis(80));
    Ok(())
}
/// Device tests never route the microphone to an output or retain recorded audio.
pub fn test_output(name: &str, gain: u8, stop: Stop, meter: Meter) -> Result<()> {
    ensure!(
        !virtual_device(name) && !stop.cancelled(),
        "请选用实体输出设备"
    );
    let mut output = Output::open(name, gain, stop.clone(), 1, meter)?;
    let rate = output.rate as f32;
    let tone: Vec<_> = (0..output.rate * 3 / 4)
        .map(|i| {
            let t = i as f32 / rate;
            let envelope = (t.min(0.75 - t) * 40.).min(1.);
            0.15 * envelope * (std::f32::consts::TAU * 440. * t).sin()
        })
        .collect();
    output.tx.feed(&tone)?;
    play_queued(output, stop)
}

pub fn test_input(name: &str, stop: Stop, meter: Meter) -> Result<()> {
    ensure!(
        !virtual_device(name) && !stop.cancelled(),
        "请选用实体麦克风"
    );
    let (dev, cfg, fmt) = device(name, true)?;
    let active = Arc::new(AtomicBool::new(false));
    let signal = Arc::new(AtomicBool::new(false));
    let heard = signal.clone();
    let received = active.clone();
    let lost = stop.clone();
    let error = move |_| lost.cancel();
    let observe = move |peak: f32| {
        meter.observe(&[peak]);
        if peak > 0.0001 {
            heard.store(true, Ordering::Relaxed);
        }
        received.store(true, Ordering::Relaxed);
    };
    let stream = match fmt {
        SampleFormat::F32 => level_stream::<f32>(&dev, &cfg, observe, error)?,
        SampleFormat::I16 => level_stream::<i16>(&dev, &cfg, observe, error)?,
        SampleFormat::U16 => level_stream::<u16>(&dev, &cfg, observe, error)?,
        _ => bail!("不支持该输入采样格式"),
    };
    ensure!(!stop.cancelled(), "已停止");
    stream.play()?;
    let start = Instant::now();
    while !stop.cancelled() && start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(20));
    }
    ensure!(
        !stop.cancelled() && active.load(Ordering::Relaxed),
        "麦克风无响应，请检查设备连接和权限"
    );
    ensure!(
        signal.load(Ordering::Relaxed),
        "没有检测到声音，请检查麦克风是否静音，再说话试试。"
    );
    Ok(())
}

fn level_stream<T: SizedSample>(
    dev: &Device,
    cfg: &StreamConfig,
    observe: impl Fn(f32) + Send + 'static,
    error: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream>
where
    f32: cpal::FromSample<T>,
{
    Ok(dev.build_input_stream(
        cfg,
        move |samples: &[T], _| {
            observe(
                samples
                    .iter()
                    .map(|&x| f32::from_sample(x).abs())
                    .fold(0., f32::max),
            );
        },
        error,
        None,
    )?)
}

fn capture_fault<T: SizedSample>(
    dev: &Device,
    cfg: &StreamConfig,
    mut tx: Producer<f32>,
    stop: Stop,
    fault: FaultFlag,
) -> Result<Stream>
where
    f32: cpal::FromSample<T>,
{
    let channels = cfg.channels as usize;
    let lost = stop.clone();
    let lost_fault = fault.clone();
    Ok(dev.build_input_stream(
        cfg,
        move |buf: &[T], _| {
            let _mode = voice_dsp::flush_denormals();
            for frame in buf.chunks_exact(channels) {
                if stop.cancelled() {
                    return;
                }
                let sample =
                    frame.iter().map(|&x| f32::from_sample(x)).sum::<f32>() / channels as f32;
                if !super::push_input_sample(&mut tx, sample, &stop, &fault) {
                    return;
                }
            }
        },
        move |_| {
            lost_fault.mark_input_lost();
            lost.cancel();
        },
        None,
    )?)
}
fn capture<T: SizedSample>(
    dev: &Device,
    cfg: &StreamConfig,
    tx: Producer<f32>,
    stop: Stop,
) -> Result<Stream>
where
    f32: cpal::FromSample<T>,
{
    capture_fault::<T>(dev, cfg, tx, stop, FaultFlag::default())
}
fn virtual_device(name: &str) -> bool {
    super::is_virtual_device(name)
}

fn check_route(mic: &str, phones: &str, port: Option<(&str, u8)>) -> Result<()> {
    ensure!(
        !virtual_device(phones) && !virtual_device(mic),
        "请使用实体麦克风和耳机，避免虚拟回送"
    );
    if let Some((name, _)) = port {
        let lower = name.to_lowercase();
        ensure!(
            lower.starts_with("blackhole ") || lower.starts_with("cable input"),
            "会议输出仅接受已安装的 BlackHole 或 CABLE Input"
        );
    }
    Ok(())
}

// Each output owns a clock servo and queue. Only transformed 22.05 kHz blocks enter here.
struct WetOutput {
    device: Output,
    converter: Converter,
    started: bool,
}
impl WetOutput {
    fn open(name: &str, level: u8, stop: Stop, meter: Meter) -> Result<Self> {
        let device = Output::open(name, level, stop, 0, meter)?;
        let converter = Converter::new(22050, device.rate, 2646)?;
        Ok(Self {
            device,
            converter,
            started: false,
        })
    }
    fn feed(&mut self, block: &[f32]) -> Result<()> {
        let out = &mut self.device;
        let target = out.rate as f64 * 0.06;
        let pcm = self
            .converter
            .process(block, out.tx.queued() as f64 / target - 1.)?;
        out.tx.feed(pcm)?;
        if !self.started {
            out.stream.play()?;
            self.started = true;
        }
        Ok(())
    }
}

pub struct Live<'a> {
    pub mic: &'a str,
    pub phones: &'a str,
    pub volume: u8,
    pub meter: Meter,
    /// Never persisted. Only set by an explicit diagnostic opt-in for this run.
    pub port: Option<(&'a str, u8)>,
    pub stop: Stop,
}
/// No drain on stop, overflow, permission error, or device loss.
pub fn monitor<B: AsRef<[f32]>>(
    config: Live<'_>,
    mut convert: impl FnMut(&[f32]) -> Result<B>,
) -> Result<usize> {
    let _mode = voice_dsp::flush_denormals();
    let Live {
        mic,
        phones,
        volume,
        meter,
        port,
        stop,
    } = config;
    ensure!(!stop.cancelled(), "已取消");
    check_route(mic, phones, port)?;
    let mut outputs = vec![WetOutput::open(phones, volume, stop.clone(), meter)?];
    if let Some((name, level)) = port {
        outputs.push(WetOutput::open(
            name,
            level,
            stop.clone(),
            Meter::default(),
        )?);
    }
    let (dev, cfg, fmt) = device(mic, true)?;
    let rate = cfg.sample_rate.0;
    let n = (rate / 50) as usize;
    let (tx, mut rx) = RingBuffer::new(n * 18);
    let input = match fmt {
        SampleFormat::F32 => capture::<f32>(&dev, &cfg, tx, stop.clone())?,
        SampleFormat::I16 => capture::<i16>(&dev, &cfg, tx, stop.clone())?,
        SampleFormat::U16 => capture::<u16>(&dev, &cfg, tx, stop.clone())?,
        _ => bail!("不支持该输入采样格式"),
    };
    let mut source = Converter::new(rate, 48000, n)?;
    let mut raw = Zeroizing::new(vec![0.; n]);
    let mut frame = Zeroizing::new(Vec::with_capacity(960 + source.output.len()));
    let mut last = Instant::now();
    ensure!(!stop.cancelled(), "已取消");
    input.play().context("无法开始采集，请检查麦克风权限")?;
    while !stop.cancelled() {
        if rx.slots() < n {
            ensure!(last.elapsed() < Duration::from_secs(2), "输入设备无响应");
            thread::sleep(Duration::from_millis(2));
            continue;
        }
        last = Instant::now();
        for x in raw.iter_mut() {
            *x = rx.pop()?;
        }
        frame.extend_from_slice(source.process(&raw, 0.)?);
        while frame.len() >= 960 && !stop.cancelled() {
            let converted = convert(&frame[..960])?;
            let converted = converted.as_ref();
            frame.drain(..960);
            if converted.is_empty() {
                continue;
            }
            ensure!(converted.len() <= 2646, "无效推理块");
            let mut block = Zeroizing::new([0.; 2646]);
            block[2646 - converted.len()..].copy_from_slice(converted);
            for out in &mut outputs {
                out.feed(&block[..])?;
            }
        }
    }
    drop(input);
    Ok(outputs
        .iter()
        .map(|o| o.device.missing.load(Ordering::Relaxed))
        .sum())
}

pub struct ManagedLive<'a> {
    pub mic: &'a str,
    pub phones: &'a str,
    pub volume: Volume,
    pub adaptive: bool,
    pub input_meter: Meter,
    pub output_meter: Meter,
    pub telemetry: Arc<LiveTelemetry>,
    pub stop: Stop,
}

/// Real-time hardware monitor for the desktop app: separate input/output meters,
/// live dynamic monitor volume, bounded backlog, overload protection, and device-loss detection.
pub fn monitor_live<B: AsRef<[f32]>>(
    config: ManagedLive<'_>,
    convert: impl FnMut(&[f32]) -> Result<(B, BlockObservation)>,
) -> Result<(LiveStopReason, StreamReport)> {
    let ManagedLive {
        mic,
        phones,
        volume,
        adaptive,
        input_meter,
        output_meter,
        telemetry,
        stop,
    } = config;
    ensure!(!stop.cancelled(), "已取消");
    check_route(mic, phones, None)?;
    let fault = FaultFlag::default();

    let (out_dev, out_cfg, out_fmt) = device(phones, false)
        .context("无法打开耳机输出设备，请检查设备连接（不会自动切换至扬声器）")?;
    let output_rate = out_cfg.sample_rate.0;
    let (output_sink, mut out_rx) =
        route_dynamic((output_rate as usize * 72) / 100, volume, stop.clone());
    out_rx.set_meter(output_meter.clone());
    let output_underruns = out_rx.underruns();
    let out_stream = match out_fmt {
        SampleFormat::F32 => playback_fault::<f32>(&out_dev, &out_cfg, out_rx, fault.clone())?,
        SampleFormat::I16 => playback_fault::<i16>(&out_dev, &out_cfg, out_rx, fault.clone())?,
        SampleFormat::U16 => playback_fault::<u16>(&out_dev, &out_cfg, out_rx, fault.clone())?,
        _ => bail!("不支持该输出采样格式"),
    };

    let (in_dev, in_cfg, in_fmt) = device(mic, true).context(if cfg!(windows) {
        "无法打开麦克风设备，请检查设备连接，并在 Windows「设置 → 隐私和安全性 → 麦克风」中开启桌面应用访问权限"
    } else {
        "无法打开麦克风设备，若首次使用请在「系统设置 → 隐私与安全性 → 麦克风」中授予权限"
    })?;
    let input_rate = in_cfg.sample_rate.0;
    let in_chunk = (input_rate / 50) as usize;
    let (in_tx, input_rx) = RingBuffer::new(in_chunk * 48);
    let in_stream = match in_fmt {
        SampleFormat::F32 => {
            capture_fault::<f32>(&in_dev, &in_cfg, in_tx, stop.clone(), fault.clone())
        }
        SampleFormat::I16 => {
            capture_fault::<i16>(&in_dev, &in_cfg, in_tx, stop.clone(), fault.clone())
        }
        SampleFormat::U16 => {
            capture_fault::<u16>(&in_dev, &in_cfg, in_tx, stop.clone(), fault.clone())
        }
        _ => bail!("不支持该输入采样格式"),
    }
    .context("无法建立麦克风音频流，请检查系统麦克风权限与设备占用")?;

    ensure!(!stop.cancelled(), "已取消");
    in_stream.play().context(if cfg!(windows) {
        "无法开始采集麦克风：请检查设备是否被独占占用，并在 Windows「设置 → 隐私和安全性 → 麦克风」中允许桌面应用访问麦克风，然后重新点击开始"
    } else {
        "无法开始采集麦克风：请前往「系统设置 → 隐私与安全性 → 麦克风」允许 Voice Mocker 访问，然后重新点击开始"
    })?;

    let res = run_live_worker(
        StreamEndpoints {
            input_rate,
            output_rate,
            adaptive,
            drain_until_eof: None,
            input_rx,
            output_sink,
            output_underruns,
            input_meter: input_meter.clone(),
            telemetry,
            fault,
            stop,
        },
        || {
            out_stream
                .play()
                .context("无法启动耳机播放流，设备可能已断开")?;
            Ok(())
        },
        convert,
    );
    drop(in_stream);
    drop(out_stream);
    input_meter.clear();
    output_meter.clear();
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_hardware_rates_use_whole_20ms_chunks() {
        for rate in [16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000] {
            assert!(supported_rate(rate) && rate.is_multiple_of(50));
        }
        for rate in [0, 8000, 11025, 192000] {
            assert!(!supported_rate(rate));
        }
    }
    #[test]
    fn reject_dry_or_feedback_routes() {
        assert!(check_route("USB Mic", "BlackHole 2ch", None).is_err());
        assert!(check_route("CABLE Output", "USB", Some(("CABLE Input", 85))).is_err());
        assert!(check_route("Mic", "USB", Some(("Speakers", 85))).is_err());
        assert!(check_route("Mic", "USB", Some(("BlackHole 2ch", 85))).is_ok());
    }
}
