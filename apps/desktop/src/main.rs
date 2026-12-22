#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
mod diagnostics;
mod effects;
mod onboarding;
mod runtime;
use onboarding::{Preferences, default_device};

use anyhow::{Context as _, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    component::{
        ActiveTheme, Disableable, Icon, Sizable, Theme, TitleBar,
        button::{Button, ButtonVariants},
        input::{Input, InputEvent, InputState},
        switch::Switch,
    },
    *,
};
use runtime::{
    AudioDriver, EngineConfig, LiveRequest, LiveSession, MicPermission, SystemAudioDriver,
    attach_parent_console_for_cli, init_platform_security, simulate_with_effects,
    verify_bundle_cli,
};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, atomic::Ordering},
    time::{Duration, Instant},
};
use voice_audio::effects::EffectsConfig;
use voice_audio::{
    LiveStopReason, LiveTelemetry, Meter, Volume, has_speaker_echo_risk, is_virtual_device,
};
use voice_core::{Clip, Library, Recording, Stop};
use voice_engine::RealtimeTier;
use zeroize::Zeroizing;

#[derive(Clone, Copy, ValueEnum, serde::Serialize, serde::Deserialize)]
enum CliTier {
    Standard10,
    Balanced6,
    Low4,
    Emergency2,
    Adaptive,
}

impl From<CliTier> for RealtimeTier {
    fn from(value: CliTier) -> Self {
        match value {
            CliTier::Standard10 => Self::Standard10,
            CliTier::Balanced6 => Self::Balanced6,
            CliTier::Low4 => Self::LowLatency4,
            CliTier::Emergency2 => Self::Emergency2,
            CliTier::Adaptive => Self::Adaptive,
        }
    }
}

#[derive(Clone, Subcommand)]
enum DiagnosticCommand {
    /// 校验随包清单、模型权重与运行库摘要，不打开窗口或音频设备
    VerifyBundle,
    /// 使用纯合成音频和丢弃式播放替身运行不弹 UI 的实时节奏流式基准测试
    SimulateLive {
        #[arg(long, value_enum)]
        tier: Option<CliTier>,
        #[arg(long, default_value_t = 5)]
        seconds: u32,
        /// 在同一进程内依次完整准备并运行的会话数（复核「停止后再次开始」）
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=8))]
        sessions: u32,
        /// 开启输入端 RNNoise 降噪
        #[arg(long)]
        denoise: bool,
        /// 开启变声后的自然美声
        #[arg(long)]
        natural: bool,
    },
}

#[derive(Clone, Parser, Default)]
#[command(
    name = "voice-mocker-desktop",
    version,
    about = "Voice Mocker v0.1 · 纯本地实时变声工作台"
)]
struct Settings {
    #[arg(long)]
    library: Option<PathBuf>,
    #[arg(long, requires_all = ["sha256", "ort", "device"])]
    model: Option<PathBuf>,
    #[arg(long)]
    sha256: Option<String>,
    #[arg(long, requires = "pack_sha256")]
    pack: Option<PathBuf>,
    #[arg(long, requires = "pack")]
    pack_sha256: Option<String>,
    #[arg(long)]
    ort: Option<PathBuf>,
    #[arg(long)]
    device: Option<String>,
    #[command(subcommand)]
    command: Option<DiagnosticCommand>,
}

impl Settings {
    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            model: self.model.clone(),
            sha256: self.sha256.clone(),
            pack: self.pack.clone(),
            pack_sha256: self.pack_sha256.clone(),
            ort: self.ort.clone(),
            device: self.device.clone(),
        }
    }

    fn vault(&self) -> Result<PathBuf> {
        if let Some(dir) = &self.library {
            return Ok(dir.clone());
        }
        if cfg!(target_os = "linux") {
            return Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.cache/vm/voices"));
        }
        let home = std::env::var_os(if cfg!(windows) {
            "LOCALAPPDATA"
        } else {
            "HOME"
        })
        .context("请通过 --library 指定独立本地目录")?;
        Ok(PathBuf::from(home).join(if cfg!(target_os = "macos") {
            "Library/Application Support/Voice Mocker"
        } else {
            ".voice-mocker"
        }))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RunState {
    MicOff,
    Preparing,
    Listening,
    Muted,
    DeviceLost,
    Overloaded,
    Failed,
}

#[derive(Clone, Copy)]
enum Command {
    ImportLegacy,
    ToggleLegacy,
    ToggleDevices(bool),
    Pick(bool),
    ShiftStart(i32),
    Cancel,
    CloseWelcome,
    Preview,
    StopPreview,
    Save(bool),
    Select(u64),
    Rename,
    ApplyName,
    Delete,
    Confirm(u64),
    AdjustVolume(i16),
    ApplyLevels,
    SelectTier(RealtimeTier),
    Scan,
    Remember,
    Mic(usize),
    Phones(usize),
    Start,
    Resume,
    CancelPrepare,
    StopLive,
    Mute,
    ToggleSettings,
    TestDevice(bool),
    Effect(effects::EffectAction),
    DismissMessage,
}

struct Draft {
    file_name: String,
    stem_suggestion: String,
    recording: Recording,
    max_start_ms: u32,
    replace: bool,
}

#[derive(PartialEq, Eq)]
enum Mode {
    Home,
    Rename,
    Delete,
}

struct ParkedSession {
    voice_id: u64,
    tier: RealtimeTier,
    session: Box<dyn LiveSession>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreviewKind {
    Reference,
    Microphone,
    TestTone,
}

struct Studio {
    preferences: Preferences,
    welcome: Option<Task<()>>,
    welcome_seconds: u64,
    message_timeout: Option<Task<()>>,
    delete_timeout: Option<Task<()>>,
    permission_wait: Option<Stop>,
    permission_hint: Option<String>,
    show_settings: bool,
    scan_id: u64,
    manual_mic: bool,
    manual_output: bool,
    settings: Settings,
    driver: Arc<dyn AudioDriver>,
    lib: Library,
    waveform: Vec<f32>,
    draft: Option<Draft>,
    mode: Mode,
    run_state: RunState,
    prepare_stage: String,
    tier: Option<RealtimeTier>,
    volume: Volume,
    effects: EffectsConfig,
    name: Entity<InputState>,
    start: Entity<InputState>,
    password: Entity<InputState>,
    search: Entity<InputState>,
    monitor: Entity<InputState>,
    mics: Vec<String>,
    outputs: Vec<String>,
    mic: Option<usize>,
    phones: Option<usize>,
    missing_mic: Option<String>,
    missing_phones: Option<String>,
    message: String,
    is_error: bool,
    busy: bool,
    legacy_available: bool,
    show_legacy: bool,
    device_picker: Option<bool>,
    ticket: u64,
    preview: Option<PreviewKind>,
    active_stop: Option<Stop>,
    mute_ticket: Option<u64>,
    parked: Option<ParkedSession>,
    telemetry: Arc<LiveTelemetry>,
    listen_started_at: Option<Instant>,
    elapsed_secs: u64,
    input_peak: f32,
    output_peak: f32,
    last_prepare_ms: Option<u64>,
    last_warmup_ms: Option<u64>,
}

impl Drop for Studio {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Studio {
    fn shutdown(&mut self) {
        self.welcome = None;
        self.welcome_seconds = 0;
        if let Some(wait) = self.permission_wait.take() {
            wait.cancel();
        }
        self.hard_stop();
    }
}

fn field(
    window: &mut Window,
    cx: &mut Context<Studio>,
    hint: &'static str,
    default: &'static str,
) -> Entity<InputState> {
    cx.new(|cx| {
        InputState::new(window, cx)
            .placeholder(hint)
            .default_value(default)
    })
}

fn set_input(
    field: &Entity<InputState>,
    text: &str,
    window: &mut Window,
    cx: &mut Context<Studio>,
) {
    field.update(cx, |f, cx| f.set_value(text.to_owned(), window, cx));
}

/// Run blocking model or real-time audio I/O on a dedicated OS thread isolated from GPUI's executor pool.
fn spawn_os_worker<T: Send + 'static>(
    name: &'static str,
    cx: &Context<Studio>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Task<T> {
    let slot = Arc::new(Mutex::new(None));
    let writer = slot.clone();
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let out = work();
            *writer.lock().unwrap() = Some(out);
        })
        .expect("spawn dedicated audio worker thread");
    let exec = cx.background_executor().clone();
    cx.background_spawn(async move {
        loop {
            if let Some(done) = slot.lock().unwrap().take() {
                return done;
            }
            exec.timer(Duration::from_millis(15)).await;
        }
    })
}

impl Studio {
    fn new(settings: Settings, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let driver = Arc::new(SystemAudioDriver::new(settings.engine_config()));
        let studio = Self::with_driver(settings, driver, false, window, cx);
        if !cfg!(test) {
            cx.on_next_frame(window, |s, window, cx| s.setup_audio(true, window, cx));
        }
        studio
    }

    fn with_driver(
        settings: Settings,
        driver: Arc<dyn AudioDriver>,
        auto_scan: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let search = field(window, cx, "搜索音色名称…", "");
        cx.observe(&search, |_, _, cx| cx.notify()).detach();
        let start = field(window, cx, "起点毫秒（如 0）", "0");
        cx.subscribe(&start, |this, _, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                if this.preview == Some(PreviewKind::Reference) {
                    this.hard_stop();
                }
                cx.notify();
            }
        })
        .detach();
        let preferences = Preferences::load(&settings);
        let tier = preferences.selected_tier(driver.supported_tiers());
        let legacy_available = settings
            .vault()
            .is_ok_and(|dir| dir.join("voices.vmv").is_file());
        let mut studio = Self {
            preferences,
            welcome: None,
            welcome_seconds: 0,
            message_timeout: None,
            delete_timeout: None,
            tier,
            permission_wait: None,
            permission_hint: None,
            show_settings: false,
            manual_mic: false,
            manual_output: false,
            scan_id: 0,
            settings,
            driver,
            lib: Library::default(),
            waveform: Vec::new(),
            draft: None,
            mode: Mode::Home,
            run_state: RunState::MicOff,
            prepare_stage: String::new(),
            volume: Volume::new(65),
            effects: EffectsConfig::default(),
            name: field(window, cx, "给音色起个名字（1–28 字）", ""),
            start,
            search,
            password: cx.new(|cx| {
                InputState::new(window, cx)
                    .masked(true)
                    .placeholder("旧版音色库密码")
            }),
            monitor: field(window, cx, "0–100", "65"),
            mics: vec![],
            outputs: vec![],
            mic: None,
            phones: None,
            missing_mic: None,
            missing_phones: None,
            message: String::new(),
            is_error: false,
            busy: false,
            legacy_available,
            show_legacy: false,
            device_picker: None,
            ticket: 0,
            preview: None,
            active_stop: None,
            mute_ticket: None,
            parked: None,
            telemetry: Arc::new(LiveTelemetry::default()),
            listen_started_at: None,
            elapsed_secs: 0,
            input_peak: 0.,
            output_peak: 0.,
            last_prepare_ms: None,
            last_warmup_ms: None,
        };
        studio.restore_local(window, cx);
        if auto_scan {
            studio.scan_devices_bg(false, cx);
        }
        studio
    }

    #[cfg(test)]
    fn is_audio_active(&self) -> bool {
        self.preview.is_some()
            || matches!(self.run_state, RunState::Preparing | RunState::Listening)
    }

    /// Cancel any active stream, preview, or parked muted model and reset to idle.
    fn hard_stop(&mut self) {
        self.ticket += 1;
        self.mute_ticket = None;
        if let Some(stop) = self.active_stop.take() {
            stop.cancel();
        }
        self.lib.stop();
        if let Some(mut parked) = self.parked.take() {
            parked.session.cancel();
        }
        self.preview = None;
        self.prepare_stage.clear();
        self.listen_started_at = None;
        self.elapsed_secs = 0;
        self.input_peak = 0.;
        self.output_peak = 0.;
        if matches!(
            self.run_state,
            RunState::Preparing | RunState::Listening | RunState::Muted
        ) {
            self.run_state = RunState::MicOff;
        }
    }

    // Each prompt owns its timer. Replacing the task cancels the previous deadline.
    fn auto_close(cx: &mut Context<Self>, close: fn(&mut Self, &mut Context<Self>)) -> Task<()> {
        let deadline = cx.background_executor().timer(Duration::from_secs(10));
        cx.spawn(async move |this, cx| {
            deadline.await;
            let _ = this.update(cx, |s, cx| {
                close(s, cx);
                cx.notify();
            });
        })
    }

    fn clear_notice(&mut self) {
        self.message.clear();
        self.is_error = false;
        self.message_timeout = None;
    }

    fn set_notice(&mut self, cx: &mut Context<Self>, msg: impl Into<String>, is_error: bool) {
        self.message_timeout = Some(Self::auto_close(cx, |s, _| s.clear_notice()));
        self.message = msg.into();
        self.is_error = is_error;
    }

    fn scan_devices_bg(&mut self, user_triggered: bool, cx: &mut Context<Self>) {
        self.scan_id += 1;
        let scan_id = self.scan_id;
        let driver = self.driver.clone();
        let worker = cx.background_spawn(async move { driver.list_devices() });
        cx.spawn(async move |this, cx| {
            let (m_res, p_res) = worker.await;
            let _ = this.update(cx, |s, cx| {
                if s.scan_id != scan_id { return; }
                let mics = m_res.unwrap_or_default();
                let outputs = p_res.unwrap_or_default();
                let active = s.preview.is_some() || matches!(s.run_state, RunState::Preparing | RunState::Listening | RunState::Muted);
                let choose = |devices: &[String], previous: Option<&String>, missing: Option<&String>, manual: bool, input: bool| {
                    if let Some(name) = missing.or(previous) {
                        let found = devices.iter().position(|d| d == name);
                        if found.is_none() || active || manual || missing.is_some() {
                            return (found, found.is_none().then(|| name.clone()));
                        }
                    }
                    (default_device(devices, input), None)
                };
                (s.mic, s.missing_mic) = choose(&mics, s.mic.and_then(|i| s.mics.get(i)), s.missing_mic.as_ref(), s.manual_mic, true);
                (s.phones, s.missing_phones) = choose(&outputs, s.phones.and_then(|i| s.outputs.get(i)), s.missing_phones.as_ref(), s.manual_output, false);
                let lost_active = active && (s.missing_mic.is_some() || s.missing_phones.is_some());
                s.mics = mics;
                s.outputs = outputs;
                if lost_active {
                    s.hard_stop();
                    s.run_state = RunState::DeviceLost;
                    s.set_notice(cx,
                        "已选音频设备被移除，已立即停止采集与输出（不会自动切换到扬声器）。请重新选择耳机与麦克风。",
                        true,
                    );
                } else if user_triggered {
                    if s.outputs.is_empty() && s.mics.is_empty() {
                        s.set_notice(cx, "未检测到可用音频设备，请检查设备连接与系统权限。", true);
                    } else if s.missing_mic.is_some() || s.missing_phones.is_some() {
                        s.run_state = RunState::DeviceLost;
                        s.set_notice(cx, "原选定的设备已断开，请重新选择后再手动开始。", true);
                    } else {
                        if matches!(s.run_state, RunState::DeviceLost) {
                            s.run_state = RunState::MicOff;
                        }
                        s.set_notice(cx, "设备列表已更新。", false);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn start_preview(
        &mut self,
        clip: Option<Arc<Clip>>,
        input: bool,
        device: String,
        cx: &mut Context<Self>,
    ) {
        self.hard_stop();
        self.run_state = RunState::MicOff;
        let stop = self.lib.begin();
        self.active_stop = Some(stop.clone());
        let ticket = self.ticket;
        let kind = if clip.is_some() {
            PreviewKind::Reference
        } else if input {
            PreviewKind::Microphone
        } else {
            PreviewKind::TestTone
        };
        self.preview = Some(kind);
        self.output_peak = 0.;
        self.input_peak = 0.;
        let gain = self.volume.get();
        let out_meter = Meter::default();
        let sample_out = out_meter.clone();
        let driver = self.driver.clone();

        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(70))
                    .await;
                let active = this.update(cx, |s, cx| {
                    if s.preview.is_none() || s.ticket != ticket {
                        return false;
                    }
                    if input {
                        s.input_peak = sample_out.take();
                    } else {
                        s.output_peak = sample_out.take();
                    }
                    cx.notify();
                    true
                });
                if !matches!(active, Ok(true)) {
                    break;
                }
            }
        })
        .detach();

        let worker = spawn_os_worker("vm-preview", cx, move || match clip {
            Some(clip) => driver.preview_clip(&clip, &device, gain, stop, out_meter),
            None => driver.test_device(input, &device, gain, stop, out_meter),
        });
        cx.spawn(async move |this, cx| {
            let result = worker.await;
            let _ = this.update(cx, |s, cx| {
                if s.ticket == ticket {
                    s.preview = None;
                    s.active_stop = None;
                    s.output_peak = 0.;
                    s.input_peak = 0.;
                    let done = match kind {
                        PreviewKind::Microphone => "麦克风测试已结束，采集已关闭。",
                        PreviewKind::TestTone => "测试音已播放。没听到声音？请检查输出设备和音量。",
                        PreviewKind::Reference => "参考原音试听结束",
                    };
                    match result {
                        Ok(()) => s.set_notice(cx, done, false),
                        Err(e) => s.set_notice(cx, format!("{e:#}"), true),
                    }
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn start_or_resume_live(
        &mut self,
        reuse_parked: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        ensure!(self.permission_wait.is_none(), "请先完成麦克风授权");
        if !self.driver.is_model_available() {
            bail!(if cfg!(windows) {
                "当前尚未绑定本地实时模型包。请从完整解压的 Voice Mocker 应用目录启动（需包含已校验的 Resources 目录），或通过命令行指定受信模型包路径。"
            } else {
                "当前尚未绑定本地实时模型包。请从完整的 Voice Mocker.app 启动，或通过命令行参数指定模型包路径。"
            });
        }
        let voice = self.lib.current()?.clone();
        let tier = self
            .tier
            .with_context(|| self.unselected_tier_blocker().to_owned())?;
        ensure!(
            self.driver.supported_tiers().contains(&tier),
            "当前设备不支持运算强度「{}」",
            tier.short_label()
        );
        let mic = self
            .mic
            .and_then(|i| self.mics.get(i))
            .context("请在「音频设备」中选择麦克风")?
            .clone();
        let phones = self
            .phones
            .and_then(|i| self.outputs.get(i))
            .context("请在「音频设备」中选择输出设备")?
            .clone();
        if is_virtual_device(&mic) || is_virtual_device(&phones) {
            bail!("禁止将虚拟音频设备用于麦克风采集或耳机监听，请选择实体麦克风与耳机以防回送");
        }

        let initial_perm = self.driver.mic_permission()?;
        if matches!(
            initial_perm,
            MicPermission::Denied | MicPermission::Restricted
        ) {
            self.hard_stop();
            self.run_state = RunState::Failed;
            bail!("{}", initial_perm.recovery_guidance());
        }

        let parked = if reuse_parked {
            self.parked
                .take()
                .filter(|p| p.voice_id == voice.id() && p.tier == tier)
        } else {
            None
        };

        self.hard_stop();
        let stop = self.lib.begin();
        self.active_stop = Some(stop.clone());
        let ticket = self.ticket;
        let volume = self.volume.clone();
        let effects = self.effects;
        let driver = self.driver.clone();
        let telemetry = Arc::new(LiveTelemetry::default());
        telemetry
            .active_steps
            .store(tier.initial_steps(), Ordering::Relaxed);
        self.telemetry = telemetry.clone();
        self.run_state = RunState::Preparing;
        self.prepare_stage = if initial_perm == MicPermission::NotDetermined {
            "首次开启变声需要麦克风权限：请在系统弹窗中点击「允许」（等待期间可随时取消）…".into()
        } else if parked.is_some() {
            "正在重置音频队列并等待首块变声输出…".into()
        } else {
            "正在后台校验本地模型、提取 5 秒音色特征并预热管线（可随时取消）…".into()
        };
        self.message.clear();
        self.is_error = false;

        let in_meter = Meter::default();
        let out_meter = Meter::default();
        let sample_in = in_meter.clone();
        let sample_out = out_meter.clone();
        let poll_telemetry = telemetry.clone();

        // Non-blocking UI telemetry & meter poller. Transitions to `Listening` ONLY
        // after the first converted model output block enters the playback queue.
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(65))
                    .await;
                let keep_going = this.update(cx, |s, cx| {
                    if s.ticket != ticket
                        || !matches!(s.run_state, RunState::Preparing | RunState::Listening)
                    {
                        return false;
                    }
                    if s.run_state == RunState::Preparing
                        && poll_telemetry.listening.load(Ordering::Acquire)
                    {
                        s.run_state = RunState::Listening;
                        s.prepare_stage.clear();
                        s.listen_started_at = Some(Instant::now());
                    }
                    if s.run_state == RunState::Listening {
                        s.input_peak = sample_in.take();
                        s.output_peak = sample_out.take();
                        if let Some(t0) = s.listen_started_at {
                            s.elapsed_secs = t0.elapsed().as_secs();
                        }
                    } else {
                        s.input_peak = 0.;
                        s.output_peak = 0.;
                    }
                    cx.notify();
                    true
                });
                if !matches!(keep_going, Ok(true)) {
                    break;
                }
            }
        })
        .detach();

        // Phase 0 (if NotDetermined): Request system TCC permission asynchronously,
        // then Phase 1: Prepare or reset session on dedicated OS thread off GPUI's pool.
        type PrepOutcome = (
            Box<dyn LiveSession>,
            Option<voice_engine::Preparation>,
            Option<(u64, u64)>,
        );
        let tcc_task = (initial_perm == MicPermission::NotDetermined).then(|| {
            let tcc_driver = driver.clone();
            let tcc_stop = stop.clone();
            spawn_os_worker("vm-tcc-request", cx, move || {
                tcc_driver.request_mic_permission(tcc_stop)
            })
        });
        let bg_exec = cx.background_executor().clone();

        cx.spawn_in(window, async move |this, cx| {
            if let Some(wait_tcc) = tcc_task {
                let perm_res = wait_tcc.await;
                let proceed = this
                    .update(cx, |s, cx| {
                        if s.ticket != ticket || stop.cancelled() {
                            return false;
                        }
                        match perm_res {
                            Ok(MicPermission::Authorized) => {
                                s.prepare_stage =
                                    "麦克风授权已通过 · 正在后台校验本地模型并预热管线（可随时取消）…"
                                        .into();
                                cx.notify();
                                true
                            }
                            Ok(MicPermission::NotDetermined) => {
                                s.active_stop = None;
                                s.prepare_stage.clear();
                                s.run_state = RunState::MicOff;
                                cx.notify();
                                false
                            }
                            Ok(denied @ (MicPermission::Denied | MicPermission::Restricted)) => {
                                s.active_stop = None;
                                s.prepare_stage.clear();
                                s.run_state = RunState::Failed;
                                s.set_notice(cx, denied.recovery_guidance(), true);
                                cx.notify();
                                false
                            }
                            Err(e) => {
                                s.active_stop = None;
                                s.prepare_stage.clear();
                                s.run_state = RunState::Failed;
                                s.set_notice(cx, format!("麦克风权限请求失败：{e:#}"), true);
                                cx.notify();
                                false
                            }
                        }
                    })
                    .unwrap_or(false);
                if !proceed {
                    if let Some(mut p) = parked {
                        p.session.cancel();
                    }
                    return;
                }
            }

            let prep_stop = stop.clone();
            let prep_driver = driver.clone();
            let voice_for_prep = voice.clone();
            let prep_slot = Arc::new(Mutex::new(None));
            let prep_writer = prep_slot.clone();
            std::thread::Builder::new()
                .name("vm-prepare".into())
                .spawn(move || {
                    let out: Result<PrepOutcome> = if let Some(mut p) = parked {
                        p.session
                            .reset_for_resume(prep_stop, tier)
                            .map(|()| (p.session, None, None))
                    } else {
                        prep_driver
                            .prepare_session(&voice_for_prep, tier, prep_stop)
                            .map(|prepared| {
                                (
                                    prepared.session,
                                    prepared.preparation,
                                    Some((prepared.prepare_ms, prepared.warmup_ms)),
                                )
                            })
                    };
                    *prep_writer.lock().unwrap() = Some(out);
                })
                .expect("spawn vm-prepare thread");
            let prep_res = loop {
                if let Some(done) = prep_slot.lock().unwrap().take() {
                    break done;
                }
                bg_exec.timer(Duration::from_millis(15)).await;
            };
            let maybe_session = this
                .update(cx, |s, cx| -> Option<Box<dyn LiveSession>> {
                    if s.ticket != ticket || stop.cancelled() {
                        if let Ok((mut sess, _, _)) = prep_res {
                            sess.cancel();
                        }
                        return None;
                    }
                    match prep_res {
                        Ok((sess, preparation, timings)) => {
                            if let Some((p_ms, w_ms)) = timings {
                                s.last_prepare_ms = Some(p_ms);
                                s.last_warmup_ms = Some(w_ms);
                            }
                            if let Some(prep) = preparation {
                                // Best-effort encrypted feature cache commit if vault unlocked & unchanged.
                                let _ = prep.commit(&mut s.lib);
                            }
                            s.prepare_stage =
                                "模型就绪 · 正在采集首段 240 ms 并等待首块变声结果进入耳机…".into();
                            cx.notify();
                            Some(sess)
                        }
                        Err(e) => {
                            s.active_stop = None;
                            s.prepare_stage.clear();
                            if stop.cancelled() {
                                s.run_state = RunState::MicOff;
                            } else {
                                s.run_state = RunState::Failed;
                                s.set_notice(cx, format!("模型准备失败：{e}"), true);
                            }
                            cx.notify();
                            None
                        }
                    }
                })
                .ok()
                .flatten();

            let Some(mut session) = maybe_session else {
                return;
            };

            // Phase 2: Stream continuous mic -> local model -> headphones on dedicated background worker.
            let live_stop = stop.clone();
            let req = LiveRequest {
                effects,
                mic,
                phones,
                volume,
                tier,
                input_meter: in_meter,
                output_meter: out_meter,
                telemetry,
                stop: live_stop,
            };
            let (slot_tx, slot_rx) = {
                let s = Arc::new(Mutex::new(None));
                (s.clone(), s)
            };
            std::thread::Builder::new()
                .name("vm-live-audio".into())
                .spawn(move || {
                    let outcome = driver.run_live(&mut *session, req);
                    *slot_tx.lock().unwrap() = Some((session, outcome));
                })
                .expect("spawn vm-live-audio thread");
            let (mut finished_session, outcome) = loop {
                if let Some(done) = slot_rx.lock().unwrap().take() {
                    break done;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(15))
                    .await;
            };
            let _ = this.update(cx, |s, cx| {
                // Park the warm model only after a clean mute. A fault that raced with the
                // mute (device unplugged, overload) must still be reported below.
                let muted = s.mute_ticket == Some(ticket);
                if muted {
                    s.mute_ticket = None;
                }
                if muted
                    && s.run_state == RunState::Muted
                    && matches!(outcome, Ok((LiveStopReason::Cancelled, _)))
                {
                    s.parked = Some(ParkedSession {
                        voice_id: voice.id(),
                        tier,
                        session: finished_session,
                    });
                    cx.notify();
                    return;
                }
                finished_session.cancel();
                if s.ticket != ticket {
                    return;
                }
                s.active_stop = None;
                s.prepare_stage.clear();
                s.listen_started_at = None;
                s.input_peak = 0.;
                s.output_peak = 0.;

                match outcome {
                    Ok((LiveStopReason::Cancelled | LiveStopReason::InputCompleted, _)) => {
                        s.run_state = RunState::MicOff;
                    }
                    Ok((LiveStopReason::DeviceLost(reason), _)) => {
                        s.run_state = RunState::DeviceLost;
                        s.set_notice(cx,
                            format!(
                                "{reason}。已立即停流且不会自动切换至扬声器，请重新连接并选择耳机后手动开始。"
                            ),
                            true,
                        );
                        s.scan_devices_bg(false, cx);
                    }
                    Ok((LiveStopReason::InputOverflow, _)) => {
                        s.run_state = RunState::Overloaded;
                        let steps = s.telemetry.active_steps.load(Ordering::Relaxed);
                        let msg = format!("录音环形缓冲溢出，已停止采集。{}", s.overload_guidance(steps));
                        s.set_notice(cx, msg, true);
                    }
                    Ok((LiveStopReason::InputInvalid, _)) => {
                        s.run_state = RunState::Failed;
                        s.set_notice(cx,
                            "麦克风输入出现异常采样值（非有限浮点数），已保护停流。请检查麦克风采样格式或重新连接设备后再手动点击「开始变声」恢复。",
                            true,
                        );
                    }
                    Ok((LiveStopReason::Overloaded { steps, .. }, _)) => {
                        s.run_state = RunState::Overloaded;
                        let msg = format!(
                            "算力过载，已停止采集。{}",
                            s.overload_guidance(steps)
                        );
                        s.set_notice(cx, msg, true);
                    }
                    Err(e) => {
                        let text = format!("{e:#}");
                        if text.contains("设备不存在") || text.contains("断开") {
                            s.run_state = RunState::DeviceLost;
                            s.scan_devices_bg(false, cx);
                        } else {
                            s.run_state = RunState::Failed;
                        }
                        s.set_notice(cx, text, true);
                    }
                }
                cx.notify();
            });
        })
        .detach();

        Ok(())
    }

    /// Persist monitor level to the selected voice without stopping or discarding an active/muted session.
    fn update_levels_preserving_session(
        &mut self,
        monitor_level: u8,
        notice: String,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        let Some(v) = self.lib.selected() else {
            self.set_notice(cx, notice, false);
            return;
        };
        let meeting = v.levels().1;
        if !v.saved() {
            if let Err(e) = self.lib.levels(monitor_level, meeting) {
                self.set_notice(cx, e.to_string(), true);
            } else {
                self.set_notice(cx, notice, false);
            }
            return;
        }
        self.busy = true;
        let mut lib = std::mem::take(&mut self.lib);
        let worker = cx.background_spawn(async move {
            let result = lib.levels(monitor_level, meeting);
            (lib, result)
        });
        cx.spawn_in(window, async move |this, cx| {
            let (lib, result) = worker.await;
            let _ = this.update(cx, |s, cx| {
                s.lib = lib;
                s.busy = false;
                match result {
                    Ok(()) => s.set_notice(cx, notice, false),
                    Err(e) => s.set_notice(cx, e.to_string(), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn restore_local(&mut self, window: &Window, cx: &mut Context<Self>) {
        if let Ok(dir) = self.settings.vault()
            && dir.join("local/voices.vmv").is_file()
        {
            self.change("", window, cx, move |lib| lib.open_local(&dir));
        }
    }

    // Move the vault (including its file lock) to a single worker; no UI-thread Argon2 KDF.
    fn change(
        &mut self,
        notice: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
        job: impl FnOnce(&mut Library) -> Result<()> + Send + 'static,
    ) {
        self.hard_stop();
        self.run_state = RunState::MicOff;
        self.busy = true;
        let was_locked = !self.lib.persistent();
        let mut lib = std::mem::take(&mut self.lib);
        let worker = cx.background_spawn(async move {
            let result = job(&mut lib);
            (lib, result)
        });
        cx.spawn_in(window, async move |this, cx| {
            let (lib, result) = worker.await;
            let _ = this.update_in(cx, |s, window, cx| {
                s.lib = lib;
                s.busy = false;
                match result {
                    Ok(()) => {
                        s.mode = Mode::Home;
                        s.draft = None;
                        s.show_legacy = false;
                        s.set_notice(cx, notice, false);
                        set_input(&s.search, "", window, cx);
                        s.waveform.clear();
                        if let Some(v) = s.lib.selected() {
                            let clip = v.clip();
                            let samples = clip.samples();
                            s.waveform
                                .extend(samples.chunks(samples.len().div_ceil(40)).map(|block| {
                                    block.iter().fold(0_f32, |peak, x| peak.max(x.abs())).sqrt()
                                }));
                            let (m, _) = v.levels();
                            s.volume.set(m);
                            set_input(&s.monitor, &m.to_string(), window, cx);
                        }
                        if was_locked && let Some((mic, output)) = s.lib.devices() {
                            if !s.manual_mic {
                                s.mic = s.mics.iter().position(|d| d == mic);
                                s.missing_mic = s.mic.is_none().then(|| mic.to_owned());
                                s.manual_mic = true;
                            }
                            if !s.manual_output {
                                s.phones = s.outputs.iter().position(|d| d == output);
                                s.missing_phones = s.phones.is_none().then(|| output.to_owned());
                                s.manual_output = true;
                            }
                        }
                    }
                    Err(e) => s.set_notice(cx, e.to_string(), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn pick(&mut self, replace: bool, window: &Window, cx: &mut Context<Self>) {
        self.hard_stop();
        self.run_state = RunState::MicOff;
        self.busy = true;
        let prompt = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("选择至少 5 秒的 WAV 参考录音".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let selected = prompt.await;
            let result = cx
                .background_spawn(async move || -> Result<Option<Draft>> {
                    let Some(paths) = selected?? else {
                        return Ok(None);
                    };
                    let path = paths.first().context("没有选择文件")?;
                    let file_name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "参考录音.wav".into());
                    let stem_suggestion: String = path
                        .file_stem()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let recording = Recording::open(path)?;
                    let max_start_ms = recording.max_start_ms()?;
                    Ok(Some(Draft {
                        file_name,
                        stem_suggestion,
                        recording,
                        max_start_ms,
                        replace,
                    }))
                }())
                .await;
            let _ = this.update_in(cx, |s, window, cx| {
                s.busy = false;
                match result {
                    Ok(Some(draft)) => {
                        let name = s.lib.available_name(&draft.stem_suggestion);
                        set_input(&s.name, &name, window, cx);
                        s.draft = Some(draft);
                        s.device_picker = None;
                        s.message.clear();
                        s.is_error = false;
                        set_input(&s.start, "0", window, cx);
                    }
                    Ok(None) => {
                        // Cancelled file picker: keep previous state and previous voice selection untouched.
                    }
                    Err(e) => s.set_notice(cx, e.to_string(), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn draft_clip(&mut self, cx: &App) -> Result<Clip> {
        let d = self.draft.as_mut().context("请先选择 WAV 参考录音")?;
        let ms: u32 = self
            .start
            .read(cx)
            .value()
            .trim()
            .parse()
            .context("片段起点请输入有效的非负毫秒整数")?;
        d.recording.extract_clip(ms)
    }

    fn take_password(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Zeroizing<String> {
        let password = Zeroizing::new(self.password.read(cx).value().to_string());
        self.password = cx.new(|cx| {
            InputState::new(window, cx)
                .masked(true)
                .placeholder("旧版音色库密码")
        });
        password
    }

    fn act(&mut self, cmd: Command, window: &mut Window, cx: &mut Context<Self>) -> Result<()> {
        use Command::*;
        if self.busy
            && !matches!(
                cmd,
                CloseWelcome | DismissMessage | StopLive | Mute | CancelPrepare | StopPreview
            )
        {
            return Ok(());
        }
        match cmd {
            CloseWelcome => self.close_welcome(cx),
            DismissMessage => self.clear_notice(),
            ToggleSettings => {
                self.show_settings = !self.show_settings;
                self.device_picker = None;
                if !self.show_settings && self.show_legacy {
                    self.show_legacy = false;
                    self.take_password(window, cx);
                }
            }
            TestDevice(input) => {
                ensure!(
                    !matches!(
                        self.run_state,
                        RunState::Listening | RunState::Preparing | RunState::Muted
                    ),
                    "请先停止变声"
                );
                let device = if input {
                    ensure!(self.permission_wait.is_none(), "请先完成麦克风授权");
                    let permission = self.driver.mic_permission()?;
                    ensure!(
                        permission == MicPermission::Authorized,
                        "{}",
                        permission.recovery_guidance()
                    );
                    self.mic
                        .and_then(|i| self.mics.get(i))
                        .context("请先选择麦克风")?
                } else {
                    ensure!(self.volume.get() > 0, "请先调高监听音量");
                    self.phones
                        .and_then(|i| self.outputs.get(i))
                        .context("请先选择输出设备")?
                }
                .clone();
                ensure!(!is_virtual_device(&device), "请使用实体设备测试");
                self.message.clear();
                self.start_preview(None, input, device, cx);
            }
            Effect(action) => self.change_effects(action)?,
            ToggleDevices(input) => {
                self.device_picker = (self.device_picker != Some(input)).then_some(input);
                if self.device_picker.is_some() && self.permission_wait.is_none() {
                    self.scan_devices_bg(false, cx);
                }
            }
            ToggleLegacy => {
                self.show_legacy = !self.show_legacy;
                if !self.show_legacy {
                    self.take_password(window, cx);
                }
            }
            ImportLegacy => {
                let dir = self.settings.vault()?;
                let password = self.take_password(window, cx);
                self.change(
                    "旧版音色已导入，原库保持不变。",
                    window,
                    cx,
                    move |lib| lib.import_legacy(&dir, &password),
                );
            }
            Pick(replace) => self.pick(replace, window, cx),
            ShiftStart(delta_ms) => {
                if let Some(d) = &self.draft {
                    let current: i64 = self.start.read(cx).value().trim().parse().unwrap_or(0);
                    let next = (current + i64::from(delta_ms)).clamp(0, i64::from(d.max_start_ms));
                    set_input(&self.start, &next.to_string(), window, cx);
                }
            }
            Cancel => {
                self.hard_stop();
                self.draft = None;
                self.take_password(window, cx);
                self.mode = Mode::Home;
                self.delete_timeout = None;
                self.clear_notice();
            }
            Select(id) => {
                let was_active = matches!(
                    self.run_state,
                    RunState::Preparing | RunState::Listening | RunState::Muted
                );
                let msg = if was_active {
                    "已切换音色并停止旧监听会话 · 请确认后手动点击开始变声"
                } else {
                    ""
                };
                self.change(msg, window, cx, move |lib| lib.select(id));
            }
            Save(save) => {
                let clip = self.draft_clip(cx)?;
                let name = self.name.read(cx).value().to_string();
                let replace = self.draft.as_ref().unwrap().replace;
                let dir = if save && !self.lib.persistent() {
                    Some(self.settings.vault()?)
                } else {
                    None
                };
                let msg = if replace {
                    "参考音片段已更新"
                } else {
                    ""
                };
                self.change(msg, window, cx, move |lib| {
                    if let Some(dir) = dir {
                        lib.open_local(&dir)?;
                    }
                    if replace {
                        lib.replace(clip)
                    } else {
                        lib.add(&name, clip, save).map(|_| ())
                    }
                });
            }
            Rename => {
                self.hard_stop();
                self.run_state = RunState::MicOff;
                let current_name = self.lib.current()?.name().to_owned();
                set_input(&self.name, &current_name, window, cx);
                self.mode = Mode::Rename;
            }
            ApplyName => {
                let name = self.name.read(cx).value().to_string();
                self.change("音色名称已更新", window, cx, move |lib| {
                    lib.rename(&name)
                });
            }
            Delete => {
                self.hard_stop();
                self.run_state = RunState::MicOff;
                self.mode = Mode::Delete;
                self.delete_timeout = Some(Self::auto_close(cx, |s, _| {
                    if s.mode == Mode::Delete {
                        s.mode = Mode::Home;
                    }
                }));
            }
            Confirm(id) => {
                if self.mode != Mode::Delete || self.lib.current()?.id() != id {
                    return Ok(());
                }
                self.delete_timeout = None;
                self.mode = Mode::Home;
                self.change(
                    "已移除该音色的 5 秒参考片段（不会删除您的原始 WAV 文件）",
                    window,
                    cx,
                    move |lib| lib.delete(id),
                );
            }
            AdjustVolume(delta) => {
                let next = (i16::from(self.volume.get()) + delta).clamp(0, 100) as u8;
                self.volume.set(next);
                set_input(&self.monitor, &next.to_string(), window, cx);
                if let Some(v) = self.lib.selected()
                    && !v.saved()
                {
                    let meeting = v.levels().1;
                    let _ = self.lib.levels(next, meeting);
                }
            }
            ApplyLevels => {
                let m: u8 = self
                    .monitor
                    .read(cx)
                    .value()
                    .trim()
                    .parse()
                    .context("监听音量请输入 0–100 的整数")?;
                if m > 100 {
                    bail!("监听音量请输入 0–100 的整数");
                }
                self.volume.set(m);
                let msg = match self.run_state {
                    RunState::Preparing | RunState::Listening => {
                        format!("实时监听音量已调整为 {m}%")
                    }
                    RunState::Muted => {
                        format!(
                            "监听音量已更新为 {m}% · 当前保持已静音状态，需手动点击「恢复监听」才恢复采集"
                        )
                    }
                    _ => format!("监听音量已设为 {m}%"),
                };
                self.update_levels_preserving_session(m, msg, window, cx);
            }
            SelectTier(tier) => {
                ensure!(
                    self.driver.supported_tiers().contains(&tier),
                    "当前设备不支持运算强度「{}」",
                    tier.short_label()
                );
                let was_active = matches!(
                    self.run_state,
                    RunState::Preparing | RunState::Listening | RunState::Muted
                );
                self.hard_stop();
                self.tier = Some(tier);
                self.remember_tier(tier, cx);
                if matches!(self.run_state, RunState::Overloaded | RunState::Failed) {
                    self.run_state = RunState::MicOff;
                }
                if was_active {
                    self.set_notice(
                        cx,
                        format!(
                            "运算强度已切换至「{}」，监听已停止。请重新点击「开始变声」。",
                            tier.label()
                        ),
                        false,
                    );
                }
            }
            Remember => {
                let mic = self
                    .mic
                    .and_then(|i| self.mics.get(i))
                    .context("请先选择麦克风")?
                    .clone();
                let phones = self
                    .phones
                    .and_then(|i| self.outputs.get(i))
                    .context("请先选择耳机输出")?
                    .clone();
                self.change(
                    "已加密记住当前麦克风与耳机组合",
                    window,
                    cx,
                    move |lib| lib.remember_devices(mic, phones),
                );
            }
            Scan => {
                self.setup_audio(false, window, cx);
            }
            Mic(i) => {
                let was_active = matches!(
                    self.run_state,
                    RunState::Preparing | RunState::Listening | RunState::Muted
                );
                self.hard_stop();
                self.device_picker = None;
                self.manual_mic = true;
                self.mic = Some(i);
                self.missing_mic = None;
                if matches!(self.run_state, RunState::DeviceLost) && self.missing_phones.is_none() {
                    self.run_state = RunState::MicOff;
                }
                if was_active {
                    self.set_notice(
                        cx,
                        "更换麦克风已停止当前采集，请确认后重新点击开始。",
                        false,
                    );
                }
            }
            Phones(i) => {
                let was_active = matches!(
                    self.run_state,
                    RunState::Preparing | RunState::Listening | RunState::Muted
                );
                self.hard_stop();
                self.device_picker = None;
                self.manual_output = true;
                self.phones = Some(i);
                self.missing_phones = None;
                if matches!(self.run_state, RunState::DeviceLost) && self.missing_mic.is_none() {
                    self.run_state = RunState::MicOff;
                }
                if was_active {
                    self.set_notice(
                        cx,
                        "更换输出设备已停止当前会话，请确认后重新点击开始。",
                        false,
                    );
                }
            }
            Preview => {
                let phones = self
                    .phones
                    .and_then(|i| self.outputs.get(i))
                    .context("请在「音频设备」中选择试听输出")?
                    .clone();
                let clip = if self.draft.is_some() {
                    Arc::new(self.draft_clip(cx)?)
                } else {
                    self.lib.current()?.clip()
                };
                self.set_notice(cx, "正在试听 5 秒参考原音 · 麦克风未开启", false);
                self.start_preview(Some(clip), false, phones, cx);
            }
            StopPreview => {
                self.hard_stop();
                self.set_notice(cx, "已停止测试或试听", false);
            }
            Start => {
                self.start_or_resume_live(false, window, cx)?;
            }
            Resume => {
                self.start_or_resume_live(true, window, cx)?;
            }
            CancelPrepare => {
                self.hard_stop();
                self.run_state = RunState::MicOff;
                self.set_notice(cx, "已取消模型准备 · 麦克风未开启", false);
            }
            StopLive => {
                self.hard_stop();
                self.run_state = RunState::MicOff;
                self.set_notice(cx, "已停止实时变声并释放音频设备", false);
            }
            Mute => {
                if matches!(self.run_state, RunState::Listening | RunState::Preparing) {
                    let active_ticket = self.ticket;
                    self.mute_ticket = Some(active_ticket);
                    if let Some(stop) = self.active_stop.take() {
                        stop.cancel();
                    }
                    self.lib.stop();
                    self.run_state = RunState::Muted;
                    self.prepare_stage.clear();
                    self.listen_started_at = None;
                    self.input_peak = 0.;
                    self.output_peak = 0.;
                    self.set_notice(cx,
                        "已立即静音：麦克风采集已停止，待播队列已清空。需手动点击「恢复监听」才重新采集。",
                        false,
                    );
                }
            }
        }
        Ok(())
    }

    fn button(
        cx: &Context<Self>,
        id: impl Into<ElementId>,
        label: impl Into<SharedString>,
        cmd: Command,
    ) -> Button {
        Button::new(id)
            .label(label)
            .on_click(cx.listener(move |s, _, window, cx| {
                if let Err(e) = s.act(cmd, window, cx) {
                    s.set_notice(cx, format!("{e:#}"), true);
                }
                cx.notify();
            }))
    }

    fn status_presentation(&self, cx: &App) -> (&'static str, String, Hsla, Hsla) {
        let theme = cx.theme();
        match self.run_state {
            RunState::MicOff if self.preview == Some(PreviewKind::Microphone) => (
                "● 正在测试麦克风",
                "请说话，观察下方电平。5 秒后自动停止。".into(),
                theme.green.alpha(0.18),
                theme.green,
            ),
            RunState::MicOff => (
                "● 麦克风已关闭",
                if self.permission_wait.is_some() {
                    "请在系统弹窗中允许使用麦克风".into()
                } else if self.preview == Some(PreviewKind::TestTone) {
                    "正在播放测试音".into()
                } else if self.preview == Some(PreviewKind::Reference) {
                    "正在试听参考音".into()
                } else {
                    "仅在本机处理".into()
                },
                theme.muted,
                theme.foreground,
            ),
            RunState::Preparing => (
                "◐ 正在准备",
                if self.prepare_stage.is_empty() {
                    "正在校验模型与预热…".into()
                } else {
                    self.prepare_stage.clone()
                },
                theme.primary.alpha(0.16),
                theme.primary,
            ),
            RunState::Listening => {
                let mins = self.elapsed_secs / 60;
                let secs = self.elapsed_secs % 60;
                (
                    "● 正在监听",
                    format!(
                        "本地变声中 · {} · 仅耳机输出 · {mins:02}:{secs:02}",
                        self.tier_summary()
                    ),
                    theme.green.alpha(0.18),
                    theme.green,
                )
            }
            RunState::Muted => (
                "❚❚ 已静音",
                "麦克风采集与耳机输出均已切断，待播缓冲已清空 · 不会自动恢复".into(),
                theme.yellow.alpha(0.20),
                theme.foreground,
            ),
            RunState::DeviceLost => (
                "✕ 设备断开",
                "音频设备已断开或移除 · 已立即停流且不切扬声器".into(),
                theme.red.alpha(0.18),
                theme.red,
            ),
            RunState::Overloaded => (
                "⚠ 负载或缓冲超限",
                self.overload_guidance(self.telemetry.active_steps.load(Ordering::Relaxed)),
                theme.red.alpha(0.18),
                theme.red,
            ),
            RunState::Failed => (
                "✕ 运行受阻",
                "准备或权限校验未通过 · 麦克风保持关闭".into(),
                theme.red.alpha(0.18),
                theme.red,
            ),
        }
    }

    fn overload_guidance(&self, steps: u8) -> String {
        let supported = self.driver.supported_tiers();
        let lower = [RealtimeTier::LowLatency4, RealtimeTier::Emergency2]
            .into_iter()
            .find(|t| t.initial_steps() < steps && supported.contains(t));
        match lower {
            Some(t) => format!(
                "建议在音频设置中将运算强度调至「{}」，再手动开始变声。",
                t.short_label()
            ),
            None => "请关闭占用显卡或 CPU 的高负载程序，再手动开始变声。".into(),
        }
    }

    fn has_step_reduction_tiers(&self) -> bool {
        self.driver
            .supported_tiers()
            .iter()
            .any(|t| *t != RealtimeTier::Standard10)
    }

    fn unselected_tier_blocker(&self) -> &'static str {
        "当前设备没有可用的运算强度档位"
    }

    fn tier_summary(&self) -> String {
        match self.tier {
            Some(tier) => format!("运算强度 {}", tier.label()),
            None => "暂无可用档位".into(),
        }
    }

    fn tier_tradeoff_copy(&self) -> String {
        match self.tier {
            None => self.unselected_tier_blocker().into(),
            Some(tier) => tier.tradeoff_note().into(),
        }
    }

    fn start_blocker(&self) -> Option<&'static str> {
        if self.busy {
            return Some("正在处理本地音色库操作，请稍候…");
        }
        if self.draft.is_some() {
            return Some("请先完成或取消上方的参考音片段导入");
        }
        if self.lib.selected().is_none() {
            return Some("导入参考音后即可开始变声");
        }
        if !self.driver.is_model_available() {
            return Some("无法开始：未配置受信任的本地模型包（当前仅支持管理与试听参考音）");
        }
        if self.permission_wait.is_some() {
            return Some("请先完成麦克风授权");
        }
        if self.permission_hint.is_some() {
            return Some("允许使用麦克风后，请点击「刷新设备」");
        }
        if self.mic.is_none() && self.phones.is_none() {
            return Some("无法开始：请在「音频设备」中选择麦克风和耳机");
        }
        if self.mic.is_none() {
            return Some("无法开始：请选择麦克风输入设备");
        }
        if self.phones.is_none() {
            return Some("无法开始：请明确选择耳机输出设备（避免外放啸叫）");
        }
        if self.tier.is_none() {
            return Some(self.unselected_tier_blocker());
        }
        None
    }
}

fn icon(name: &str) -> Icon {
    Icon::default().path(format!("icons/{name}.svg"))
}

fn brand(size: f32) -> impl IntoElement {
    static LOGO: std::sync::OnceLock<Arc<Image>> = std::sync::OnceLock::new();
    let logo = LOGO.get_or_init(|| {
        Arc::new(Image::from_bytes(
            ImageFormat::Png,
            include_bytes!("../resources/brand.png").to_vec(),
        ))
    });
    img(logo.clone()).size(px(size)).rounded(px(size * 0.23))
}

fn apply_palette(cx: &mut App) {
    Theme::update(cx, |theme| {
        let dark = theme.is_dark();
        let color = |light, night| Hsla::from(rgb(if dark { night } else { light }));
        theme.colors.primary = color(0x6244de, 0x785af5);
        theme.colors.primary_hover = color(0x5432ce, 0x8469fc);
        theme.colors.primary_active = color(0x4423b6, 0x6445da);
        theme.colors.primary_foreground = rgb(0xffffff).into();
        theme.colors.button_primary = theme.colors.primary;
        theme.colors.button_primary_foreground = theme.colors.primary_foreground;
        theme.colors.button_primary_hover = theme.colors.primary_hover;
        theme.colors.button_primary_active = theme.colors.primary_active;
        theme.colors.ring = color(0x927afa, 0xb4a2ff);
        theme.colors.foreground = color(0x1b1b37, 0xf3f2ff);
        theme.colors.background = color(0xffffff, 0x202033);
        theme.colors.muted_foreground = color(0x63647d, 0xb3b3cc);
        theme.colors.muted = color(0xf0eff9, 0x303049);
        theme.colors.border = color(0xe4e4f1, 0x373752);
        theme.radius = px(9.);
        theme.radius_lg = px(16.);
    });
}

fn row() -> Div {
    div().flex().flex_row().flex_wrap().gap_2().items_center()
}

fn stack() -> Div {
    div().flex().flex_col().gap_2()
}

fn card(cx: &App) -> Div {
    stack()
        .p_4()
        .gap_3()
        .rounded(px(18.))
        .border_1()
        .border_color(cx.theme().border)
        .bg(cx.theme().background)
}

fn render_meter(label: &'static str, peak: f32, active: bool, cx: &App) -> Div {
    let clamped = if active { peak.clamp(0., 1.) } else { 0. };
    let visual = clamped.sqrt();
    let pct = (clamped * 100.).round() as u32;
    let fill_color = if clamped > 0.88 {
        cx.theme().red
    } else if clamped > 0.01 {
        cx.theme().primary
    } else {
        cx.theme().muted_foreground.alpha(0.25)
    };
    div()
        .flex_1()
        .min_w(px(210.))
        .flex()
        .flex_col()
        .gap_1()
        .child(
            row().justify_between().text_xs().child(label).child(
                div()
                    .text_color(cx.theme().muted_foreground)
                    .child(if active && pct > 0 {
                        format!("{pct}%")
                    } else {
                        "0% · 静默".into()
                    }),
            ),
        )
        .child(
            div()
                .w_full()
                .h(px(8.))
                .rounded_full()
                .bg(cx.theme().muted)
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(relative(visual))
                        .rounded_full()
                        .bg(fill_color),
                ),
        )
}

impl Render for Studio {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        use Command::*;
        let btn = |id: &'static str, label: &'static str, cmd| Self::button(cx, id, label, cmd);
        let is_live_or_prep = matches!(self.run_state, RunState::Preparing | RunState::Listening);

        // 1. Top status banner (always visible, text + symbol + tint).
        let (badge_text, status_detail, badge_bg, badge_fg) = self.status_presentation(cx);
        let top_bar = row()
            .px_5()
            .py_2()
            .justify_between()
            .child(
                row()
                    .gap_3()
                    .child(
                        div()
                            .id("top-status-badge")
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(badge_bg)
                            .text_color(badge_fg)
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(badge_text)
                            .test_support(),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(cx.theme().muted_foreground)
                            .child(status_detail),
                    ),
            )
            .child(
                btn(
                    "toggle-settings",
                    if self.show_settings {
                        "收起设置"
                    } else {
                        "音频设置"
                    },
                    ToggleSettings,
                )
                .icon(icon("sliders-horizontal"))
                .ghost(),
            );
        let mut workspace = stack().px_5().pt_1().pb_4().gap_3().text_sm();

        if self.busy {
            workspace = workspace.child(
                div()
                    .p_2p5()
                    .rounded_lg()
                    .bg(cx.theme().muted)
                    .text_xs()
                    .child("正在载入音色…"),
            );
        }

        if !self.message.is_empty() {
            let border = if self.is_error {
                cx.theme().red.alpha(0.55)
            } else {
                cx.theme().border
            };
            let bg = if self.is_error {
                cx.theme().red.alpha(0.10)
            } else {
                cx.theme().muted
            };
            workspace = workspace.child(
                div()
                    .id("status-alert")
                    .p_2p5()
                    .rounded_lg()
                    .border_1()
                    .border_color(border)
                    .bg(bg)
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().text_xs().child(self.message.clone()))
                    .child(
                        btn("dismiss-msg", "关闭提示", DismissMessage)
                            .small()
                            .ghost(),
                    )
                    .test_support(),
            );
        }

        if let Some(hint) = &self.permission_hint {
            workspace = workspace.child(
                div()
                    .id("permission-hint")
                    .text_sm()
                    .text_color(cx.theme().red)
                    .child(hint.clone())
                    .test_support(),
            );
        }
        if let Some(out_name) = self.phones.and_then(|i| self.outputs.get(i))
            && has_speaker_echo_risk(out_name)
        {
            workspace = workspace.child(
                div()
                    .id("echo-warning")
                    .p_2p5()
                    .rounded_lg()
                    .border_1()
                    .border_color(cx.theme().yellow.alpha(0.7))
                    .bg(cx.theme().yellow.alpha(0.14))
                    .text_xs()
                    .child(format!("「{out_name}」可能产生回声，请留意外放音量。"))
                    .test_support(),
            );
        }

        // Card A: 我的音色 (Empty state / Import draft / Voice collection)
        let mut voice_card = card(cx);
        if let Some(d) = &self.draft {
            let cur_ms: u32 = self.start.read(cx).value().trim().parse().unwrap_or(0);
            let start_s = cur_ms as f64 / 1000.0;
            let end_s = start_s + 5.0;

            voice_card = voice_card
                .child(
                    row()
                        .justify_between()
                        .child(div().font_weight(FontWeight::SEMIBOLD).child(if d.replace {
                            "替换参考音"
                        } else {
                            "导入参考音"
                        }))
                        .child(
                            row()
                                .child(btn("pick-other", "换一个 WAV", Pick(d.replace)).small())
                                .child(btn("cancel", "取消", Cancel).small()),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(cx.theme().muted_foreground)
                        .child(format!(
                            "{}   ·   {:.2} – {:.2} 秒   ·   起点上限 {} 毫秒",
                            d.file_name, start_s, end_s, d.max_start_ms
                        )),
                )
                .child(
                    row()
                        .child(div().text_xs().child("起点（毫秒）"))
                        .child(btn("start-minus", "-500ms", ShiftStart(-500)).small())
                        .child(
                            div()
                                .w(px(130.))
                                .child(Input::new(&self.start).id("start-ms")),
                        )
                        .child(btn("start-plus", "+500ms", ShiftStart(500)).small())
                        .child(if self.preview == Some(PreviewKind::Reference) {
                            btn("stop-preview", "■ 停止试听", StopPreview)
                                .small()
                                .danger()
                        } else {
                            btn("preview", "试听片段", Preview)
                                .icon(icon("play"))
                                .small()
                        }),
                );

            if !d.replace {
                voice_card = voice_card.child(
                    row().child(div().text_sm().child("音色名称")).child(
                        div()
                            .flex_1()
                            .min_w(px(180.))
                            .child(Input::new(&self.name).id("draft-name")),
                    ),
                );
            }

            if d.replace {
                voice_card = voice_card.child(
                    row()
                        .child(btn("replace", "确认替换片段（不可撤销）", Save(false)).danger())
                        .child(
                            div()
                                .text_xs()
                                .text_color(cx.theme().muted_foreground)
                                .child("替换后旧特征缓存会一并清除，原 WAV 文件不受影响。"),
                        ),
                );
            } else {
                voice_card = voice_card.child(
                    row()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .text_color(cx.theme().muted_foreground)
                                .child("仅保存所选的 5 秒片段"),
                        )
                        .child(
                            row()
                                .child(btn("once", "仅本次使用", Save(false)).ghost())
                                .child(btn("save", "保存并使用", Save(true)).primary()),
                        ),
                );
            }
        } else if let Some(v) = self.lib.selected() {
            let total_voices = self.lib.search("").count();
            match self.mode {
                Mode::Delete => {
                    voice_card = voice_card
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(format!("确认删除音色「{}」？", v.name())),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(cx.theme().muted_foreground)
                                .child("将移除本机保存的 5 秒参考片段与音量配置，无法撤销；不会删除您的原始 WAV 文件。"),
                        )
                        .child(
                            row()
                                .child(btn("confirm", "确认删除", Confirm(v.id())).danger())
                                .child(btn("cancel", "取消", Cancel)),
                        );
                }
                Mode::Rename => {
                    voice_card = voice_card
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child("修改音色名称"),
                        )
                        .child(Input::new(&self.name).id("new-name"))
                        .child(
                            row()
                                .child(btn("rename-ok", "保存名称", ApplyName).primary())
                                .child(btn("cancel", "取消", Cancel)),
                        );
                }
                Mode::Home => {
                    let mut header = row()
                        .justify_between()
                        .child(
                            row()
                                .child(div().font_weight(FontWeight::SEMIBOLD).child("我的音色"))
                                .child(
                                    div()
                                        .px_2()
                                        .py_0p5()
                                        .rounded_full()
                                        .bg(cx.theme().muted)
                                        .text_xs()
                                        .child(format!("{total_voices} 个")),
                                ),
                        )
                        .child(
                            btn("add", "导入参考音", Pick(false))
                                .icon(icon("plus"))
                                .small()
                                .primary(),
                        );
                    if total_voices >= 4 || !self.search.read(cx).value().is_empty() {
                        header = header.child(
                            div()
                                .w(px(180.))
                                .child(Input::new(&self.search).id("search")),
                        );
                    }
                    voice_card = voice_card.child(header);

                    let mut choices = row();
                    let mut found = false;
                    for item in self.lib.search(&self.search.read(cx).value()) {
                        found = true;
                        let selected = item.id() == v.id();
                        let label = if item.saved() {
                            item.name().to_owned()
                        } else {
                            format!("{} · 临时", item.name())
                        };
                        let b = Self::button(cx, ("voice", item.id()), label, Select(item.id()))
                            .small();
                        choices = choices.child(if selected {
                            b.primary().icon(icon("check"))
                        } else {
                            b
                        });
                    }
                    if !found {
                        choices = choices.child(
                            div()
                                .text_xs()
                                .text_color(cx.theme().muted_foreground)
                                .child("没有匹配的音色名称"),
                        );
                    }

                    if total_voices > 1 || !found {
                        voice_card = voice_card.child(
                            div()
                                .id("voice-list")
                                .max_h(px(64.))
                                .overflow_y_scroll()
                                .child(choices),
                        );
                    }
                    let mut waveform = div().flex().h(px(38.)).items_center().gap(px(2.));
                    for (index, peak) in self.waveform.iter().enumerate() {
                        let accent = if index < 14 {
                            0x8054ef
                        } else if index < 27 {
                            0x5983ee
                        } else {
                            0x12b4b1
                        };
                        waveform = waveform.child(
                            div()
                                .w(px(2.))
                                .h(px(3. + 33. * peak))
                                .rounded_full()
                                .bg(rgb(accent)),
                        );
                    }
                    voice_card = voice_card.child(
                        row()
                            .gap_3()
                            .child(waveform)
                            .child(
                                stack()
                                    .flex_1()
                                    .gap_1()
                                    .min_w(px(125.))
                                    .child(
                                        div()
                                            .text_base()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .truncate()
                                            .child(v.name().to_owned()),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(cx.theme().muted_foreground)
                                            .child(if v.saved() {
                                                "5 秒 · 已保存到本机"
                                            } else {
                                                "5 秒 · 仅本次使用"
                                            }),
                                    ),
                            )
                            .child(
                                row()
                                    .gap_1()
                                    .child(if self.preview == Some(PreviewKind::Reference) {
                                        btn("stop-preview", "停止试听", StopPreview)
                                            .icon(icon("square"))
                                            .small()
                                            .danger()
                                    } else {
                                        btn("preview", "试听", Preview)
                                            .icon(icon("play"))
                                            .small()
                                            .disabled(is_live_or_prep)
                                    })
                                    .child(btn("rename", "改名", Rename).small().ghost())
                                    .child(btn("pick-again", "替换", Pick(true)).small().ghost())
                                    .child(btn("delete", "删除", Delete).small().danger()),
                            ),
                    );
                }
            }
        } else {
            voice_card = row()
                .rounded(px(20.))
                .px_5()
                .py_5()
                .gap_4()
                .bg(linear_gradient(
                    115.,
                    linear_color_stop(rgb(0x0c0728), 0.),
                    linear_color_stop(rgb(0x34257a), 1.),
                ))
                .child(brand(72.))
                .child(
                    stack()
                        .flex_1()
                        .gap_1p5()
                        .child(
                            div()
                                .text_color(rgb(0xffffff))
                                .text_xl()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child("创建你的音色"),
                        )
                        .child(
                            div()
                                .text_sm()
                                .text_color(rgb(0xd5d0f7))
                                .child("选一段清晰的单人 WAV，至少 5 秒"),
                        ),
                )
                .child(
                    btn("import", "导入参考音", Pick(false))
                        .primary()
                        .icon(icon("upload"))
                        .large(),
                );
        }
        workspace = workspace.child(voice_card);

        let mut io_card = card(cx).child(
            row()
                .justify_between()
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child("音频设备"),
                )
                .child(
                    row()
                        .children(
                            (self.show_settings
                                && self.lib.persistent()
                                && self.mic.is_some()
                                && self.phones.is_some())
                            .then(|| btn("remember", "记住设备对", Remember).small().ghost()),
                        )
                        .child(
                            btn("scan", "刷新设备", Scan)
                                .icon(icon("refresh-cw"))
                                .small()
                                .ghost()
                                .disabled(self.permission_wait.is_some()),
                        ),
                ),
        );
        for input in [true, false] {
            let (names, selected, lost, title, test_label, id, key) = if input {
                (
                    &self.mics,
                    self.mic,
                    &self.missing_mic,
                    "麦克风",
                    "测试麦克风",
                    "test-mic",
                    "in",
                )
            } else {
                (
                    &self.outputs,
                    self.phones,
                    &self.missing_phones,
                    "输出",
                    "测试输出",
                    "test-output",
                    "out",
                )
            };
            let expanded = self.device_picker == Some(input);
            let caption = match lost {
                Some(name) => format!("{name} 已断开，请重选"),
                None => selected
                    .and_then(|i| names.get(i))
                    .cloned()
                    .unwrap_or_else(|| {
                        if self.permission_wait.is_some() {
                            "等待授权…"
                        } else if names.is_empty() {
                            "查找设备"
                        } else {
                            "选择设备"
                        }
                        .into()
                    }),
            };
            let selector = Self::button(
                cx,
                if input { "choose-mic" } else { "choose-output" },
                caption.clone(),
                ToggleDevices(input),
            )
            .icon(icon(if expanded {
                "chevron-up"
            } else {
                "chevron-down"
            }))
            .tooltip(caption)
            .disabled(self.permission_wait.is_some());
            let test = if self.preview
                == Some(if input {
                    PreviewKind::Microphone
                } else {
                    PreviewKind::TestTone
                }) {
                btn(id, "停止测试", StopPreview).small().danger()
            } else {
                btn(id, test_label, TestDevice(input)).small().disabled(
                    selected.is_none()
                        || self.preview.is_some()
                        || is_live_or_prep
                        || self.run_state == RunState::Muted
                        || (input
                            && (self.permission_wait.is_some() || self.permission_hint.is_some())),
                )
            };
            let accent: Hsla = if input { rgb(0x785af5) } else { rgb(0x079e9c) }.into();
            let test = test.icon(icon(if self.preview.is_some() {
                "square"
            } else if input {
                "audio-lines"
            } else {
                "volume-2"
            }));
            io_card = io_card.child(
                row()
                    .gap_3()
                    .child(
                        div()
                            .size(px(36.))
                            .rounded(px(11.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .bg(accent.alpha(0.12))
                            .text_color(accent)
                            .child(icon(if input { "mic" } else { "headphones" }).size(px(18.))),
                    )
                    .child(
                        div()
                            .w(px(60.))
                            .text_sm()
                            .font_weight(FontWeight::MEDIUM)
                            .child(title),
                    )
                    .child(div().flex_1().min_w_0().overflow_hidden().child(selector))
                    .child(div().w(px(112.)).child(test)),
            );
            if expanded {
                let mut options = row().p_2().rounded_lg().bg(cx.theme().muted);
                if names.is_empty() {
                    options = options.child(
                        div()
                            .text_sm()
                            .child("没有找到设备，请检查连接与权限后刷新。"),
                    );
                }
                for (i, name) in names.iter().enumerate() {
                    let choice = Self::button(
                        cx,
                        (key, i),
                        name.clone(),
                        if input { Mic(i) } else { Phones(i) },
                    )
                    .small();
                    options = options.child(if selected == Some(i) {
                        choice.primary().icon(icon("check"))
                    } else {
                        choice.ghost()
                    });
                }
                io_card = io_card.child(options);
            }
        }
        let mic_meter_active =
            self.run_state == RunState::Listening || self.preview == Some(PreviewKind::Microphone);
        let out_meter_active = self.run_state == RunState::Listening
            || matches!(
                self.preview,
                Some(PreviewKind::Reference | PreviewKind::TestTone)
            );
        if mic_meter_active || out_meter_active {
            io_card = io_card.child(
                row()
                    .pt_1p5()
                    .gap_4()
                    .children(
                        mic_meter_active
                            .then(|| render_meter("麦克风电平", self.input_peak, true, cx)),
                    )
                    .children(
                        out_meter_active
                            .then(|| render_meter("输出电平", self.output_peak, true, cx)),
                    ),
            );
        }
        workspace = workspace.child(io_card);

        let supported_tiers = self.driver.supported_tiers();
        let mut tier_row = row().flex_wrap().child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .child("运算强度"),
        );
        for (idx, &candidate) in supported_tiers.iter().enumerate() {
            let selected = Some(candidate) == self.tier;
            let b = Self::button(
                cx,
                ("tier", idx),
                format!(
                    "{}{}",
                    if selected { "✓ " } else { "" },
                    candidate.short_label()
                ),
                SelectTier(candidate),
            )
            .small();
            tier_row = tier_row.child(if selected { b.primary() } else { b });
        }
        if !self.has_step_reduction_tiers() {
            tier_row = tier_row.child(
                div()
                    .id("single-tier-badge")
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child("（当前设备仅支持「强」）")
                    .test_support(),
            );
        }

        let vol_pct = self.volume.get();
        let vol_controls = row()
            .child(div().text_xs().child("监听音量"))
            .child(btn("vol-down", "−", AdjustVolume(-5)).small())
            .child(
                div()
                    .w(px(58.))
                    .child(Input::new(&self.monitor).id("monitor")),
            )
            .child(btn("vol-up", "＋", AdjustVolume(5)).small())
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(format!("{vol_pct}%")),
            )
            .child(btn("levels", "应用", ApplyLevels).small().ghost());

        if self.show_settings {
            workspace = workspace
                .child(
                    card(cx)
                        .child(tier_row)
                        .child(
                            div()
                                .text_xs()
                                .text_color(cx.theme().muted_foreground)
                                .child(self.tier_tradeoff_copy()),
                        )
                        .child(vol_controls)
                        .child(self.effect_controls(cx))
                        .child(
                            row()
                                .pt_3()
                                .border_t_1()
                                .border_color(cx.theme().border)
                                .child(
                                    Switch::new("developer-mode")
                                        .label("开发者模式")
                                        .checked(self.preferences.developer_mode)
                                        .on_change(cx.listener(|s, enabled, _, cx| {
                                            s.set_developer_mode(*enabled, cx);
                                        })),
                                ),
                        ),
                )
                .when(self.preferences.developer_mode, |workspace| {
                    workspace.child(self.diagnostics_panel(cx))
                })
                .child(self.usage_card(false, cx));
            if self.legacy_available && self.draft.is_none() {
                let mut legacy = card(cx).child(
                    btn(
                        "legacy",
                        if self.show_legacy {
                            "取消导入旧音色"
                        } else {
                            "从旧版音色库导入"
                        },
                        ToggleLegacy,
                    )
                    .ghost()
                    .small(),
                );
                if self.show_legacy {
                    legacy = legacy
                        .child(
                            div()
                                .text_xs()
                                .child("旧音色由原密码保护。导入一次后即可免密使用，原库会保留。"),
                        )
                        .child(
                            row()
                                .child(
                                    div()
                                        .flex_1()
                                        .child(Input::new(&self.password).id("legacy-password")),
                                )
                                .child(
                                    btn("import-legacy", "导入旧音色", ImportLegacy)
                                        .small()
                                        .primary(),
                                ),
                        );
                }
                workspace = workspace.child(legacy);
            }
        }
        let blocker = self.start_blocker();
        let left_hint = match self.run_state {
            RunState::Preparing => self.prepare_stage.clone(),
            RunState::Listening => {
                let mic_label = self
                    .mic
                    .and_then(|i| self.mics.get(i))
                    .map_or("麦克风", String::as_str);
                let out_label = self
                    .phones
                    .and_then(|i| self.outputs.get(i))
                    .map_or("耳机", String::as_str);
                format!("{mic_label} → 本地变声 → {out_label}（仅变声输出，绝无干声回送）")
            }
            RunState::Muted => {
                "已静音并停止采集 · 点击「恢复监听」重新开始，或点击「停止」返回待机".into()
            }
            _ => blocker.unwrap_or("准备就绪").to_owned(),
        };

        let mut action_buttons = row();
        match self.run_state {
            RunState::Preparing => {
                action_buttons = action_buttons
                    .child(btn("mute", "静音", Mute).disabled(true))
                    .child(btn("cancel-prepare", "✕ 取消准备", CancelPrepare).danger());
            }
            RunState::Listening => {
                action_buttons = action_buttons
                    .child(btn("mute", "❚❚ 静音", Mute).secondary())
                    .child(btn("stop", "■ 停止监听", StopLive).danger());
            }
            RunState::Muted => {
                action_buttons = action_buttons
                    .child(btn("resume", "▶ 恢复监听", Resume).primary())
                    .child(btn("stop", "■ 停止", StopLive).danger());
            }
            RunState::MicOff | RunState::DeviceLost | RunState::Overloaded | RunState::Failed => {
                if self.preview == Some(PreviewKind::Reference) {
                    action_buttons = action_buttons
                        .child(btn("stop-preview-dock", "■ 停止试听", StopPreview).secondary());
                }
                action_buttons = action_buttons.child(
                    btn("start", "开始变声", Start)
                        .icon(icon("play"))
                        .primary()
                        .large()
                        .disabled(
                            blocker.is_some()
                                || matches!(
                                    self.preview,
                                    Some(PreviewKind::Microphone | PreviewKind::TestTone)
                                ),
                        ),
                );
            }
        }

        let bottom_dock = row()
            .id("control-dock")
            .flex_shrink_0()
            .px_5()
            .py_4()
            .justify_between()
            .border_t_1()
            .border_color(cx.theme().border)
            .bg(cx.theme().background)
            .child(
                stack()
                    .flex_1()
                    .gap_1()
                    .child(
                        row()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(
                                icon("audio-lines")
                                    .size(px(16.))
                                    .text_color(cx.theme().primary),
                            )
                            .child(self.tier_summary())
                            .child(
                                div()
                                    .px_2()
                                    .text_color(cx.theme().muted_foreground)
                                    .child(format!("监听音量 {vol_pct}%")),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(cx.theme().muted_foreground)
                            .child(left_hint),
                    ),
            )
            .child(action_buttons)
            .test_support();

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(if cx.theme().is_dark() {
                0x151525
            } else {
                0xf5f6fc
            }))
            .text_color(cx.theme().foreground)
            .child(
                TitleBar::new().child(
                    row().px_3().gap_2().child(brand(21.)).child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Voice Mocker"),
                    ),
                ),
            )
            .child(top_bar)
            .child(
                div()
                    .id("content")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(workspace),
            )
            .child(bottom_dock)
            .when(self.welcome.is_some(), |root| {
                root.child(
                    div()
                        .absolute()
                        .inset_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(rgba(0x130c334d))
                        .occlude()
                        .child(self.usage_card(true, cx).w(px(508.)).shadow_lg()),
                )
            })
    }
}

#[cfg(test)]
mod tests;

fn parse_settings() -> Settings {
    let filtered: Vec<_> = std::env::args_os()
        .enumerate()
        .filter(|(idx, arg)| *idx == 0 || !arg.to_string_lossy().starts_with("-psn_"))
        .map(|(_, arg)| arg)
        .collect();
    Settings::parse_from(filtered)
}

fn run_cli_diagnostic(settings: &Settings, cmd: &DiagnosticCommand) -> Result<()> {
    settings.engine_config().validate_cli()?;
    match cmd {
        DiagnosticCommand::VerifyBundle => {
            let report = verify_bundle_cli()?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        DiagnosticCommand::SimulateLive {
            tier,
            seconds,
            sessions,
            denoise,
            natural,
        } => {
            let effects = EffectsConfig {
                denoise: *denoise,
                natural: *natural,
            };
            let driver = SystemAudioDriver::new(settings.engine_config());
            let chosen = match tier {
                Some(t) => (*t).into(),
                None => driver
                    .supported_tiers()
                    .first()
                    .copied()
                    .unwrap_or(RealtimeTier::Standard10),
            };
            // Each session is a full prepare, like pressing Stop and then Start in the window.
            let run_session = || {
                let report = simulate_with_effects(&driver, chosen, *seconds, effects)?;
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let report = {
                    let mut report = report;
                    if report["provider"] == "MLX Metal" {
                        let (peak, active, cache) = voice_backend_mlx::diagnostic_memory_bytes()?;
                        report["mlx_memory_bytes"] = serde_json::json!({
                            "peak": peak,
                            "active_after_stop": active,
                            "cache_after_stop": cache,
                        });
                    }
                    report
                };
                Ok::<_, anyhow::Error>(report)
            };
            let mut report = run_session()?;
            let mut earlier = vec![];
            for index in 1..*sessions {
                let next = run_session()
                    .with_context(|| format!("同一进程内第 {} 次会话准备或运行失败", index + 1))?;
                earlier.push(serde_json::json!({
                    "stop_reason": report["stop_reason"],
                    "blocks_rendered": report["blocks_rendered"],
                    "prepare_ms": report["prepare_ms"],
                    "warmup_ms": report["warmup_ms"],
                    "mlx_memory_bytes": report.get("mlx_memory_bytes"),
                }));
                report = next;
            }
            if *sessions > 1 {
                report["sessions"] = (*sessions).into();
                report["earlier_sessions"] = earlier.into();
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}

actions!(voice_mocker, [Quit]);

fn register_quit(studio: &Entity<Studio>, cx: &mut App) {
    let weak = studio.downgrade();
    cx.on_action(move |_: &Quit, cx| {
        let _ = weak.update(cx, |s, _| s.shutdown());
        cx.quit();
    });
    cx.bind_keys([KeyBinding::new("cmd-q", Quit, None)]);
    #[cfg(target_os = "macos")]
    cx.set_menus([Menu::new("Voice Mocker").items([MenuItem::action("退出 Voice Mocker", Quit)])]);
}

fn main() {
    if std::env::args_os().len() > 1 {
        attach_parent_console_for_cli();
    }
    if let Err(e) = init_platform_security() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
    let settings = parse_settings();
    if let Err(e) = settings.engine_config().validate_cli() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
    if let Some(cmd) = &settings.command {
        if let Err(e) = run_cli_diagnostic(&settings, cmd) {
            eprintln!("{e:#}");
            std::process::exit(1);
        }
        return;
    }

    application().with_assets(assets::AllAssets).run(move |cx| {
        gpui_kit::init(cx);
        apply_palette(cx);
        let options = WindowOptions {
            window_min_size: Some(size(px(640.), px(560.))),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                None,
                size(px(790.), px(560.)),
                cx,
            ))),
            ..TitleBar::window_options()
        };
        let opened = gpui_kit::open_window(options, cx, move |window, cx| {
            let studio = cx.new(|cx| Studio::new(settings, window, cx));
            register_quit(&studio, cx);
            let weak = studio.downgrade();
            cx.on_window_closed(move |cx, _| {
                if cx.windows().is_empty() {
                    let _ = weak.update(cx, |s, _| s.shutdown());
                    cx.quit();
                }
            })
            .detach();
            studio
        });
        opened.detach_and_log_err(cx);
    });
}
