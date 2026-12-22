use super::{
    RunState, Settings, Studio,
    runtime::{
        AudioDriver, EngineConfig, LiveRequest, LiveSession, MicPermission, PreparedResult,
        WINDOWS_SUPPORTED_TIERS, generate_synthetic_harmonics, init_platform_security,
        run_headless_synthetic_live,
    },
};
use anyhow::{Result, bail, ensure};
use gpui_kit::{AppContext, TestAppContext, base::Root, px, size, test::TestWindowExt};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use voice_audio::{
    BlockObservation, FaultFlag, LiveStopReason, LiveTelemetry, Meter, StreamEndpoints,
    StreamReport, push_input_sample, run_live_worker, simulate_realtime_stream,
};
use voice_core::{Clip, Stop, Voice};
use voice_dsp::CROP;
use voice_engine::{BlockInput, BlockStats, Budget, Caps, Decoder, Profile, RealtimeTier, Session};

/// Configurable synthetic test double for AudioDriver: never opens OS microphones, speakers, or TCC dialogs.
struct MockDriver {
    model_available: bool,
    tiers: &'static [RealtimeTier],
    inputs: Mutex<Vec<String>>,
    outputs: Mutex<Vec<String>>,
    permission: Mutex<MicPermission>,
    tcc_request_gate: Option<Arc<AtomicBool>>,
    tcc_request_result: Mutex<MicPermission>,
    tcc_request_count: AtomicUsize,
    prepare_gate: Option<Arc<AtomicBool>>,
    prepare_error: Mutex<Option<String>>,
    prepare_count: AtomicUsize,
    live_mode: Mutex<MockLiveMode>,
    mic_open_count: AtomicUsize,
    preview_count: AtomicUsize,
}

#[derive(Clone)]
enum MockLiveMode {
    /// Holds stream active after emitting first converted block until `stop` cancels.
    Interactive {
        hold_before_first_output: Option<Arc<AtomicBool>>,
    },
    /// Simulates mid-stream hardware unplug.
    Disconnect(String),
    /// Simulates input ring-buffer overflow in audio capture callback.
    InputRingOverflow,
    /// Simulates slower GPU where 10 steps exceeds 120 ms budget unless reduced steps are used.
    SlowGpuSimulated,
}

impl Default for MockDriver {
    fn default() -> Self {
        Self {
            model_available: true,
            tiers: &RealtimeTier::ALL,
            inputs: Mutex::new(vec!["外置电容麦克风".into(), "USB 麦克风".into()]),
            outputs: Mutex::new(vec![
                "有线监听耳机".into(),
                "MacBook Pro 扬声器".into(),
                "BlackHole 2ch".into(),
            ]),
            permission: Mutex::new(MicPermission::Authorized),
            tcc_request_gate: None,
            tcc_request_result: Mutex::new(MicPermission::Authorized),
            tcc_request_count: AtomicUsize::new(0),
            prepare_gate: None,
            prepare_error: Mutex::new(None),
            prepare_count: AtomicUsize::new(0),
            live_mode: Mutex::new(MockLiveMode::Interactive {
                hold_before_first_output: None,
            }),
            mic_open_count: AtomicUsize::new(0),
            preview_count: AtomicUsize::new(0),
        }
    }
}

struct SyntheticDecoder {
    slow_gpu_timing: bool,
    adaptive_steps: bool,
}

impl Decoder for SyntheticDecoder {
    fn caps(&self) -> Caps {
        Caps {
            provider: "SyntheticLocalModel",
            profile: Profile::P120_60,
            adaptive_steps: self.adaptive_steps,
            realtime: true,
        }
    }

    fn block(
        &mut self,
        _input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats> {
        if self.slow_gpu_timing && budget.deadline.is_some() {
            // Simulate step-proportional GPU latency: 10 steps ~155ms (>120ms), 8 steps ~132ms, 6 steps ~88ms, 4 steps ~52ms.
            let ms = match budget.steps {
                10 => 155,
                8 => 132,
                6 => 88,
                _ => 52,
            };
            let latency = Duration::from_millis(ms);
            // On macOS CI a 52 ms sleep can return after the 120 ms block deadline.
            // Model the decoder's work against the monotonic clock in this test only.
            if cfg!(target_os = "macos") {
                let started = std::time::Instant::now();
                while started.elapsed() < latency {
                    std::hint::spin_loop();
                }
            } else {
                std::thread::sleep(latency);
            }
        }
        // Distinct negative wet signature (-0.375) so tests prove zero positive dry-input leak.
        out.fill(-0.375);
        Ok(BlockStats {
            stage_us: Some([800, 100, 4000, 900]),
        })
    }

    fn reset(&mut self) {}
}

struct MockLiveSession {
    inner: Session<SyntheticDecoder>,
}

impl LiveSession for MockLiveSession {
    fn provider(&self) -> &'static str {
        "SyntheticLocalModel"
    }
    fn push_block(&mut self, frame_48k: &[f32]) -> Result<(Vec<f32>, BlockObservation)> {
        let r = self.inner.push(frame_48k)?;
        let obs = BlockObservation {
            overran: r.overran(),
            steps: r.steps(),
            inference_us: r.inference_us(),
            sola_us: r.sola_us(),
        };
        Ok((r.to_vec(), obs))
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

impl AudioDriver for MockDriver {
    fn is_model_available(&self) -> bool {
        self.model_available
    }
    fn backend_summary(&self) -> &'static str {
        "SyntheticLocalModel · 自动化测试替身"
    }
    fn supported_tiers(&self) -> &'static [RealtimeTier] {
        self.tiers
    }
    fn mic_permission(&self) -> Result<MicPermission> {
        Ok(*self.permission.lock().unwrap())
    }
    fn request_mic_permission(&self, stop: Stop) -> Result<MicPermission> {
        self.tcc_request_count.fetch_add(1, Ordering::Relaxed);
        if let Some(gate) = &self.tcc_request_gate {
            while !gate.load(Ordering::Acquire) {
                if stop.cancelled() {
                    return Ok(MicPermission::NotDetermined);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if stop.cancelled() {
            return Ok(MicPermission::NotDetermined);
        }
        let outcome = *self.tcc_request_result.lock().unwrap();
        *self.permission.lock().unwrap() = outcome;
        Ok(outcome)
    }
    fn list_devices(&self) -> (Result<Vec<String>>, Result<Vec<String>>) {
        (
            Ok(self.inputs.lock().unwrap().clone()),
            Ok(self.outputs.lock().unwrap().clone()),
        )
    }
    fn test_device(
        &self,
        input: bool,
        _name: &str,
        _gain: u8,
        stop: Stop,
        meter: Meter,
    ) -> Result<()> {
        if input {
            self.mic_open_count.fetch_add(1, Ordering::Relaxed);
        } else {
            self.preview_count.fetch_add(1, Ordering::Relaxed);
        }
        for _ in 0..100 {
            if stop.cancelled() {
                break;
            }
            meter.observe(&[0.5]);
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }
    fn preview_clip(
        &self,
        clip: &Clip,
        phones: &str,
        _gain: u8,
        stop: Stop,
        output_meter: Meter,
    ) -> Result<()> {
        ensure!(
            !voice_audio::is_virtual_device(phones),
            "禁止向虚拟设备试听参考原音"
        );
        self.preview_count.fetch_add(1, Ordering::Relaxed);
        output_meter.observe(&clip.samples()[..clip.rate() as usize]);
        let start = std::time::Instant::now();
        while !stop.cancelled() && start.elapsed() < Duration::from_millis(40) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }
    fn prepare_session(
        &self,
        _voice: &Voice,
        tier: RealtimeTier,
        stop: Stop,
    ) -> Result<PreparedResult> {
        self.prepare_count.fetch_add(1, Ordering::Relaxed);
        if let Some(gate) = &self.prepare_gate {
            while !gate.load(Ordering::Acquire) {
                if stop.cancelled() {
                    bail!("已取消准备");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        ensure!(!stop.cancelled(), "已取消准备");
        if let Some(err) = self.prepare_error.lock().unwrap().clone() {
            bail!("{err}");
        }
        let slow_gpu_timing = matches!(
            *self.live_mode.lock().unwrap(),
            MockLiveMode::SlowGpuSimulated
        );
        let adaptive_steps = self.tiers.len() > 1;
        let mut session = Session::prepare(
            SyntheticDecoder {
                slow_gpu_timing,
                adaptive_steps,
            },
            stop,
        );
        session.start_live_tier(tier)?;
        Ok(PreparedResult {
            session: Box::new(MockLiveSession { inner: session }),
            preparation: None,
            prepare_ms: 12,
            warmup_ms: 4,
            cache_hit: false,
        })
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
        self.mic_open_count.fetch_add(1, Ordering::Relaxed);
        let mode = self.live_mode.lock().unwrap().clone();
        match mode {
            MockLiveMode::Interactive {
                hold_before_first_output,
            } => {
                if let Some(hold) = hold_before_first_output {
                    while !hold.load(Ordering::Acquire) && !req.stop.cancelled() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                if req.stop.cancelled() {
                    session.cancel();
                    return Ok((
                        LiveStopReason::Cancelled,
                        empty_report(req.tier.initial_steps()),
                    ));
                }
                let mut first_wet = Vec::new();
                for _ in 0..12 {
                    let (pcm, obs) = session.push_block(&[0.25; 960])?;
                    if !pcm.is_empty() {
                        req.telemetry
                            .active_steps
                            .store(obs.steps, Ordering::Relaxed);
                        req.telemetry.blocks_rendered.store(1, Ordering::Relaxed);
                        first_wet = pcm;
                    }
                }
                assert!(!first_wet.is_empty());
                req.input_meter.observe(&[0.42; 960]);
                req.output_meter.observe(&first_wet);
                req.telemetry.listening.store(true, Ordering::Release);
                while !req.stop.cancelled() {
                    req.input_meter.observe(&[0.42; 960]);
                    req.output_meter.observe(&first_wet);
                    std::thread::sleep(Duration::from_millis(10));
                }
                req.input_meter.clear();
                req.output_meter.clear();
                session.cancel();
                Ok((
                    LiveStopReason::Cancelled,
                    empty_report(req.tier.initial_steps()),
                ))
            }
            MockLiveMode::Disconnect(msg) => {
                std::thread::sleep(Duration::from_millis(15));
                session.cancel();
                Ok((
                    LiveStopReason::DeviceLost(msg),
                    empty_report(req.tier.initial_steps()),
                ))
            }
            MockLiveMode::InputRingOverflow => {
                // Exercise the actual bounded RingBuffer + push_input_sample + run_live_worker overflow path!
                let (mut in_tx, in_rx) = voice_audio::RingBuffer::new(960 * 2);
                let (out_sink, out_rx) = voice_audio::route(48000, 80, req.stop.clone());
                let underruns = out_rx.underruns();
                let fault = FaultFlag::default();
                // Push 2*960 + 1 samples into a 2*960 buffer -> overflows and marks FaultFlag::INPUT_OVERFLOW!
                let mut overflowed = false;
                for _ in 0..(960 * 2 + 16) {
                    if !push_input_sample(&mut in_tx, 0.2, &req.stop, &fault) {
                        overflowed = true;
                        break;
                    }
                }
                assert!(overflowed);
                let res = run_live_worker(
                    StreamEndpoints {
                        input_rate: 48000,
                        output_rate: 48000,
                        adaptive: req.tier.adaptive(),
                        drain_until_eof: None,
                        input_rx: in_rx,
                        output_sink: out_sink,
                        output_underruns: underruns,
                        input_meter: req.input_meter,
                        telemetry: req.telemetry,
                        fault,
                        stop: req.stop,
                    },
                    || Ok(()),
                    |f| session.push_block(f),
                );
                session.cancel();
                res
            }
            MockLiveMode::SlowGpuSimulated => {
                let pcm = generate_synthetic_harmonics(48000, 48000, 135.0);
                let res = simulate_realtime_stream(
                    &pcm,
                    48000,
                    48000,
                    req.tier.adaptive(),
                    req.stop,
                    req.telemetry,
                    |f| session.push_block(f),
                );
                session.cancel();
                res
            }
        }
    }
}

fn empty_report(steps: u8) -> StreamReport {
    StreamReport {
        stop_reason: "cancelled".into(),
        input_rate: 48000,
        output_rate: 48000,
        adaptive: false,
        blocks_rendered: 1,
        overrun_blocks: 0,
        dropped_blocks: 0,
        underrun_frames: 0,
        first_queued_us: Some(15_000),
        first_non_silent_play_us: Some(20_000),
        first_output_before_input_end: true,
        feed_resample_us: vec![100],
        inference_us: vec![5000],
        sola_us: vec![200],
        playback_push_us: vec![150],
        input_queue_ms: vec![20.0],
        output_cushion_ms: vec![48.0],
        output_queue_ms: vec![168.0],
        final_steps: steps,
        total_output_samples: 2626,
        silent_output_samples: 0,
        silence_ratio: 0.0,
        estimated_steady_e2e_ms: Some(293.0),
    }
}

#[gpui_kit::test]
fn quit_shortcut_stops_audio_and_pending_permission(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let settings = Settings {
        library: Some(tmp.path().join("private")),
        ..Default::default()
    };
    cx.update(gpui_kit::init);
    let audio = Stop::default();
    let permission = Stop::default();
    let window = cx.open_window(size(px(790.), px(560.)), |win, cx| {
        let studio = cx.new(|cx| {
            Studio::with_driver(settings, Arc::new(MockDriver::default()), false, win, cx)
        });
        super::register_quit(&studio, cx);
        studio.update(cx, |s, _| {
            s.active_stop = Some(audio.clone());
            s.permission_wait = Some(permission.clone());
            s.run_state = RunState::Listening;
        });
        Root::new(studio, win, cx)
    });
    cx.simulate_keystrokes(window.into(), "cmd-q");
    assert!(audio.cancelled() && permission.cancelled());
}

#[gpui_kit::test]
fn developer_mode_is_opt_in_and_preserves_legacy_preferences(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let settings = Settings {
        library: Some(tmp.path().into()),
        ..Default::default()
    };
    assert!(!super::Preferences::load(&settings).developer_mode);
    let file = tmp.path().join("preferences.json");
    std::fs::write(
        &file,
        r#"{"usage_notice_seen":true,"hide_headphone_tip":true,"tier":"Balanced6"}"#,
    )
    .unwrap();
    let mock = Arc::new(MockDriver::default());
    cx.update(gpui_kit::init);
    let window = cx.open_window(size(px(640.), px(1500.)), |win, cx| {
        let studio =
            cx.new(|cx| Studio::with_driver(settings.clone(), mock.clone(), false, win, cx));
        Root::new(studio, win, cx)
    });
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(win.try_find("developer-mode").is_none());
        assert!(win.try_find("diagnostics-panel").is_none());
        win.click("toggle-settings", cx);
        win.render_frame(cx);
        assert_eq!(win.find("developer-mode").checked(), Some(false));
        assert!(win.try_find("toggle-diag").is_none());
        assert!(win.try_find("diagnostics-panel").is_none());
        assert!(win.try_find("metric-last").is_none());
        win.click("developer-mode", cx);
        win.render_frame(cx);
        assert_eq!(win.find("developer-mode").checked(), Some(true));
        assert!(win.find("diagnostics-panel").visible());
        assert_eq!(win.find("metric-last").label(), Some("最近推理 — ms"));
        assert_eq!(win.find("metric-input").label(), Some("输入待处理 — ms"));
        win.click("toggle-settings", cx);
        win.render_frame(cx);
        assert!(win.try_find("diagnostics-panel").is_none());
    })
    .unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    assert_eq!(saved["developer_mode"], true);
    assert_eq!(saved["usage_notice_seen"], true);
    assert_eq!(saved["hide_headphone_tip"], true);
    assert_eq!(saved["tier"], "Balanced6");

    let next = cx.open_window(size(px(790.), px(1200.)), |win, cx| {
        let studio =
            cx.new(|cx| Studio::with_driver(settings.clone(), mock.clone(), false, win, cx));
        Root::new(studio, win, cx)
    });
    cx.update_window(next.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("toggle-settings", cx);
        win.render_frame(cx);
        assert_eq!(win.find("developer-mode").checked(), Some(true));
        assert!(win.find("diagnostics-panel").visible());
        win.click("developer-mode", cx);
        win.render_frame(cx);
        assert!(win.try_find("diagnostics-panel").is_none());
        assert!(win.try_find("toggle-diag").is_none());
        assert!(win.try_find("metric-input").is_none());
    })
    .unwrap();
    assert!(!super::Preferences::load(&settings).developer_mode);
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
}

#[gpui_kit::test]
fn developer_metrics_follow_live_telemetry_and_clear_when_muted(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let settings = Settings {
        library: Some(tmp.path().into()),
        ..Default::default()
    };
    let mock = Arc::new(MockDriver::default());
    cx.update(gpui_kit::init);
    let mut view = None;
    let window = cx.open_window(size(px(640.), px(1600.)), |win, cx| {
        let studio = cx.new(|cx| Studio::with_driver(settings, mock.clone(), false, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.update_window(window.into(), |_, win, cx| {
        let stop = Stop::default();
        view.update(cx, |s, cx| {
            s.show_settings = true;
            s.run_state = RunState::Listening;
            s.active_stop = Some(stop.clone());
            s.elapsed_secs = 67;
            s.telemetry.active_steps.store(6, Ordering::Relaxed);
            s.set_notice(cx, "操作反馈", false);
        });
        win.render_frame(cx);
        assert!(win.try_find("diagnostics-panel").is_none());
        assert!(view.read(cx).status_presentation(cx).1.contains("01:07"));
        win.click("developer-mode", cx);
        win.render_frame(cx);
        assert_eq!(win.find("metric-steps").label(), Some("当前步数 — 步"));
        let t = view.read(cx).telemetry.clone();
        t.blocks_rendered.store(42, Ordering::Relaxed);
        t.last_infer_us.store(52_400, Ordering::Relaxed);
        t.p95_infer_us.store(123_500, Ordering::Relaxed);
        t.input_queue_ms.store(0, Ordering::Relaxed);
        t.output_queue_ms.store(81, Ordering::Relaxed);
        t.overrun_blocks.store(2, Ordering::Relaxed);
        t.dropped_blocks.store(1, Ordering::Relaxed);
        win.render_frame(cx);
        let panel = win.find("diagnostics-panel").bounds();
        for (id, expected) in [
            ("metric-last", "最近推理 52.4 ms"),
            ("metric-p95", "推理 P95 123.5 ms"),
            ("metric-steps", "当前步数 6 步"),
            ("metric-blocks", "已渲染 42 块"),
            ("metric-input", "输入待处理 0 ms"),
            ("metric-output", "输出待播 81 ms"),
            ("metric-overruns", "超期静音 2 块"),
            ("metric-dropped", "防积压丢块 1 块"),
        ] {
            let tile = win.find(id);
            assert!(tile.visible());
            assert_eq!(tile.label(), Some(expected));
            assert!(tile.bounds().left() >= panel.left() && tile.bounds().right() <= panel.right());
        }
        t.last_infer_us.store(71_200, Ordering::Relaxed);
        win.render_frame(cx);
        assert_eq!(win.find("metric-last").label(), Some("最近推理 71.2 ms"));
        win.click("developer-mode", cx);
        win.render_frame(cx);
        assert!(win.try_find("diagnostics-panel").is_none());
        assert_eq!(view.read(cx).run_state, RunState::Listening);
        assert_eq!(view.read(cx).message, "操作反馈");
        assert!(!stop.cancelled());
        win.click("developer-mode", cx);
        win.render_frame(cx);
        win.click("mute", cx);
        win.render_frame(cx);
        assert!(stop.cancelled());
        assert_eq!(win.find("metric-last").label(), Some("最近推理 — ms"));
        assert_eq!(win.find("metric-overruns").label(), Some("超期静音 — 块"));
    })
    .unwrap();
}

#[gpui_kit::test]
fn first_use_and_alerts_have_independent_deadlines(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("private");
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(
        dir.join("preferences.json"),
        r#"{"hide_headphone_tip":true,"tier":"Emergency2"}"#,
    )
    .unwrap();
    let settings = Settings {
        library: Some(dir),
        ..Default::default()
    };
    let mock = Arc::new(MockDriver::default());
    cx.update(gpui_kit::init);
    let mut view = None;
    let window = cx.open_window(size(px(640.), px(560.)), |win, cx| {
        let studio =
            cx.new(|cx| Studio::with_driver(settings.clone(), mock.clone(), false, win, cx));
        studio.update(cx, |s, cx| s.setup_audio(true, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(win.find("welcome-countdown").visible());
        assert_eq!(view.read(cx).welcome_seconds, 10);
        view.update(cx, |s, cx| s.set_notice(cx, "第一条", true));
    })
    .unwrap();
    for (advance_ms, expected) in [(999, 10), (1, 9), (4500, 5), (3500, 1)] {
        cx.executor()
            .advance_clock(Duration::from_millis(advance_ms));
        cx.run_until_parked();
        cx.update(|cx| assert_eq!(view.read(cx).welcome_seconds, expected));
    }
    cx.run_until_parked();
    cx.update(|cx| {
        view.update(cx, |s, cx| {
            assert!(s.welcome.is_some() && s.is_error);
            s.set_notice(cx, "第二条", false);
        })
    });
    cx.executor().advance_clock(Duration::from_secs(1));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        assert!(view.read(cx).welcome.is_none());
        assert_eq!(view.read(cx).message, "第二条");
        let next = cx.new(|cx| Studio::with_driver(settings, mock, false, win, cx));
        next.update(cx, |s, cx| {
            assert_eq!(s.tier, Some(RealtimeTier::Emergency2));
            s.setup_audio(true, win, cx);
            assert!(s.welcome.is_none());
        });
    })
    .unwrap();
    cx.executor().advance_clock(Duration::from_secs(9));
    cx.run_until_parked();
    cx.update(|cx| assert!(view.read(cx).message.is_empty()));
}

#[gpui_kit::test]
fn startup_authorization_defaults_and_device_tests_without_a_voice(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let settings = Settings {
        library: Some(tmp.path().join("private")),
        ..Default::default()
    };
    let gate = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(MockDriver {
        permission: Mutex::new(MicPermission::NotDetermined),
        tcc_request_gate: Some(gate.clone()),
        inputs: Mutex::new(vec![]),
        outputs: Mutex::new(vec!["MacBook 扬声器".into(), "有线耳机".into()]),
        ..Default::default()
    });
    cx.update(gpui_kit::init);
    let mut view = None;
    let window = cx.open_window(size(px(640.), px(560.)), |win, cx| {
        let studio =
            cx.new(|cx| Studio::with_driver(settings.clone(), mock.clone(), false, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.update_window(window.into(), |_, win, cx| {
        view.update(cx, |s, cx| {
            s.setup_audio(true, win, cx);
            s.setup_audio(false, win, cx);
            assert!(s.permission_wait.is_some());
            assert!(!s.is_audio_active());
        });
    })
    .unwrap();
    assert!(!cx.has_pending_prompt());
    *mock.inputs.lock().unwrap() = vec!["BlackHole 2ch".into(), "内建麦克风".into()];
    gate.store(true, Ordering::Release);
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(10));
        cx.executor().advance_clock(Duration::from_millis(40));
        cx.run_until_parked();
        if cx.update(|cx| view.read(cx).welcome.is_some()) {
            break;
        }
    }
    assert_eq!(mock.tcc_request_count.load(Ordering::Relaxed), 1);
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    assert!(!cx.has_pending_prompt());
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("close-welcome", cx);
        assert_eq!(view.read(cx).welcome_seconds, 0);
        assert!(view.read(cx).welcome.is_none());
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        let state = view.read(cx);
        assert_eq!((state.mic, state.phones), (Some(1), Some(1)));
        assert_eq!(state.tier, Some(RealtimeTier::LowLatency4));
        assert!(!state.is_audio_active());
        assert!(win.try_find("password").is_none());
        assert!(win.try_find("toggle-diag").is_none());
        assert!(win.try_find(("tier", 0usize)).is_none());
        assert!(win.find("test-output").visible());
        win.click("choose-mic", cx);
        win.render_frame(cx);
        assert!(win.find(("in", 1usize)).visible());
        win.click(("in", 1usize), cx);
        win.render_frame(cx);
        assert!(!view.read(cx).show_settings);
        assert!(view.read(cx).device_picker.is_none());
        win.click("test-mic", cx);
    })
    .unwrap();
    std::thread::sleep(Duration::from_millis(40));
    cx.executor().advance_clock(Duration::from_millis(120));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(view.read(cx).input_peak > 0.);
        assert_eq!(view.read(cx).output_peak, 0.);
        win.click("test-mic", cx);
        assert!(!view.read(cx).is_audio_active());
        win.render_frame(cx);
        win.click("test-output", cx);
    })
    .unwrap();
    std::thread::sleep(Duration::from_millis(40));
    cx.executor().advance_clock(Duration::from_millis(120));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert_eq!(view.read(cx).input_peak, 0.);
        assert!(view.read(cx).output_peak > 0.);
        win.click("test-output", cx);
        view.update(cx, |s, cx| {
            s.act(super::Command::SelectTier(RealtimeTier::Balanced6), win, cx)
                .unwrap()
        });
        let next = cx.new(|cx| Studio::with_driver(settings, mock.clone(), false, win, cx));
        next.update(cx, |s, cx| {
            assert_eq!(s.tier, Some(RealtimeTier::Balanced6));
            s.setup_audio(true, win, cx);
            assert!(s.welcome.is_none());
        });
    })
    .unwrap();
    cx.run_until_parked();
    assert!(!cx.has_pending_prompt());
    assert_eq!(mock.tcc_request_count.load(Ordering::Relaxed), 1);
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 1);
    assert_eq!(mock.preview_count.load(Ordering::Relaxed), 1);
    assert_eq!(mock.prepare_count.load(Ordering::Relaxed), 0);
}

#[gpui_kit::test]
fn denied_at_startup_can_refresh_after_system_settings(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let settings = Settings {
        library: Some(tmp.path().join("private")),
        ..Default::default()
    };
    let mock = Arc::new(MockDriver {
        permission: Mutex::new(MicPermission::Denied),
        ..Default::default()
    });
    cx.update(gpui_kit::init);
    let mut view = None;
    let window = cx.open_window(size(px(800.), px(620.)), |win, cx| {
        let studio =
            cx.new(|cx| Studio::with_driver(settings.clone(), mock.clone(), false, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.update_window(window.into(), |_, win, cx| {
        view.update(cx, |s, cx| s.setup_audio(true, win, cx));
    })
    .unwrap();
    cx.update(|cx| assert!(view.read(cx).welcome.is_some()));
    cx.executor().advance_clock(Duration::from_secs(10));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(
            view.read(cx)
                .permission_hint
                .as_ref()
                .unwrap()
                .contains("隐私与安全性")
        );
        win.click("test-mic", cx);
        assert!(!view.read(cx).is_audio_active());
        *mock.permission.lock().unwrap() = MicPermission::Authorized;
        win.render_frame(cx);
        win.click("scan", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(!cx.has_pending_prompt());
    cx.update(|cx| assert!(view.read(cx).permission_hint.is_none()));
    assert_eq!(mock.tcc_request_count.load(Ordering::Relaxed), 0);
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    assert!(settings.vault().unwrap().join("preferences.json").is_file());
    assert!(!settings.vault().unwrap().join("local").exists());
}

#[test]
fn intensity_names_preserve_cli_and_saved_preferences() {
    use clap::Parser;

    for (arg, saved, expected) in [
        ("low4", "Low4", RealtimeTier::LowLatency4),
        ("emergency2", "Emergency2", RealtimeTier::Emergency2),
        ("balanced6", "Balanced6", RealtimeTier::Balanced6),
        ("standard10", "Standard10", RealtimeTier::Standard10),
        ("adaptive", "Adaptive", RealtimeTier::Adaptive),
    ] {
        let settings =
            Settings::try_parse_from(["desktop", "simulate-live", "--tier", arg]).unwrap();
        let Some(super::DiagnosticCommand::SimulateLive { tier: Some(t), .. }) = settings.command
        else {
            panic!("missing tier for {arg}");
        };
        assert_eq!(RealtimeTier::from(t), expected);
        let prefs: super::Preferences =
            serde_json::from_value(serde_json::json!({"tier": saved})).unwrap();
        assert_eq!(prefs.selected_tier(&RealtimeTier::ALL), Some(expected));
        assert_eq!(serde_json::to_value(t).unwrap(), saved);
    }
}

#[test]
fn tier_copy_contains_no_unverified_hardware_claims() {
    for tier in RealtimeTier::ALL {
        for text in [tier.label(), tier.short_label(), tier.tradeoff_note()] {
            for forbidden in ["M4", "M3", "实测", "基础款"] {
                assert!(
                    !text.contains(forbidden),
                    "found unverified hardware claim '{forbidden}' in '{text}'"
                );
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn macos_avfoundation_tcc_query_is_readonly_and_valid() {
    let status = super::runtime::macos_tcc::query_mic_permission().unwrap();
    assert!(matches!(
        status,
        MicPermission::NotDetermined
            | MicPermission::Authorized
            | MicPermission::Denied
            | MicPermission::Restricted
    ));
}

#[gpui_kit::test]
fn passwordless_import_rename_and_restore_are_idle(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("fixture.wav");
    voice_core::write_output(&wav, 8000, &vec![0.25; 40000]).unwrap();
    let settings = Settings {
        library: Some(tmp.path().join("private")),
        ..Settings::default()
    };
    cx.update(gpui_kit::init);
    let mut view = None;
    let window = cx.open_window(size(px(860.), px(720.)), |win, cx| {
        let studio = cx.new(|cx| Studio::new(settings, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert_eq!(view.read(cx).run_state, RunState::MicOff);
        assert!(view.read(cx).tier.is_some());
        assert!(!view.read(cx).is_audio_active());
        assert!(win.find("control-dock").visible());
        assert!(win.find("start").visible());
        win.click("import", cx);
    })
    .unwrap();
    cx.simulate_path_prompt_response(|_| Some(vec![wav]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert_eq!(view.read(cx).name.read(cx).value().as_str(), "fixture");
        assert!(win.try_find("draft-password").is_none());
        assert!(win.try_find("authorize").is_none());
        win.click("save", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(view.read(cx).lib.current().unwrap().saved());
        assert_eq!(view.read(cx).lib.current().unwrap().name(), "fixture");
        win.click("rename", cx);
        view.update(cx, |s, cx| super::set_input(&s.name, "本机", win, cx));
        win.render_frame(cx);
        win.click("rename-ok", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        view.update(cx, |s, cx| {
            s.lib = Default::default();
            s.restore_local(win, cx);
        });
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| {
        let state = view.read(cx);
        assert_eq!(state.lib.current().unwrap().name(), "本机");
        assert!(!state.is_audio_active());
        assert_eq!(state.run_state, RunState::MicOff);
        assert!(state.mic.is_none() && state.phones.is_none());
    });
}

#[gpui_kit::test]
fn first_import_cancel_bounds_and_last_delete_return_to_empty(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("fixture.wav");
    voice_core::write_output(&path, 8000, &vec![0.25; 48000]).unwrap();
    cx.update(gpui_kit::init);
    let mut view = None;
    let window = cx.open_window(size(px(860.), px(720.)), |win, cx| {
        let studio = cx.new(|cx| Studio::new(Settings::default(), win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();

    // 1. Cancel file picker keeps window open and idle in empty state.
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(win.try_find("delete").is_none());
        win.click("import", cx);
    })
    .unwrap();
    cx.simulate_path_prompt_response(|_| None);
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(view.read(cx).draft.is_none());
        assert!(win.find("import").visible());
        win.click("import", cx);
    })
    .unwrap();

    // 2. Import has no authorization gate, but still rejects an out-of-range offset.
    cx.simulate_path_prompt_response(|_| Some(vec![path]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(win.find("save").visible());
        view.update(cx, |s, cx| super::set_input(&s.name, "测试音色", win, cx));
        assert!(win.try_find("authorize").is_none());
        view.update(cx, |s, cx| {
            super::set_input(&s.start, "5000", win, cx);
        });
        win.render_frame(cx);
        win.click("once", cx);
        assert!(view.read(cx).lib.selected().is_none());
        assert!(view.read(cx).message.contains("超出"));

        view.update(cx, |s, cx| {
            super::set_input(&s.start, "500", win, cx);
        });
        win.render_frame(cx);
        win.click("once", cx);
    })
    .unwrap();
    cx.run_until_parked();

    // 3. Delete last voice returns cleanly to empty import state.
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        let state = view.read(cx);
        let voice = state.lib.current().unwrap();
        assert_eq!(voice.name(), "测试音色");
        assert!(!voice.saved());
        assert!(!state.is_audio_active());
        assert!(state.mic.is_none());
        win.click("delete", cx);
        win.render_frame(cx);
        win.click("cancel", cx);
        win.render_frame(cx);
        assert!(view.read(cx).lib.selected().is_some());
        win.click("delete", cx);
    })
    .unwrap();
    cx.executor().advance_clock(Duration::from_secs(10));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(win.try_find("confirm").is_none());
        let id = view.read(cx).lib.current().unwrap().id();
        view.update(cx, |s, cx| {
            s.act(super::Command::Confirm(id), win, cx).unwrap()
        });
        assert_eq!(view.read(cx).lib.current().unwrap().id(), id);
        win.click("delete", cx);
        win.render_frame(cx);
        win.click("confirm", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert!(win.find("import").visible());
        assert!(view.read(cx).lib.selected().is_none());
    })
    .unwrap();
}

#[gpui_kit::test]
fn default_tier_cancel_prepare_mute_volume_preserve_and_switch(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("voice_a.wav");
    let wav_b = tmp.path().join("voice_b.wav");
    voice_core::write_output(
        &wav,
        16000,
        &generate_synthetic_harmonics(80000, 16000, 212.0),
    )
    .unwrap();
    voice_core::write_output(
        &wav_b,
        16000,
        &generate_synthetic_harmonics(80000, 16000, 180.0),
    )
    .unwrap();

    let prep_gate = Arc::new(AtomicBool::new(false));
    let first_out_gate = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(MockDriver {
        prepare_gate: Some(prep_gate.clone()),
        live_mode: Mutex::new(MockLiveMode::Interactive {
            hold_before_first_output: Some(first_out_gate.clone()),
        }),
        ..MockDriver::default()
    });

    let settings = Settings {
        library: Some(tmp.path().join("vault")),
        ..Settings::default()
    };

    cx.update(gpui_kit::init);
    let mut view = None;
    let driver_for_win = mock.clone();
    let window = cx.open_window(size(px(860.), px(720.)), |win, cx| {
        let studio = cx.new(|cx| Studio::with_driver(settings, driver_for_win, true, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.run_until_parked();

    // Import encrypted saved voice A and temporary voice B
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("import", cx);
    })
    .unwrap();
    cx.simulate_path_prompt_response(|_| Some(vec![wav]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        view.update(cx, |s, cx| super::set_input(&s.name, "音色甲", win, cx));
        assert!(win.try_find("authorize").is_none());
        win.click("save", cx);
    })
    .unwrap();
    cx.run_until_parked();

    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("add", cx);
    })
    .unwrap();
    cx.simulate_path_prompt_response(|_| Some(vec![wav_b]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        view.update(cx, |s, cx| super::set_input(&s.name, "音色乙", win, cx));
        assert!(win.try_find("authorize").is_none());
        win.click("once", cx);
    })
    .unwrap();
    cx.run_until_parked();

    // Select back to saved voice A so we test muted volume persistence on a saved encrypted voice too!
    let voice_a_id = cx.update(|cx| view.read(cx).lib.search("音色甲").next().unwrap().id());
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click(("voice", voice_a_id), cx);
    })
    .unwrap();
    cx.run_until_parked();

    // The default routes are ready before opening audio settings.
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        let state = view.read(cx);
        assert_eq!(
            (state.mic, state.phones, state.tier),
            (Some(0), Some(0), Some(RealtimeTier::LowLatency4))
        );
        assert!(state.start_blocker().is_none());
        win.click("choose-output", cx);
        win.render_frame(cx);
        win.click(("out", 1usize), cx); // MacBook Pro 扬声器
        win.render_frame(cx);
        assert!(win.try_find("echo-warning").is_some());

        win.click("choose-output", cx);
        win.render_frame(cx);
        win.click(("out", 0usize), cx); // 有线监听耳机
        win.render_frame(cx);
        assert!(win.try_find("echo-warning").is_none());

        win.click("preview", cx);
    })
    .unwrap();
    std::thread::sleep(Duration::from_millis(55));
    cx.executor().advance_clock(Duration::from_millis(100));
    cx.run_until_parked();
    assert_eq!(mock.preview_count.load(Ordering::Relaxed), 1);
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);

    // No manual tier selection is needed.
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert_eq!(view.read(cx).tier, Some(RealtimeTier::LowLatency4));
        assert!(view.read(cx).start_blocker().is_none());
        win.click("start", cx);
        win.render_frame(cx);
        assert_eq!(view.read(cx).run_state, RunState::Preparing);
        win.click("cancel-prepare", cx);
        win.render_frame(cx);
        assert_eq!(view.read(cx).run_state, RunState::MicOff);
        // Tier choice is remembered in the same session after cancel!
        assert_eq!(view.read(cx).tier, Some(RealtimeTier::LowLatency4));
    })
    .unwrap();
    prep_gate.store(true, Ordering::Release);
    std::thread::sleep(Duration::from_millis(25));
    cx.executor().advance_clock(Duration::from_millis(80));
    cx.run_until_parked();
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);

    // Start again -> verify stays in Preparing until first converted block enters playback queue
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    cx.update(|cx| {
        assert_eq!(view.read(cx).run_state, RunState::Preparing);
        assert_eq!(view.read(cx).input_peak, 0.0);
    });

    first_out_gate.store(true, Ordering::Release);
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(40));
        cx.run_until_parked();
    }
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Listening);
        let status = s.status_presentation(cx).1;
        assert!(
            status.contains("运算强度 弱") && !status.contains('步'),
            "{status}"
        );
        assert!(s.input_peak > 0.1);
        assert!(s.output_peak > 0.1);
    });

    // Mute -> wait for session to park -> AdjustVolume AND ApplyLevels MUST preserve RunState::Muted and parked session!
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("mute", cx);
        win.render_frame(cx);
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Muted);
        assert_eq!(s.input_peak, 0.0);
        assert_eq!(s.output_peak, 0.0);
    })
    .unwrap();
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    let prepares_before_muted_volume = mock.prepare_count.load(Ordering::Relaxed);
    cx.update_window(window.into(), |_, win, cx| {
        assert!(view.read(cx).parked.is_some());
        win.render_frame(cx);
        win.click("toggle-settings", cx);
        win.render_frame(cx);
        win.click("vol-down", cx);
        assert_eq!(view.read(cx).volume.get(), 60);
        assert_eq!(view.read(cx).run_state, RunState::Muted);
        assert!(view.read(cx).parked.is_some());

        view.update(cx, |s, cx| {
            super::set_input(&s.monitor, "42", win, cx);
        });
        win.render_frame(cx);
        win.click("levels", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(
            s.run_state,
            RunState::Muted,
            "ApplyLevels must not stop muted session"
        );
        assert!(s.parked.is_some(), "ApplyLevels must keep parked session");
        assert_eq!(s.volume.get(), 42);
        assert_eq!(s.lib.current().unwrap().levels().0, 42);
        assert_eq!(s.tier, Some(RealtimeTier::LowLatency4));
    });

    // Explicit Resume reuses the preserved parked session (zero extra prepare_session call!)
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("resume", cx);
    })
    .unwrap();
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(40));
        cx.run_until_parked();
    }
    assert_eq!(
        mock.prepare_count.load(Ordering::Relaxed),
        prepares_before_muted_volume
    );
    cx.update(|cx| assert_eq!(view.read(cx).run_state, RunState::Listening));

    // Switching voice stops active listening without auto-restarting mic, while remembering chosen tier in session!
    let voice_b_id = cx.update(|cx| view.read(cx).lib.search("音色乙").next().unwrap().id());
    let mic_opens_before = mock.mic_open_count.load(Ordering::Relaxed);
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click(("voice", voice_b_id), cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| {
        assert_eq!(view.read(cx).run_state, RunState::MicOff);
        assert_eq!(view.read(cx).lib.current().unwrap().name(), "音色乙");
        assert_eq!(view.read(cx).tier, Some(RealtimeTier::LowLatency4));
    });
    assert_eq!(
        mock.mic_open_count.load(Ordering::Relaxed),
        mic_opens_before
    );
}

#[gpui_kit::test]
fn tcc_permission_denied_restricted_late_grant_after_cancel_and_input_overflow(
    cx: &mut TestAppContext,
) {
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("ref.wav");
    voice_core::write_output(
        &wav,
        16000,
        &generate_synthetic_harmonics(80000, 16000, 212.0),
    )
    .unwrap();

    let tcc_gate = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(MockDriver {
        permission: Mutex::new(MicPermission::Denied),
        tcc_request_gate: Some(tcc_gate.clone()),
        ..MockDriver::default()
    });
    cx.update(gpui_kit::init);
    let mut view = None;
    let d = mock.clone();
    let window = cx.open_window(size(px(860.), px(720.)), |win, cx| {
        let studio = cx.new(|cx| Studio::with_driver(Settings::default(), d, true, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.run_until_parked();

    // Import temporary voice & select devices + tier
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("import", cx);
    })
    .unwrap();
    cx.simulate_path_prompt_response(|_| Some(vec![wav]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        view.update(cx, |s, cx| {
            super::set_input(&s.name, "权限与溢出测试", win, cx)
        });
        assert!(win.try_find("authorize").is_none());
        win.click("once", cx);
    })
    .unwrap();
    cx.run_until_parked();

    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        // 1. Denied TCC permission -> immediately enters Failed with System Settings guidance, zero stream opened!
        win.click("start", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert_eq!(mock.prepare_count.load(Ordering::Relaxed), 0);
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Failed);
        assert!(s.is_error);
        assert!(s.message.contains("隐私与安全性") && s.message.contains("麦克风"));
    });

    // 2. Restricted TCC permission -> immediately enters Failed with restriction guidance!
    *mock.permission.lock().unwrap() = MicPermission::Restricted;
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Failed);
        assert!(s.message.contains("策略限制"));
    });

    // 3. First-time NotDetermined TCC -> Cancel while waiting -> LATE user "Allow" must NEVER prepare or open mic!
    *mock.permission.lock().unwrap() = MicPermission::NotDetermined;
    *mock.tcc_request_result.lock().unwrap() = MicPermission::Authorized;
    tcc_gate.store(false, Ordering::Release);
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
        win.render_frame(cx);
        assert_eq!(view.read(cx).run_state, RunState::Preparing);
        assert!(view.read(cx).prepare_stage.contains("权限"));
        // User cancels while system TCC prompt is still pending!
        win.click("cancel-prepare", cx);
        win.render_frame(cx);
        assert_eq!(view.read(cx).run_state, RunState::MicOff);
    })
    .unwrap();
    // Now simulate the user clicking "Allow" late on the system dialog after cancelling in app:
    *mock.permission.lock().unwrap() = MicPermission::Authorized;
    tcc_gate.store(true, Ordering::Release);
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    assert_eq!(mock.tcc_request_count.load(Ordering::Relaxed), 1);
    assert_eq!(
        mock.prepare_count.load(Ordering::Relaxed),
        0,
        "late TCC grant after cancel must not start model preparation"
    );
    assert_eq!(
        mock.mic_open_count.load(Ordering::Relaxed),
        0,
        "late TCC grant after cancel must not open microphone"
    );
    cx.update(|cx| assert_eq!(view.read(cx).run_state, RunState::MicOff));

    // 4. First-time NotDetermined TCC -> Async Deny -> transitions to Failed with System Settings guidance!
    *mock.permission.lock().unwrap() = MicPermission::NotDetermined;
    *mock.tcc_request_result.lock().unwrap() = MicPermission::Denied;
    tcc_gate.store(false, Ordering::Release);
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    tcc_gate.store(true, Ordering::Release);
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Failed);
        assert!(s.message.contains("隐私与安全性"));
    });

    // 5. Input Ring-Buffer Overflow -> MUST report explicit fault & actionable recovery prompt (never silent exit to MicOff)!
    *mock.permission.lock().unwrap() = MicPermission::Authorized;
    *mock.live_mode.lock().unwrap() = MockLiveMode::InputRingOverflow;
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(
            s.run_state,
            RunState::Overloaded,
            "ring buffer overflow must not silently exit to MicOff"
        );
        assert!(s.is_error);
        assert!(
            s.message.contains("环形缓冲溢出") && s.message.contains("运算强度调至「很弱」"),
            "expected actionable overflow message, got: {}",
            s.message
        );
    });
}

#[gpui_kit::test]
fn failure_disconnect_and_virtual_reject(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("ref.wav");
    voice_core::write_output(
        &wav,
        16000,
        &generate_synthetic_harmonics(80000, 16000, 212.0),
    )
    .unwrap();

    let mock = Arc::new(MockDriver::default());
    cx.update(gpui_kit::init);
    let mut view = None;
    let d = mock.clone();
    let window = cx.open_window(size(px(860.), px(720.)), |win, cx| {
        let studio = cx.new(|cx| Studio::with_driver(Settings::default(), d, true, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.run_until_parked();

    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("import", cx);
    })
    .unwrap();
    cx.simulate_path_prompt_response(|_| Some(vec![wav]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        view.update(cx, |s, cx| super::set_input(&s.name, "防错音色", win, cx));
        assert!(win.try_find("authorize").is_none());
        win.click("once", cx);
    })
    .unwrap();
    cx.run_until_parked();

    // 1. Virtual output device ("BlackHole 2ch", index 2) rejected before opening mic
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("choose-output", cx);
        win.render_frame(cx);
        win.click(("out", 2usize), cx);
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    cx.update(|cx| {
        assert!(view.read(cx).is_error);
        assert!(view.read(cx).message.contains("虚拟"));
    });

    // 2. Corrupted model error during prepare -> enters RunState::Failed without opening mic
    *mock.prepare_error.lock().unwrap() = Some("SHA-256 摘要校验失败：mixed.vmpack".into());
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("choose-output", cx);
        win.render_frame(cx);
        win.click(("out", 0usize), cx);
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    for _ in 0..3 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    cx.update(|cx| {
        assert_eq!(view.read(cx).run_state, RunState::Failed);
        assert!(view.read(cx).message.contains("SHA-256"));
    });

    // 3. Mid-stream device disconnect -> enters RunState::DeviceLost, never falls back to speakers
    *mock.prepare_error.lock().unwrap() = None;
    *mock.live_mode.lock().unwrap() = MockLiveMode::Disconnect("耳机输出设备已断开或无响应".into());
    *mock.outputs.lock().unwrap() = vec!["MacBook Pro 扬声器".into()];
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::DeviceLost);
        assert!(s.phones.is_none());
        assert_eq!(s.missing_phones.as_deref(), Some("有线监听耳机"));
    });
}

#[test]
fn synthetic_continuous_stream_proves_no_dry_leak_and_handles_backlog_and_overflow() {
    // 1. Fixed 10-step on simulated slower GPU (~155 ms/block > 120 ms period) triggers clean overload stop.
    let slow_driver = MockDriver {
        live_mode: Mutex::new(MockLiveMode::SlowGpuSimulated),
        ..MockDriver::default()
    };
    let overloaded =
        run_headless_synthetic_live(&slow_driver, RealtimeTier::Standard10, 2).unwrap();
    assert!(
        overloaded["stop_reason"]
            .as_str()
            .unwrap()
            .starts_with("overloaded:"),
        "{overloaded}"
    );

    // 2. User-selected LowLatency4 (4 steps, ~52 ms/block < 120 ms) streams continuously with 0 drops & 0 overruns.
    let low4 = run_headless_synthetic_live(&slow_driver, RealtimeTier::LowLatency4, 2).unwrap();
    assert_eq!(low4["stop_reason"], "completed", "{low4}");
    assert_eq!(low4["first_output_before_input_end"], true, "{low4}");
    assert_eq!(low4["overrun_silenced_blocks"], 0, "{low4}");
    assert_eq!(low4["dropped_backlog_blocks"], 0, "{low4}");
    assert_eq!(low4["underrun_frames"], 0, "{low4}");
    assert_eq!(low4["final_steps"], 4, "{low4}");
    assert!(
        low4["input_queue_ms"]["max"].as_f64().unwrap() < 160.0,
        "{low4}"
    );

    // 3. Adaptive tier (10 -> 8 -> 6 -> 4) steps down automatically under load, bounds backlog, and completes.
    let adaptive = run_headless_synthetic_live(&slow_driver, RealtimeTier::Adaptive, 3).unwrap();
    assert_eq!(adaptive["stop_reason"], "completed", "{adaptive}");
    assert!(adaptive["downgrades"].as_u64().unwrap() >= 2, "{adaptive}");
    assert!(adaptive["final_steps"].as_u64().unwrap() <= 6, "{adaptive}");
    assert!(
        adaptive["input_queue_ms"]["max"].as_f64().unwrap() < 245.0,
        "{adaptive}"
    );

    // 4. Concurrent input ring-buffer overflow mid-inference reports InputOverflow (never silent Cancelled or Err!).
    let stop = Stop::default();
    let mut session = Session::prepare(
        SyntheticDecoder {
            slow_gpu_timing: false,
            adaptive_steps: true,
        },
        stop.clone(),
    );
    session.start_live_tier(RealtimeTier::LowLatency4).unwrap();
    let (mut in_tx, in_rx) = voice_audio::RingBuffer::new(960 * 14);
    let (out_sink, out_rx) = voice_audio::route(48000, 100, stop.clone());
    let underruns = out_rx.underruns();
    let fault = FaultFlag::default();
    for _ in 0..(12 * 960) {
        assert!(push_input_sample(&mut in_tx, 0.25, &stop, &fault));
    }
    let fault_bg = fault.clone();
    let stop_bg = stop.clone();
    let (reason, overflow_report) = run_live_worker(
        StreamEndpoints {
            input_rate: 48000,
            output_rate: 48000,
            adaptive: false,
            drain_until_eof: None,
            input_rx: in_rx,
            output_sink: out_sink,
            output_underruns: underruns,
            input_meter: Meter::default(),
            telemetry: Arc::new(LiveTelemetry::default()),
            fault,
            stop: stop.clone(),
        },
        || Ok(()),
        |frame| {
            // Simulate capture thread overflowing input ring buffer *during* active block inference!
            for _ in 0..(960 * 4) {
                if !push_input_sample(&mut in_tx, 0.25, &stop_bg, &fault_bg) {
                    break;
                }
            }
            let r = session.push(frame)?;
            let obs = BlockObservation {
                overran: r.overran(),
                steps: r.steps(),
                inference_us: r.inference_us(),
                sola_us: r.sola_us(),
            };
            Ok((r.to_vec(), obs))
        },
    )
    .unwrap();
    assert_eq!(reason, LiveStopReason::InputOverflow);
    assert_eq!(overflow_report.stop_reason, "input_ring_overflow");

    // 5. Direct dry-voice non-leak check: strictly positive dry input (+0.30) -> strictly negative wet output (-0.375).
    let stop2 = Stop::default();
    let mut session2 = Session::prepare(
        SyntheticDecoder {
            slow_gpu_timing: false,
            adaptive_steps: true,
        },
        stop2.clone(),
    );
    session2.start_live_tier(RealtimeTier::LowLatency4).unwrap();
    let (mut in_tx2, in_rx2) = voice_audio::RingBuffer::new(960 * 30);
    let (out_sink2, mut out_rx2) = voice_audio::route(48000, 100, stop2.clone());
    let underruns2 = out_rx2.underruns();
    let eof2 = Arc::new(AtomicBool::new(false));
    for _ in 0..(18 * 960) {
        in_tx2.push(0.30f32).unwrap();
    }
    eof2.store(true, Ordering::Release);

    let (reason2, report2) = run_live_worker(
        StreamEndpoints {
            input_rate: 48000,
            output_rate: 48000,
            adaptive: false,
            drain_until_eof: Some(eof2),
            input_rx: in_rx2,
            output_sink: out_sink2,
            output_underruns: underruns2,
            input_meter: Meter::default(),
            telemetry: Arc::new(LiveTelemetry::default()),
            fault: FaultFlag::default(),
            stop: stop2,
        },
        || Ok(()),
        |frame| {
            let r = session2.push(frame)?;
            let obs = BlockObservation {
                overran: r.overran(),
                steps: r.steps(),
                inference_us: r.inference_us(),
                sola_us: r.sola_us(),
            };
            Ok((r.to_vec(), obs))
        },
    )
    .unwrap();
    assert_eq!(reason2, LiveStopReason::InputCompleted);
    assert_eq!(report2.blocks_rendered, 2);

    let mut captured = vec![0f32; 16000];
    out_rx2.render(&mut captured, 1, |x| x);
    let non_silent: Vec<f32> = captured.into_iter().filter(|&x| x.abs() > 0.02).collect();
    assert!(!non_silent.is_empty());
    assert!(
        non_silent.iter().all(|&x| x < 0.0),
        "detected dry voice leak in output samples!"
    );
}

#[test]
fn windows_engine_config_and_security_contract() {
    init_platform_security().unwrap();
    let cuda_cfg = EngineConfig {
        device: Some("cuda".into()),
        ..EngineConfig::default()
    };
    assert_eq!(cuda_cfg.supported_tiers(), &RealtimeTier::ALL);
    #[cfg(target_os = "windows")]
    {
        let default_cfg = EngineConfig::default();
        assert_eq!(default_cfg.supported_tiers(), &RealtimeTier::ALL);
    }
}

#[gpui_kit::test]
fn windows_cuda_tiers_select_and_recommend_recovery_after_overload(cx: &mut TestAppContext) {
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("win_ref.wav");
    voice_core::write_output(
        &wav,
        16000,
        &generate_synthetic_harmonics(80000, 16000, 212.0),
    )
    .unwrap();

    let mock = Arc::new(MockDriver {
        tiers: &WINDOWS_SUPPORTED_TIERS,
        outputs: Mutex::new(vec![
            "有线监听耳机 (Realtek Audio)".into(),
            "桌面扬声器 (Realtek Audio)".into(),
            "Voicemeeter Input (VB-Audio Voicemeeter VAIO)".into(),
        ]),
        ..MockDriver::default()
    });

    let limited = MockDriver {
        tiers: &[RealtimeTier::Standard10],
        ..Default::default()
    };
    let err = run_headless_synthetic_live(&limited, RealtimeTier::LowLatency4, 1).unwrap_err();
    assert!(format!("{err:#}").contains("不支持档位"));

    cx.update(gpui_kit::init);
    let mut view = None;
    let d = mock.clone();
    let window = cx.open_window(size(px(860.), px(720.)), |win, cx| {
        let settings = Settings {
            library: Some(tmp.path().join("private")),
            ..Default::default()
        };
        let studio = cx.new(|cx| Studio::with_driver(settings, d, true, win, cx));
        view = Some(studio.clone());
        Root::new(studio, win, cx)
    });
    let view = view.unwrap();
    cx.run_until_parked();

    // Switch through every visible tier and finish on Standard10 for the overload check.
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        assert_eq!(view.read(cx).run_state, RunState::MicOff);
        assert_eq!(view.read(cx).tier, Some(RealtimeTier::LowLatency4));
        win.click("toggle-settings", cx);
        for (index, label) in [
            (0usize, "弱"),
            (1, "很弱"),
            (2, "中"),
            (4, "自动"),
            (3, "强"),
        ] {
            win.render_frame(cx);
            assert!(win.try_find("single-tier-badge").is_none());
            win.click(("tier", index), cx);
            assert_eq!(view.read(cx).tier, Some(WINDOWS_SUPPORTED_TIERS[index]));
            assert_eq!(view.read(cx).tier_summary(), format!("运算强度 {label}"));
            assert!(!view.read(cx).tier_tradeoff_copy().contains('步'));
        }
        win.click("import", cx);
    })
    .unwrap();

    // 2. Import 5s temporary WAV and select devices.
    cx.simulate_path_prompt_response(|_| Some(vec![wav]));
    cx.run_until_parked();
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        view.update(cx, |s, cx| {
            super::set_input(&s.name, "Win测试音色", win, cx)
        });
        assert!(win.try_find("authorize").is_none());
        win.click("once", cx);
    })
    .unwrap();
    cx.run_until_parked();

    // 3. The selection survives import and device changes.
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("choose-mic", cx);
        win.render_frame(cx);
        win.click(("in", 0usize), cx);
        win.render_frame(cx);
        win.click("choose-output", cx);
        win.render_frame(cx);
        win.click(("out", 2usize), cx); // Voicemeeter virtual device
        win.render_frame(cx);
        assert!(view.read(cx).start_blocker().is_none());
        let tradeoff = view.read(cx).tier_tradeoff_copy();
        assert!(
            tradeoff.contains("音色细节") && tradeoff.contains("负载最高"),
            "{tradeoff}"
        );

        assert_eq!(view.read(cx).tier, Some(RealtimeTier::Standard10));
        win.click("start", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert_eq!(mock.mic_open_count.load(Ordering::Relaxed), 0);
    cx.update(|cx| {
        assert!(view.read(cx).is_error);
        assert!(view.read(cx).message.contains("虚拟"));
    });

    // 4. On overload, point to an available lower tier without changing a fixed tier.
    *mock.live_mode.lock().unwrap() = MockLiveMode::SlowGpuSimulated;
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("choose-output", cx);
        win.render_frame(cx);
        win.click(("out", 0usize), cx);
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    for _ in 0..45 {
        std::thread::sleep(Duration::from_millis(40));
        cx.executor().advance_clock(Duration::from_millis(60));
        cx.run_until_parked();
        if cx.update(|cx| view.read(cx).run_state == RunState::Overloaded) {
            break;
        }
    }
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Overloaded);
        assert_eq!(s.tier, Some(RealtimeTier::Standard10));
        assert!(
            s.message.contains("运算强度调至「弱」"),
            "got: {}",
            s.message
        );
        assert!(!s.message.contains('步'));
        assert!(s.overload_guidance(4).contains("运算强度调至「很弱」"));
        assert!(s.overload_guidance(2).contains("关闭"));
    });

    *mock.live_mode.lock().unwrap() = MockLiveMode::InputRingOverflow;
    cx.update_window(window.into(), |_, win, cx| {
        win.render_frame(cx);
        win.click("start", cx);
    })
    .unwrap();
    for _ in 0..6 {
        std::thread::sleep(Duration::from_millis(15));
        cx.executor().advance_clock(Duration::from_millis(30));
        cx.run_until_parked();
    }
    cx.update(|cx| {
        let s = view.read(cx);
        assert_eq!(s.run_state, RunState::Overloaded);
        assert!(s.message.contains("环形缓冲溢出") && s.message.contains("运算强度调至「弱」"));
    });
}
