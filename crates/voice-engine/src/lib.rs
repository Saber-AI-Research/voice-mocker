//! Seed Tiny streaming cadence and CPU SOLA.
use anyhow::{Result, ensure};
use std::time::{Duration, Instant};
pub use voice_backend_ort::{Backend, Bundle, Encoder, Preparation};
use voice_core::Stop;
use voice_dsp::{BLOCK, CROP, Sola};
use zeroize::Zeroizing;

pub const FRAME: usize = 960;
use voice_infer::Schedule;
pub use voice_infer::{
    Backend as Decoder, BlockInput, BlockStats, Budget, Caps, HISTORY, METRICS_SCHEMA, Profile,
    RealtimeTier,
};
const METRIC_LIMIT: usize = 30000;
/// No heap ownership or lifetime coupling to Session. Unused prefix is never routed.
pub struct Rendered {
    pcm: Zeroizing<[f32; BLOCK]>,
    skip: usize,
    overran: bool,
    silenced: bool,
    steps: u8,
    inference_us: u64,
    sola_us: u64,
}
impl Rendered {
    pub fn overran(&self) -> bool {
        self.overran
    }
    pub fn silenced(&self) -> bool {
        self.silenced
    }
    pub fn steps(&self) -> u8 {
        self.steps
    }
    pub fn inference_us(&self) -> u64 {
        self.inference_us
    }
    pub fn sola_us(&self) -> u64 {
        self.sola_us
    }
}
impl AsRef<[f32]> for Rendered {
    fn as_ref(&self) -> &[f32] {
        &self.pcm[self.skip..]
    }
}
impl std::ops::Deref for Rendered {
    type Target = [f32];
    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}
#[derive(PartialEq)]
enum Phase {
    Ready,
    Drained,
    Cancelled,
}
pub struct Session<D> {
    backend: D,
    stop: Stop,
    phase: Phase,
    history: Zeroizing<Vec<f32>>,
    decimator: voice_dsp::frontend::Decimator,
    sola: Sola,
    input: usize,
    output: usize,
    next: usize,
    pub inference_us: Vec<u64>,
    pub sola_us: Vec<u64>,
    /// Chosen alignment in samples, paired with each recorded SOLA timing.
    pub sola_offsets: Vec<usize>,
    pub stage_us: [Vec<u64>; 4],
    index: u64,
    schedule: Option<Schedule>,
    playout_slack: Duration,
}
impl<D: Decoder> Session<D> {
    pub fn prepare(backend: D, stop: Stop) -> Self {
        Self {
            backend,
            stop,
            phase: Phase::Ready,
            history: Zeroizing::new(vec![0.; HISTORY]),
            decimator: Default::default(),
            sola: Sola::default(),
            input: 0,
            output: 0,
            next: 12 * FRAME,
            inference_us: Vec::with_capacity(METRIC_LIMIT),
            sola_us: Vec::with_capacity(METRIC_LIMIT),
            sola_offsets: Vec::with_capacity(METRIC_LIMIT),
            stage_us: std::array::from_fn(|_| Vec::with_capacity(METRIC_LIMIT)),
            schedule: None,
            playout_slack: Duration::ZERO,
            index: 0,
        }
    }
    /// Provide the currently buffered playback duration ahead of this block so minor jitter
    /// around 120 ms keeps valid converted audio whenever the output buffer can still play on time.
    pub fn set_playout_slack(&mut self, slack: Duration) {
        self.playout_slack = slack;
    }
    /// Explicit opt-in only: reduced timesteps change the sound. A comparison-only
    /// backend must never open the microphone and silently accumulate a backlog.
    pub fn start_live(&mut self, adaptive: bool) -> Result<()> {
        self.start_live_tier(if adaptive {
            RealtimeTier::Adaptive
        } else {
            RealtimeTier::Standard10
        })
    }
    pub fn start_live_tier(&mut self, tier: RealtimeTier) -> Result<()> {
        let caps = self.backend.caps();
        ensure!(
            caps.realtime && caps.profile == Profile::P120_60,
            "此后端或档位仅支持离线对照，不能实时监听"
        );
        ensure!(
            self.backend.supports_tier(tier),
            "当前模型未准备所选变声档位"
        );
        self.warm_up_steps(tier.warmup_steps())?;
        self.schedule = Some(Schedule::for_tier(caps.profile, tier));
        Ok(())
    }
    /// Re-arm an already warmed live session (e.g. unmuting) with completely clean state.
    pub fn reset_live(&mut self, stop: Stop, tier: RealtimeTier) -> Result<()> {
        let caps = self.backend.caps();
        ensure!(
            caps.realtime && caps.profile == Profile::P120_60,
            "此后端或档位仅支持离线对照，不能实时监听"
        );
        ensure!(
            self.backend.supports_tier(tier),
            "当前模型未准备所选变声档位"
        );
        self.reset(stop);
        self.schedule = Some(Schedule::for_tier(caps.profile, tier));
        Ok(())
    }
    pub fn schedule(&self) -> Option<&Schedule> {
        self.schedule.as_ref()
    }
    /// Validate the block graph on silence before requesting microphone access.
    pub fn warm_up(&mut self) -> Result<()> {
        self.warm_up_steps(&[10])
    }
    pub fn warm_up_steps(&mut self, steps_list: &[u8]) -> Result<()> {
        ensure!(
            self.phase == Phase::Ready && self.input == 0 && !self.stop.cancelled(),
            "会话不可预热"
        );
        let mut crop = Zeroizing::new([0.; CROP]);
        for &steps in steps_list {
            ensure!(!self.stop.cancelled(), "预热已取消");
            self.backend.block(
                BlockInput {
                    history: &self.history,
                    seed: 1234,
                    index: 0,
                },
                Budget {
                    deadline: None,
                    steps,
                },
                &mut crop,
            )?;
            ensure!(
                crop.iter().all(|x| x.is_finite()) && !self.stop.cancelled(),
                "预热失败或已取消"
            );
        }
        self.backend.reset();
        Ok(())
    }
    pub fn timestamp(&self) -> (usize, usize) {
        (self.input, self.output)
    }
    pub fn cancel(&mut self) {
        self.stop.cancel();
        self.fail();
    }
    /// Retire the session after an internal error without touching the shared stop token.
    /// Cancelling it here would make a model failure look like a user-requested stop to the
    /// audio worker, which then returns to standby without ever surfacing the error.
    fn fail(&mut self) {
        self.phase = Phase::Cancelled;
        self.history.fill(0.);
        self.decimator.reset();
        self.sola.reset();
        self.playout_slack = Duration::ZERO;
    }
    pub fn reset(&mut self, stop: Stop) {
        self.cancel();
        self.stop = stop;
        self.phase = Phase::Ready;
        self.input = 0;
        self.output = 0;
        self.next = 12 * FRAME;
        self.inference_us.clear();
        self.sola_us.clear();
        self.sola_offsets.clear();
        self.stage_us.iter_mut().for_each(Vec::clear);
        self.index = 0;
        self.schedule = None;
        self.backend.reset();
    }
    fn render(&mut self) -> Result<Rendered> {
        let start = Instant::now();
        let mut crop = Zeroizing::new([0.; CROP]);
        let budget = self
            .schedule
            .as_ref()
            .map_or(Budget::OFFLINE, |s| s.budget(start));
        let stats = self.backend.block(
            BlockInput {
                history: &self.history,
                seed: 1234,
                index: self.index,
            },
            budget,
            &mut crop,
        )?;
        self.index += 1;
        let duration = start.elapsed();
        let elapsed = duration.as_micros() as u64;
        let overran = self.schedule.as_mut().is_some_and(|s| s.observe(duration));
        let usable_slack = self.playout_slack.saturating_sub(Duration::from_millis(6));
        self.playout_slack = Duration::ZERO;
        let silenced = if self.schedule.is_some() {
            if usable_slack.is_zero() {
                overran
            } else {
                duration > usable_slack
            }
        } else {
            false
        };
        if silenced {
            crop.fill(0.);
        }
        let mut output = Zeroizing::new([0.; BLOCK]);
        let sola = Instant::now();
        let offset = self
            .sola
            .process(&crop, &mut output)
            .map_err(|_| anyhow::anyhow!("推理产生非有限值"))?;
        let sola_elapsed = sola.elapsed().as_micros() as u64;
        ensure!(!self.stop.cancelled(), "会话取消");
        if self.inference_us.len() < METRIC_LIMIT {
            self.inference_us.push(elapsed);
            if let Some(times) = stats.stage_us {
                for (samples, t) in self.stage_us.iter_mut().zip(times) {
                    samples.push(t);
                }
            }
            self.sola_us.push(sola_elapsed);
            self.sola_offsets.push(offset);
        }
        let skip = if self.output == 0 { 20 } else { 0 };
        self.output += BLOCK - skip;
        Ok(Rendered {
            pcm: output,
            skip,
            overran,
            silenced,
            steps: budget.steps,
            inference_us: elapsed,
            sola_us: sola_elapsed,
        })
    }
    fn advance(&mut self, frame: &[f32]) -> Result<Rendered> {
        ensure!(!self.stop.cancelled(), "会话取消");
        let mut padded = Zeroizing::new([0.; FRAME]);
        padded[..frame.len()].copy_from_slice(frame);
        self.history.copy_within(320.., 0);
        self.decimator
            .process(&padded, (&mut self.history[HISTORY - 320..]).try_into()?);
        self.input += FRAME;
        if self.input < self.next {
            return Ok(Rendered {
                pcm: Zeroizing::new([0.; BLOCK]),
                skip: BLOCK,
                overran: false,
                silenced: false,
                steps: self.schedule.as_ref().map_or(10, Schedule::current_steps),
                inference_us: 0,
                sola_us: 0,
            });
        }
        self.next += 6 * FRAME;
        self.render()
    }
    pub fn push(&mut self, frame: &[f32]) -> Result<Rendered> {
        let _mode = self.schedule.as_ref().map(|_| voice_dsp::flush_denormals());
        ensure!(
            self.phase == Phase::Ready
                && frame.len() == FRAME
                && frame.iter().all(|x| x.is_finite()),
            "会话状态或 20 ms 输入无效"
        );
        let result = self.advance(frame);
        if result.is_err() {
            self.fail();
        }
        result
    }
    /// The only path allowed to pad. A stop, error or device change must call cancel instead.
    pub fn drain(&mut self, tail: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            self.phase == Phase::Ready
                && !self.stop.cancelled()
                && tail.len() < FRAME
                && tail.iter().all(|x| x.is_finite()),
            "无效排尾或会话已结束"
        );
        let samples = self.input + tail.len();
        let target = samples * 441 / 960;
        let mut result = vec![];
        let mut part = tail;
        while self.output < target {
            match self.advance(part) {
                Ok(block) => result.extend_from_slice(&block),
                Err(e) => {
                    self.fail();
                    return Err(e);
                }
            }
            part = &[];
        }
        result.truncate(result.len() - (self.output - target));
        self.input = samples;
        self.output = target;
        self.phase = Phase::Drained;
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Fake;
    impl Decoder for Fake {
        fn caps(&self) -> Caps {
            Caps {
                provider: "test",
                profile: Profile::P120_60,
                adaptive_steps: true,
                realtime: true,
            }
        }
        fn block(
            &mut self,
            _: BlockInput<'_>,
            _: Budget,
            out: &mut [f32; CROP],
        ) -> Result<BlockStats> {
            out.fill(0.25);
            Ok(BlockStats::default())
        }
        fn reset(&mut self) {}
    }
    #[test]
    fn specialized_session_checks_the_prepared_tier_on_start_and_resume() {
        struct FixedFour;
        impl Decoder for FixedFour {
            fn caps(&self) -> Caps {
                Caps {
                    adaptive_steps: false,
                    ..Fake.caps()
                }
            }
            fn supports_tier(&self, tier: RealtimeTier) -> bool {
                tier == RealtimeTier::LowLatency4
            }
            fn block(
                &mut self,
                input: BlockInput<'_>,
                budget: Budget,
                out: &mut [f32; CROP],
            ) -> Result<BlockStats> {
                assert_eq!(budget.steps, 4);
                Fake.block(input, budget, out)
            }
            fn reset(&mut self) {}
        }
        let mut s = Session::prepare(FixedFour, Stop::default());
        assert!(s.start_live_tier(RealtimeTier::Standard10).is_err());
        s.start_live_tier(RealtimeTier::LowLatency4).unwrap();
        assert!(
            s.reset_live(Stop::default(), RealtimeTier::Adaptive)
                .is_err()
        );
        s.reset_live(Stop::default(), RealtimeTier::LowLatency4)
            .unwrap();
        assert_eq!(s.schedule().unwrap().current_steps(), 4);
    }
    struct Broken;
    impl Decoder for Broken {
        fn caps(&self) -> Caps {
            Fake.caps()
        }
        fn block(
            &mut self,
            _: BlockInput<'_>,
            _: Budget,
            _: &mut [f32; CROP],
        ) -> Result<BlockStats> {
            anyhow::bail!("推理失败")
        }
        fn reset(&mut self) {}
    }
    #[test]
    fn backend_failure_retires_session_without_faking_a_user_stop() {
        let stop = Stop::default();
        let mut s = Session::prepare(Broken, stop.clone());
        for _ in 0..11 {
            assert!(s.push(&[0.; 960]).unwrap().is_empty());
        }
        let err = s.push(&[0.; 960]).err().unwrap();
        assert!(err.to_string().contains("推理失败"));
        // The shared token stays untouched so callers can tell the failure from a stop request.
        assert!(!stop.cancelled());
        assert!(s.push(&[0.; 960]).is_err());
        s.cancel();
        assert!(stop.cancelled());
    }
    #[test]
    fn reference_cadence_and_no_cancel_tail() {
        let mut s = Session::prepare(Fake, Stop::default());
        let mut n = 0;
        for i in 1..=426 {
            let out = s.push(&[0.; 960]).unwrap();
            if i < 12 {
                assert!(out.is_empty());
            }
            if i == 12 {
                assert_eq!(out.len(), 2626);
            }
            n += out.len();
        }
        assert_eq!(n, 70 * 2646 - 20);
        assert_eq!(s.drain(&[]).unwrap().len(), 2666);
        assert_eq!(s.timestamp(), (426 * 960, 187866));
        assert_eq!(s.sola_offsets.len(), 72);
        assert_eq!(s.sola_offsets[0], 0);
        assert!(s.drain(&[]).is_err());
        s.reset(Stop::default());
        assert!(s.sola_offsets.is_empty());
        s.push(&[0.; 960]).unwrap();
        s.cancel();
        assert!(s.drain(&[]).is_err());
        assert!(s.push(&[0.; 960]).is_err());
        s.reset(Stop::default());
        assert_eq!(s.drain(&[0.; 959]).unwrap().len(), 440);
    }
}
