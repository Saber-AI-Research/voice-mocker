//! Whole-block contract. Each instance owns one loaded model and bound voice.
mod noise;
mod schedule;
use anyhow::Result;
pub use noise::Noise;
pub use schedule::{RealtimeTier, Schedule};
use std::time::{Duration, Instant};
use voice_dsp::CROP;

pub const HISTORY: usize = 137 * 320;
pub const METRICS_SCHEMA: &str = "vm-metrics/2";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    P120_60,
    P80_40,
}
impl Profile {
    pub fn period(self) -> Duration {
        Duration::from_millis(match self {
            Self::P120_60 => 120,
            Self::P80_40 => 80,
        })
    }
}
#[derive(Clone, Copy)]
pub struct Budget {
    pub deadline: Option<Instant>,
    pub steps: u8,
}
impl Budget {
    pub const OFFLINE: Self = Self {
        deadline: None,
        steps: 10,
    };
}
/// Borrowed, in-memory Tiny voice prepared by the local reference encoder.
#[derive(Clone, Copy)]
pub struct PreparedVoice<'a> {
    pub style: &'a [f32],
    pub mel: &'a [f32],
    pub prompt: &'a [f32],
}
pub struct BlockInput<'a> {
    pub history: &'a [f32],
    pub seed: u64,
    pub index: u64,
}
#[derive(Clone, Copy, Default)]
pub struct BlockStats {
    /// XLS-R, regulator, entire Euler loop, HiFT. None for opaque graphs.
    pub stage_us: Option<[u64; 4]>,
}
pub struct Caps {
    pub provider: &'static str,
    pub profile: Profile,
    pub adaptive_steps: bool,
    pub realtime: bool,
}
pub trait Backend: Send {
    fn caps(&self) -> Caps;
    /// Specialized plans may only contain the grids prepared for one tier.
    fn supports_tier(&self, tier: RealtimeTier) -> bool {
        tier == RealtimeTier::Standard10 || self.caps().adaptive_steps
    }
    fn block(
        &mut self,
        input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats>;
    fn reset(&mut self);
}
