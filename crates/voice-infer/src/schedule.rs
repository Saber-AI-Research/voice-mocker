use super::{Budget, Profile};
use anyhow::{Result, ensure};
use std::time::{Duration, Instant};

/// Explicit user-selected quality vs. latency tier for real-time voice conversion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RealtimeTier {
    /// Full 10 Euler steps, fixed. Highest fidelity; requires each 120 ms block to finish under budget.
    #[default]
    Standard10,
    /// Fixed 6 Euler steps. Balanced latency/throughput vs. timbre detail.
    Balanced6,
    /// Fixed 4 Euler steps. Lower inference cost per block, trading off some timbre detail.
    LowLatency4,
    /// Fixed 2 Euler steps. Emergency high-headroom tier with noticeably reduced timbre fidelity.
    Emergency2,
    /// Starts at 10 steps and dynamically adjusts between 10 and 4 steps based on block load.
    Adaptive,
}

impl RealtimeTier {
    pub const ALL: [Self; 5] = [
        Self::LowLatency4,
        Self::Emergency2,
        Self::Balanced6,
        Self::Standard10,
        Self::Adaptive,
    ];

    pub fn initial_steps(self) -> u8 {
        match self {
            Self::Standard10 | Self::Adaptive => 10,
            Self::Balanced6 => 6,
            Self::LowLatency4 => 4,
            Self::Emergency2 => 2,
        }
    }

    pub fn adaptive(self) -> bool {
        matches!(self, Self::Adaptive)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Standard10 => "强",
            Self::Balanced6 => "中",
            Self::LowLatency4 => "弱",
            Self::Emergency2 => "很弱",
            Self::Adaptive => "自动",
        }
    }

    pub fn short_label(self) -> &'static str {
        self.label()
    }

    pub fn tradeoff_note(self) -> &'static str {
        match self {
            Self::Standard10 => "保留最多音色细节，运算负载最高。持续过载时会停止监听。",
            Self::Balanced6 => "运算负载适中，能保留较多音色细节。",
            Self::LowLatency4 => "运算负载较低，更容易保持流畅，音色细节会少一些。",
            Self::Emergency2 => "运算负载最低，音色细节可能明显减少。适合「弱」仍过载时使用。",
            Self::Adaptive => {
                "从「强」开始，设备忙时逐渐降低运算强度，最低降至「弱」。负载减轻后逐渐调回，音色细节也会随之变化。"
            }
        }
    }

    pub fn warmup_steps(self) -> &'static [u8] {
        match self {
            Self::Standard10 => &[10],
            Self::Balanced6 => &[6],
            Self::LowLatency4 => &[4],
            Self::Emergency2 => &[2],
            Self::Adaptive => &[10, 8, 6, 4],
        }
    }
}

/// Realtime only. Never change timesteps unless the caller explicitly opted in.
pub struct Schedule {
    period: Duration,
    adaptive: bool,
    steps: u8,
    spare: u8,
    pub downgrades: u64,
    pub overruns: u64,
}
impl Schedule {
    pub fn new(profile: Profile, adaptive: bool) -> Self {
        Self::with_steps(profile, 10, adaptive).expect("10 steps is valid")
    }
    pub fn for_tier(profile: Profile, tier: RealtimeTier) -> Self {
        Self::with_steps(profile, tier.initial_steps(), tier.adaptive())
            .expect("tier steps are valid")
    }
    pub fn with_steps(profile: Profile, initial_steps: u8, adaptive: bool) -> Result<Self> {
        ensure!(
            matches!(initial_steps, 2 | 4 | 6 | 8 | 10),
            "实时采样步数仅支持 2、4、6、8 或 10 步"
        );
        Ok(Self {
            period: profile.period(),
            adaptive,
            steps: initial_steps,
            spare: 0,
            downgrades: 0,
            overruns: 0,
        })
    }
    pub fn current_steps(&self) -> u8 {
        self.steps
    }
    pub fn is_adaptive(&self) -> bool {
        self.adaptive
    }
    pub fn budget(&self, start: Instant) -> Budget {
        Budget {
            deadline: Some(start + self.period * 3 / 5),
            steps: self.steps,
        }
    }
    /// Aim for 60% of the period. Upgrade only after eight consecutive blocks
    /// with headroom even at the next (more expensive) level. A true missed
    /// period discards the stale crop; SOLA will fade its previous tail to zero.
    pub fn observe(&mut self, elapsed: Duration) -> bool {
        let missed = elapsed >= self.period;
        self.overruns += u64::from(missed);
        if self.adaptive {
            let target = self.period * 3 / 5;
            if elapsed > target {
                self.spare = 0;
                if self.steps > 4 {
                    self.steps -= 2;
                    self.downgrades += 1;
                }
            } else if self.steps < 10
                && elapsed * u32::from(self.steps + 2) < target * u32::from(self.steps) * 4 / 5
            {
                self.spare += 1;
                if self.spare == 8 {
                    self.steps += 2;
                    self.spare = 0;
                }
            } else {
                self.spare = 0;
            }
        }
        missed
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intensity_labels_match_existing_sampling_modes() {
        for (tier, label, steps, adaptive) in [
            (RealtimeTier::Emergency2, "很弱", 2, false),
            (RealtimeTier::LowLatency4, "弱", 4, false),
            (RealtimeTier::Balanced6, "中", 6, false),
            (RealtimeTier::Standard10, "强", 10, false),
            (RealtimeTier::Adaptive, "自动", 10, true),
        ] {
            assert_eq!(tier.label(), label);
            assert_eq!(tier.short_label(), label);
            let schedule = Schedule::for_tier(Profile::P120_60, tier);
            assert_eq!(schedule.current_steps(), steps);
            assert_eq!(schedule.is_adaptive(), adaptive);
            let note = tier.tradeoff_note();
            assert!(note.contains("负载") && note.contains("音色细节"), "{note}");
            assert!(!note.contains('步'), "{note}");
        }
    }

    #[test]
    fn recovery_requires_consecutive_spare_blocks() {
        let mut s = Schedule::new(Profile::P120_60, true);
        for expected in [10, 8, 6, 4] {
            let now = Instant::now();
            let b = s.budget(now);
            assert_eq!(b.steps, expected);
            assert_eq!(b.deadline, Some(now + Duration::from_millis(72)));
            assert!(s.observe(Duration::from_millis(121)));
        }
        for _ in 0..4 {
            for _ in 0..7 {
                s.observe(Duration::from_millis(10));
            }
            s.observe(Duration::from_millis(68));
            assert_eq!(s.steps, 4);
        }
        for expected in [6, 8, 10] {
            for _ in 0..8 {
                s.observe(Duration::from_millis(10));
            }
            assert_eq!(s.steps, expected);
        }
        assert_eq!((s.downgrades, s.overruns), (3, 4));
        let mut fixed = Schedule::new(Profile::P120_60, false);
        assert!(fixed.observe(Duration::from_millis(121)));
        assert_eq!(fixed.steps, 10);
    }
}
