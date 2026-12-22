//! Session-scoped stages around the live decoder. Construct on the worker thread,
//! before starting capture. Dropping the stream also discards both histories.
mod denoise;
mod natural;

use super::{BlockObservation, StreamReport};
use anyhow::{Result, ensure};
use denoise::Denoiser;
use natural::Natural;
use serde::Serialize;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EffectsConfig {
    pub denoise: bool,
    pub natural: bool,
}

#[derive(Default)]
pub struct LiveEffects {
    denoiser: Option<Box<Denoiser>>,
    natural: Option<Natural>,
    input_time: Duration,
    output_time: Duration,
}

impl LiveEffects {
    pub fn new(config: EffectsConfig) -> Self {
        Self {
            denoiser: config.denoise.then(Denoiser::new),
            natural: config.natural.then(Natural::new),
            ..Self::default()
        }
    }

    /// Process only model output on the return path. Empty pushes are normal while
    /// collecting context, and must neither advance nor clear the output filters.
    pub fn push<B: AsMut<[f32]>>(
        &mut self,
        frame_48k: &[f32],
        convert: impl FnOnce(&[f32]) -> Result<(B, BlockObservation)>,
    ) -> Result<(B, BlockObservation)> {
        let input = if let Some(stage) = &mut self.denoiser {
            let start = Instant::now();
            let clean = stage.process(frame_48k)?;
            self.input_time += start.elapsed();
            clean
        } else {
            frame_48k
        };
        let (mut converted, obs) = convert(input)?;
        if let Some(stage) = &mut self.natural {
            let pcm = converted.as_mut();
            if !pcm.is_empty() {
                let start = Instant::now();
                ensure!(pcm.iter().all(|x| x.is_finite()), "美声输入含无效样点");
                if obs.overran || pcm.iter().all(|&x| x == 0.) {
                    // Keep the engine's silence/transition exactly as supplied.
                    stage.reset();
                } else {
                    stage.process(pcm);
                    ensure!(pcm.iter().all(|x| x.is_finite()), "美声输出含无效样点");
                }
                self.output_time += start.elapsed();
            }
        }
        Ok((converted, obs))
    }

    /// Account for RNNoise's analysis hop separately from decoder inference.
    /// This remains an estimate. Worker CPU time can overlap the playback cushion.
    pub fn finish(&self, mut report: StreamReport) -> StreamReport {
        if self.denoiser.is_some()
            && let Some(ms) = &mut report.estimated_steady_e2e_ms
        {
            *ms += 10.;
        }
        report
    }

    pub fn processing_time(&self) -> (Duration, Duration) {
        (self.input_time, self.output_time)
    }
}
