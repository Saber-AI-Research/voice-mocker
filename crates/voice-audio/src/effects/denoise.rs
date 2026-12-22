use anyhow::{Result, ensure};
use nnnoiseless::DenoiseState;
use zeroize::Zeroizing;

const HOP: usize = DenoiseState::FRAME_SIZE;
const FRAME: usize = 2 * HOP;

pub(super) struct Denoiser {
    state: Box<DenoiseState<'static>>,
    scaled: Zeroizing<[f32; HOP]>,
    clean: Zeroizing<[f32; FRAME]>,
    first: bool,
}

impl Denoiser {
    pub fn new() -> Box<Self> {
        // easyfft caches plans and scratch per thread. Prime them before capture,
        // without seeding the live GRU or pitch history with a test signal.
        DenoiseState::new().process_frame(&mut [0.; HOP], &[0.; HOP]);
        Box::new(Self {
            state: DenoiseState::new(),
            scaled: Zeroizing::new([0.; HOP]),
            clean: Zeroizing::new([0.; FRAME]),
            first: true,
        })
    }

    pub fn process(&mut self, frame: &[f32]) -> Result<&[f32]> {
        ensure!(
            frame.len() == FRAME && frame.iter().all(|x| x.is_finite()),
            "降噪需要有效的 48 kHz 单声道 20 ms 帧"
        );
        for (input, output) in frame
            .as_chunks::<HOP>()
            .0
            .iter()
            .zip(self.clean.as_chunks_mut::<HOP>().0)
        {
            // RNNoise expects floats in signed PCM16 units. Keep the entire
            // path floating point, including the samples near the noise floor.
            for (dst, &src) in self.scaled.iter_mut().zip(input) {
                *dst = (src * 32768.).clamp(-32768., 32767.);
            }
            self.state.process_frame(output, &self.scaled[..]);
            if self.first {
                output.fill(0.);
                self.first = false;
            } else {
                for sample in output {
                    *sample = (*sample / 32768.).clamp(-1., 1.);
                }
            }
        }
        ensure!(
            self.clean.iter().all(|x| x.is_finite()),
            "降噪输出含无效样点"
        );
        Ok(&self.clean[..])
    }
}
