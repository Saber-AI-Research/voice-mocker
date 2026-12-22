//! Fixed rn/gate/gt-off front end. Keep filter history between device frames.
use std::f64::consts::PI;

pub struct Decimator {
    taps: [f64; 91],
    carry: [f32; 90],
}
impl Default for Decimator {
    fn default() -> Self {
        // firwin(91, 7500, fs=48000): Hamming-windowed sinc with unit DC gain.
        let mut taps = std::array::from_fn(|i| {
            let x = i as f64 - 45.;
            let cutoff = 7500. / 24000.;
            let sinc = if i == 45 {
                cutoff
            } else {
                (PI * x * cutoff).sin() / (PI * x)
            };
            sinc * (0.54 + 0.46 * (PI * x / 45.).cos())
        });
        let dc = taps.iter().sum::<f64>();
        for h in &mut taps {
            *h /= dc;
        }
        Self {
            taps,
            carry: [0.; 90],
        }
    }
}
impl Decimator {
    pub fn reset(&mut self) {
        self.carry.fill(0.);
    }
    /// Equivalent to causal convolution followed by [::3]. Group delay: 45 input samples.
    pub fn process(&mut self, input: &[f32; 960], output: &mut [f32; 320]) {
        let mut window = [0.; 1050];
        window[..90].copy_from_slice(&self.carry);
        window[90..].copy_from_slice(input);
        for (sample, span) in output.iter_mut().zip(window.windows(91).step_by(3)) {
            *sample = self
                .taps
                .iter()
                .zip(span.iter().rev())
                .map(|(h, &x)| h * x as f64)
                .sum::<f64>() as f32;
        }
        self.carry.copy_from_slice(&input[870..]);
    }
}
/// Population variance, not sample variance. f64 accumulation avoids flat fp32 reduction error.
pub fn normalize_xlsr(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
    if input.is_empty() {
        return;
    }
    let mean = input.iter().map(|&x| x as f64).sum::<f64>() / input.len() as f64;
    let var = input
        .iter()
        .map(|&x| (x as f64 - mean).powi(2))
        .sum::<f64>()
        / input.len() as f64;
    let scale = (var + 1e-7).sqrt().recip();
    for (y, &x) in output.iter_mut().zip(input) {
        *y = ((x as f64 - mean) * scale) as f32;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn impulse_spans_frames_and_reset_clears_delay() {
        let mut d = Decimator::default();
        let mut input = [0.; 960];
        let mut y = [0.; 320];
        input[957] = 1.;
        d.process(&input, &mut y);
        assert!((y[319] - 0.000110497895).abs() < 1e-9);
        d.process(&[0.; 960], &mut y);
        assert!((y[14] - 0.31278124).abs() < 1e-7);
        assert_eq!(y[13], y[15]);
        d.process(&[1.; 960], &mut y);
        assert!(y[30..].iter().all(|&x| x == 1.));
        d.reset();
        d.process(&[0.; 960], &mut y);
        assert_eq!(y, [0.; 320]);
    }
    #[test]
    fn population_moments_and_silence() {
        let mut y = [0.; 4];
        normalize_xlsr(&[0.; 4], &mut y);
        assert_eq!(y, [0.; 4]);
        normalize_xlsr(&[0., 1., 2., 3.], &mut y);
        assert!((y[0] + 1.3416407).abs() < 1e-6);
        assert_eq!(y[3], -y[0]);
    }
}
