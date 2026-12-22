//! Fixed Seed Tiny preset, mono 22.05 kHz. Run on the worker, not the device callback.

mod float_mode;
pub mod frontend;
pub use float_mode::flush_denormals;

pub const BLOCK: usize = 6 * 441;
const OVERLAP: usize = 882;
const SEARCH: usize = 441;
/// Decoder crop after removing lookahead: 120 ms audio + 40 ms overlap + 20 ms search.
pub const CROP: usize = BLOCK + OVERLAP + SEARCH;

pub struct Sola {
    previous: [f32; OVERLAP],
    fade: [f32; OVERLAP],
}

#[derive(Debug, PartialEq)]
pub struct NonFinite;

impl Default for Sola {
    fn default() -> Self {
        Self {
            previous: [0.; OVERLAP],
            fade: std::array::from_fn(|i| {
                let phase = std::f32::consts::FRAC_PI_2 * i as f32 / (OVERLAP - 1) as f32;
                phase.sin().powi(2)
            }),
        }
    }
}

impl Sola {
    pub fn reset(&mut self) {
        self.previous.fill(0.);
    }

    /// Return the alignment offset. On invalid input, leave state and output untouched.
    pub fn process(
        &mut self,
        crop: &[f32; CROP],
        out: &mut [f32; BLOCK],
    ) -> Result<usize, NonFinite> {
        if !crop.iter().all(|x| x.is_finite()) {
            return Err(NonFinite);
        }
        let mut best = f64::NEG_INFINITY;
        let mut offset = 0;
        for shift in 0..=SEARCH {
            let mut dot = 0.;
            let mut energy = 1e-8_f64;
            for (&x, &p) in crop[shift..].iter().zip(&self.previous) {
                dot += x as f64 * p as f64;
                energy += x as f64 * x as f64;
            }
            let score = dot / energy.sqrt();
            if score > best {
                best = score;
                offset = shift;
            }
        }
        let aligned = &crop[offset..];
        out.copy_from_slice(&aligned[..BLOCK]);
        for ((x, &p), &w) in out.iter_mut().zip(&self.previous).zip(&self.fade) {
            *x = (w as f64 * *x as f64 + (1. - w as f64) * p as f64) as f32;
        }
        self.previous
            .copy_from_slice(&aligned[BLOCK..BLOCK + OVERLAP]);
        Ok(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_at_last_candidate_and_resets_history() {
        let mut sola = Sola::default();
        let mut out = [0.; BLOCK];
        let mut crop = [0.; CROP];
        crop[BLOCK] = 1.;
        assert_eq!(sola.process(&crop, &mut out), Ok(0));
        crop[SEARCH] = 1.;
        crop[BLOCK + SEARCH] = 1.;
        assert_eq!(sola.process(&crop, &mut out), Ok(SEARCH));
        assert_eq!(out[0], 1.);
        sola.reset();
        assert_eq!(sola.process(&[0.; CROP], &mut out), Ok(0));
        assert_eq!(out, [0.; BLOCK]);
    }

    #[test]
    fn preserves_boundary_and_rejects_invalid_block() {
        let mut sola = Sola::default();
        let mut out = [0.; BLOCK];
        sola.process(&[0.5; CROP], &mut out).unwrap();
        assert_eq!(out[0], 0.);
        assert!(out.windows(2).all(|p| p[0] <= p[1]));
        let before = out;
        assert_eq!(sola.process(&[f32::NAN; CROP], &mut out), Err(NonFinite));
        assert_eq!(out, before);
        sola.process(&[-0.5; CROP], &mut out).unwrap();
        assert_eq!(out[0], before[BLOCK - 1]);
        assert_eq!(out[OVERLAP - 1], -0.5);
        assert!(out.windows(2).all(|p| (p[0] - p[1]).abs() < 0.002));
    }
}
