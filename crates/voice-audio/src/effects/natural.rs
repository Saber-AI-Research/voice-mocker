//! Gentle voicing for the 22.05 kHz mono SOLA stream. No lookahead, pitch
//! shift, automatic makeup gain or per-sample transcendental functions.
use std::f32::consts::{FRAC_1_SQRT_2, TAU};

const RATE: f32 = 22_050.;

struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}

impl Biquad {
    // Audio EQ Cookbook, normalized once at session creation.
    fn new(b: [f32; 3], a: [f32; 3]) -> Self {
        Self {
            b: b.map(|v| v / a[0]),
            a: [a[1] / a[0], a[2] / a[0]],
            z: [0.; 2],
        }
    }

    fn highpass(hz: f32) -> Self {
        let (sin, cos) = (TAU * hz / RATE).sin_cos();
        let alpha = sin * FRAC_1_SQRT_2;
        let b = (1. + cos) * 0.5;
        Self::new([b, -2. * b, b], [1. + alpha, -2. * cos, 1. - alpha])
    }

    fn peak(hz: f32, q: f32, db: f32) -> Self {
        let (sin, cos) = (TAU * hz / RATE).sin_cos();
        let alpha = sin / (2. * q);
        let gain = 10_f32.powf(db / 40.);
        Self::new(
            [1. + alpha * gain, -2. * cos, 1. - alpha * gain],
            [1. + alpha / gain, -2. * cos, 1. - alpha / gain],
        )
    }

    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

pub(super) struct Natural {
    eq: [Biquad; 4],
    envelope: f32,
    attack: f32,
    release: f32,
}

impl Natural {
    pub fn new() -> Self {
        let coefficient = |seconds: f32| 1. - (-1. / (RATE * seconds)).exp();
        Self {
            eq: [
                Biquad::highpass(65.),
                Biquad::peak(280., 0.85, -1.2),
                Biquad::peak(2900., 0.9, 1.),
                Biquad::peak(6500., 1.4, -1.5),
            ],
            envelope: 0.,
            attack: coefficient(0.004),
            release: coefficient(0.110),
        }
    }

    pub fn reset(&mut self) {
        for filter in &mut self.eq {
            filter.z = [0.; 2];
        }
        self.envelope = 0.;
    }

    pub fn process(&mut self, pcm: &mut [f32]) {
        for sample in pcm {
            let mut x = *sample;
            for filter in &mut self.eq {
                x = filter.tick(x);
            }
            let delta = x.abs() - self.envelope;
            self.envelope += delta
                * if delta > 0. {
                    self.attack
                } else {
                    self.release
                };
            // Reduce only the portion of the envelope above the threshold.
            if self.envelope > 0.35 {
                x *= 0.55 + 0.45 * 0.35 / self.envelope;
            }
            // Continuous slope at the knee, asymptote at 0.98 full scale.
            let excess = x.abs() - 0.82;
            *sample = if excess > 0. {
                (0.82 + 0.16 * (excess / (0.16 + excess))).copysign(x)
            } else {
                x
            };
        }
    }
}
