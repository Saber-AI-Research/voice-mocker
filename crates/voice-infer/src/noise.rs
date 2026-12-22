//! Stateless Philox4x32-10. No coupling between stages, warm-ups, or dropped blocks.
use std::f64::consts::TAU;

fn words(seed: u64, block: u64, stage: u32, group: u32) -> [u32; 4] {
    let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
    let mut v = [group, stage, block as u32, (block >> 32) as u32];
    for _ in 0..10 {
        let x = u64::from(v[0]) * 0xd2511f53;
        let y = u64::from(v[2]) * 0xcd9e8d57;
        v = [
            (y >> 32) as u32 ^ v[1] ^ k0,
            y as u32,
            (x >> 32) as u32 ^ v[3] ^ k1,
            x as u32,
        ];
        k0 = k0.wrapping_add(0x9e3779b9);
        k1 = k1.wrapping_add(0xbb67ae85);
    }
    v
}
fn uniform(x: u32) -> f64 {
    (f64::from(x) + 0.5) / 4294967296.
}
fn normal(seed: u64, block: u64, stage: u32, out: &mut [f32]) {
    let (groups, tail) = out.as_chunks_mut::<4>();
    assert!(tail.is_empty());
    for (i, group) in groups.iter_mut().enumerate() {
        let u = words(seed, block, stage, i as u32).map(uniform);
        for j in [0, 2] {
            let r = libm::sqrt(-2. * libm::log(u[j]));
            let (s, c) = libm::sincos(TAU * u[j + 1]);
            group[j] = (r * c) as f32;
            group[j + 1] = (r * s) as f32;
        }
    }
}
pub struct Noise {
    pub cfm: Box<[f32]>,
    pub phase: [f32; 9],
    pub excitation: Box<[f32]>,
}
impl Default for Noise {
    fn default() -> Self {
        Self {
            cfm: vec![0.; 80 * 63].into(),
            phase: [0.; 9],
            excitation: vec![0.; 9 * 16128].into(),
        }
    }
}
impl Noise {
    pub fn fill(&mut self, seed: u64, block: u64) {
        normal(seed, block, 0, &mut self.cfm);
        for (i, x) in self.phase.iter_mut().enumerate() {
            let w = words(seed, block, 1, (i / 4) as u32);
            *x = if i == 0 {
                0.
            } else {
                ((uniform(w[i % 4]) - 0.5) * TAU) as f32
            };
        }
        normal(seed, block, 2, &mut self.excitation);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn random123_and_python_bits() {
        assert_eq!(
            words(0, 0, 0, 0),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        let mut n = Noise::default();
        for (seed, index) in [(1234, 0), (u64::MAX, 0x123456789abcdef0)] {
            n.fill(seed, index);
            let result = std::process::Command::new(if cfg!(windows) { "python" } else { "python3" })
                .args([
                    "-IB",
                    "-S",
                    "../../research/ref/philox.py",
                    &seed.to_string(),
                    &index.to_string(),
                ])
                .output()
                .unwrap();
            assert!(result.status.success());
            let bytes = n
                .cfm
                .iter()
                .chain(&n.phase)
                .chain(&n.excitation)
                .flat_map(|x| x.to_le_bytes());
            assert!(bytes.eq(result.stdout));
        }
    }
}
