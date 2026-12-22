#[cfg(feature = "parity")]
use super::{Backend, Graphs};
use super::{CROP, HISTORY};
use anyhow::{Context, Result, ensure};
use ort::{
    session::{Session, SessionOutputs},
    value::TensorRef,
};
use std::time::Instant;
use voice_infer::BlockStats;
use zeroize::Zeroizing;
pub(super) struct Draws<'a> {
    pub noise: &'a [f32],
    pub phase: &'a [f32],
    pub excitation: &'a [f32],
}

pub(super) struct Stages<'a>(pub &'a mut [Session; 4]);

fn tensor<'a>(out: &'a SessionOutputs<'_>, key: &str, dims: &[i64]) -> Result<&'a [f32]> {
    let (shape, data) = out
        .get(key)
        .with_context(|| format!("缺少输出 {key}"))?
        .try_extract_tensor::<f32>()?;
    ensure!(
        &shape[..] == dims && data.iter().all(|v| v.is_finite()),
        "{key} 形状或数值无效"
    );
    Ok(data)
}

impl Stages<'_> {
    pub fn run(
        &mut self,
        features: &[f32],
        normalized: &[f32],
        draws: Draws<'_>,
        steps: u8,
        mut visit: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<([f32; CROP], BlockStats)> {
        ensure!(matches!(steps, 4 | 6 | 8 | 10), "无效步数");
        let Draws {
            noise,
            phase,
            excitation,
        } = draws;
        let [xlsr, regulator, dit, hift] = &mut *self.0;
        let (style, rest) = features.split_at(192);
        let (mel, prompt) = rest.split_at(80 * 430);
        visit("style", style)?;
        visit("ref_mel", mel)?;
        visit("prompt", prompt)?;
        visit("normalized", normalized)?;
        let start = Instant::now();
        let out = xlsr.run(ort::inputs![TensorRef::from_array_view((
            [1, HISTORY],
            normalized
        ))?])?;
        let semantic = tensor(&out, "xlsr", &[1, 136, 1024])?;
        visit("xlsr", semantic)?;
        let reg_start = Instant::now();
        let reg = regulator.run(ort::inputs![TensorRef::from_array_view((
            [1, 136, 1024],
            semantic
        ))?])?;
        let cond = tensor(&reg, "regulator", &[1, 63, 384])?;
        visit("regulator", cond)?;
        ensure!(noise.len() == 80 * 63, "CFM 噪声长度错误");
        let dit_start = Instant::now();
        let mut z = Zeroizing::new(noise.to_vec());
        // Match torch.linspace's two-sided grid. Keep the prompt state zero at each step.
        let grid: [f32; 11] = std::array::from_fn(|i| i as f32 / f32::from(steps));
        for (i, span) in grid[..=usize::from(steps)].windows(2).enumerate() {
            let result = dit.run(ort::inputs![
                TensorRef::from_array_view(([1, 80, 63], z.as_slice()))?,
                TensorRef::from_array_view(([1], &span[..1]))?,
                TensorRef::from_array_view(([1, 192], style))?,
                TensorRef::from_array_view(([1, 80, 430], mel))?,
                TensorRef::from_array_view(([1, 430, 384], prompt))?,
                TensorRef::from_array_view(([1, 63, 384], cond))?
            ])?;
            let v = tensor(&result, "velocity", &[2, 80, 493])?;
            visit(
                [
                    "dit_00", "dit_01", "dit_02", "dit_03", "dit_04", "dit_05", "dit_06", "dit_07",
                    "dit_08", "dit_09",
                ][i],
                v,
            )?;
            let (positive, null) = v.split_at(80 * 493);
            for (c, row) in z.as_chunks_mut::<63>().0.iter_mut().enumerate() {
                for (j, val) in row.iter_mut().enumerate() {
                    let k = c * 493 + 430 + j;
                    *val += (span[1] - span[0]) * (1.7 * positive[k] - 0.7 * null[k]);
                }
            }
        }
        visit("mel", &z)?;
        let hift_start = Instant::now();
        let crop = vocode(hift, &z, phase, excitation, visit)?;
        let us = [
            reg_start - start,
            dit_start - reg_start,
            hift_start - dit_start,
            hift_start.elapsed(),
        ]
        .map(|d| d.as_micros() as u64);
        Ok((crop, BlockStats { stage_us: Some(us) }))
    }
}

fn vocode(
    hift: &mut Session,
    mel: &[f32],
    phase: &[f32],
    excitation: &[f32],
    mut visit: impl FnMut(&str, &[f32]) -> Result<()>,
) -> Result<[f32; CROP]> {
    let out = hift.run(ort::inputs![
        TensorRef::from_array_view(([1, 80, 63], mel))?,
        TensorRef::from_array_view(([1, 9, 1], phase))?,
        TensorRef::from_array_view(([1, 9, 16128], excitation))?
    ])?;
    for (key, dims) in [
        ("f0", &[1, 63][..]),
        ("source", &[1, 1, 16128]),
        ("waveform", &[1, 16128]),
    ] {
        visit(key, tensor(&out, key, dims)?)?;
    }
    let crop = tensor(&out, "crop", &[1, CROP as i64])?;
    visit("crop", crop)?;
    Ok(crop.try_into()?)
}

#[cfg(feature = "parity")]
impl Backend {
    /// Isolate vocoder error from upstream phase accumulation using oracle mel.
    pub fn replay_hift(
        &mut self,
        mel: &[f32],
        phase: &[f32],
        excitation: &[f32],
        visit: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<[f32; CROP]> {
        let Graphs::Staged(graphs) = &mut self.block else {
            anyhow::bail!("需要 vm-ort/2")
        };
        vocode(&mut graphs[3], mel, phase, excitation, visit)
    }

    /// Development-only replay. Never persist caller audio or inferred features here.
    pub fn replay(
        &mut self,
        history: &[f32],
        noise: &[f32],
        phase: &[f32],
        excitation: &[f32],
        visit: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<[f32; CROP]> {
        ensure!(history.len() == HISTORY, "上下文长度错误");
        let Graphs::Staged(graphs) = &mut self.block else {
            anyhow::bail!("需要 vm-ort/2")
        };
        let mut norm = Zeroizing::new(vec![0.; HISTORY]);
        voice_dsp::frontend::normalize_xlsr(history, &mut norm);
        Stages(graphs)
            .run(
                &self.features,
                &norm,
                Draws {
                    noise,
                    phase,
                    excitation,
                },
                10,
                visit,
            )
            .map(|r| r.0)
    }
}
