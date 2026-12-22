use super::{Dit, projection::Projection, weights::Slots};
use mlx_rs::{
    Array as A,
    error::Result,
    fast,
    ops::{self as op, concatenate as cat, indexing::TryIndexOp},
};

pub struct Model<'a> {
    pub slots: &'a Slots,
    pub inputs: &'a [A],
}
fn gelu(x: A) -> Result<A> {
    Ok((&x * 0.5f32) * (op::erf(&x * std::f32::consts::FRAC_1_SQRT_2)? + 1f32))
}
fn silu(x: A) -> Result<A> {
    Ok(&x * op::sigmoid(&x)?)
}
fn pair(x: &A) -> Result<A> {
    cat(&[x, &op::zeros_like(x)?], 0)
}
fn attention(q: &A, k: &A, v: &A) -> Result<A> {
    fast::scaled_dot_product_attention(q, k, v, 0.125, None, None)?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[q.dim(0), q.dim(2), -1])
}
impl Model<'_> {
    fn w(&self, name: &str) -> &A {
        &self.inputs[self.slots.index[name]]
    }
    fn linear(&self, name: &str, x: &A) -> Result<A> {
        let w = self.w(&format!("{name}.weight"));
        if name.starts_with("xlsr.encoder.layers.") && w.dtype() == mlx_rs::Dtype::Float16 {
            return Projection::Xls(self.w(&format!("{name}.bias"))).apply(
                &x.as_dtype(w.dtype())?,
                w,
                self.slots.dit == Dit::Packed,
            );
        }
        let y = x.as_dtype(w.dtype())?.matmul(w)?;
        match self.slots.index.get(&format!("{name}.bias")) {
            Some(&b) => y.as_type::<f32>()?.add(&self.inputs[b]),
            None => Ok(y),
        }
    }
    fn conv(
        &self,
        name: &str,
        x: &A,
        stride: i32,
        pad: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<A> {
        let w = self.w(&format!("{name}.weight"));
        let y = if name.starts_with("xlsr.feature_extractor")
            && self.w("xlsr.feature_projection.projection.weight").dtype() == mlx_rs::Dtype::Float16
        {
            let rows = (x.dim(1) - w.dim(1)) / stride + 1;
            let cols = w.dim(1) * x.dim(2);
            let input = x.as_dtype(w.dtype())?;
            let unfolded =
                input.as_strided(&[rows, cols][..], &[i64::from(stride * x.dim(2)), 1][..], 0)?;
            unfolded
                .matmul(w.reshape(&[512, cols])?.transpose()?)?
                .reshape(&[1, rows, 512])?
        } else {
            op::conv1d(x.as_dtype(w.dtype())?, w, stride, pad, dilation, groups)?
        };
        y.as_type::<f32>()?.add(self.w(&format!("{name}.bias")))
    }
    fn norm(&self, name: &str, x: &A) -> Result<A> {
        let w = self.w(&format!("{name}.weight"));
        if name.starts_with("dit.") {
            fast::rms_norm(x, Some(w), 1e-5)
        } else if self.w("xlsr.feature_projection.projection.weight").dtype()
            == mlx_rs::Dtype::Float32
        {
            // Match the reference's centered variance on low-energy input windows.
            let d = x - x.mean_axis(-1, true)?;
            Ok(
                &d * (d.square()?.mean_axis(-1, true)? + 1e-5f32).rsqrt()? * w
                    + self.w(&format!("{name}.bias")),
            )
        } else {
            fast::layer_norm(x, w, self.w(&format!("{name}.bias")), 1e-5)
        }
    }
    pub fn xlsr(&self, x: &A) -> Result<A> {
        let mut x = x.clone();
        for i in 0..7 {
            let p = format!("xlsr.feature_extractor.conv_layers.{i}");
            x = self.conv(
                &format!("{p}.conv"),
                &x,
                if i == 0 { 5 } else { 2 },
                0,
                1,
                1,
            )?;
            x = gelu(self.norm(&format!("{p}.layer_norm"), &x)?)?;
        }
        x = self.norm("xlsr.feature_projection.layer_norm", &x)?;
        x = self.linear("xlsr.feature_projection.projection", &x)?;
        let pos = self.conv("xlsr.encoder.pos_conv_embed.conv", &x, 1, 64, 1, 16)?;
        x += gelu(pos.try_index((.., ..136, ..))?)?;
        for i in 0..12 {
            let p = format!("xlsr.encoder.layers.{i}");
            let h = self.norm(&format!("{p}.layer_norm"), &x)?;
            let qkv = self
                .linear(&format!("{p}.attention.qkv"), &h)?
                .reshape(&[1, 136, 48, 64])?
                .transpose_axes(&[0, 2, 1, 3])?
                .split_equal(3, 1)?;
            let h = attention(&qkv[0], &qkv[1], &qkv[2])?;
            x += self.linear(&format!("{p}.attention.out_proj"), &h)?;
            let h = self.norm(&format!("{p}.final_layer_norm"), &x)?;
            let h = gelu(self.linear(&format!("{p}.feed_forward.intermediate_dense"), &h)?)?;
            x += self.linear(&format!("{p}.feed_forward.output_dense"), &h)?;
        }
        self.norm("xlsr.encoder.layer_norm", &x)
    }
    pub fn regulator(&self, x: &A) -> Result<A> {
        let x = self.linear("regulator.content_in_proj", &x.try_index((.., 100.., ..))?)?;
        let mut x = x.take_axis(self.w("nearest"), 1)?;
        for i in [0, 3, 6, 9] {
            let h = self.conv(&format!("regulator.model.{i}"), &x, 1, 1, 1, 1)?;
            let d = &h - h.mean(false)?;
            let norm = &d * (d.square()?.mean(false)? + 1e-5f32).rsqrt()?;
            let p = format!("regulator.model.{}", i + 1);
            let v = norm * self.w(&format!("{p}.weight")) + self.w(&format!("{p}.bias"));
            x = &v * op::tanh(op::logaddexp(&v, A::from_f32(0.))?)?;
        }
        self.conv("regulator.model.12", &x, 1, 0, 1, 1)
    }
    fn transformer(&self, mut x: A, final_rows_only: bool) -> Result<A> {
        let mut skips = Vec::with_capacity(4);
        let dt = self
            .w("dit.transformer.layers.0.attention.wqkv.weight")
            .dtype();
        // The normalization scale selects the residual stream precision. Mixed
        // GEMM inputs are rounded once, at the normalization write, not on
        // both sides of every residual add.
        let state = self
            .w("dit.transformer.layers.0.attention_norm.norm.weight")
            .dtype();
        let layout = self.slots.dit == Dit::Layout;
        let tiles = matches!(self.slots.dit, Dit::Tiles | Dit::Compact | Dit::Packed);
        let fused = dt == mlx_rs::Dtype::Float16;
        let stable = fused && state == mlx_rs::Dtype::Float32;
        let normalized = |name: &str, x: &A| {
            if stable {
                super::projection::rms_half(x, self.w(&format!("{name}.weight")))
            } else {
                self.norm(name, x)
            }
        };
        x = x.as_dtype(state)?;
        for i in 0..9 {
            let p = format!("dit.transformer.layers.{i}");
            if i > 4 {
                let s = skips.pop().unwrap();
                x = if fused {
                    Projection::Skip(&s, self.w(&format!("{p}.skip_in_linear.bias"))).apply(
                        &x,
                        self.w(&format!("{p}.skip_in_linear.weight")),
                        tiles,
                    )?
                } else {
                    self.linear(&format!("{p}.skip_in_linear"), &cat(&[x, s], 2)?)?
                };
            }
            let h = normalized(&format!("{p}.attention_norm.norm"), &x)?;
            let w = self.w(&format!("{p}.attention.wqkv.weight"));
            let last = i == 8 && final_rows_only;
            if last {
                x = x.try_index((.., 432.., ..))?;
            }
            let a = if last && matches!(self.slots.dit, Dit::Compact | Dit::Packed) {
                let qkv = Projection::LastQkv
                    .apply(&h, w, true)?
                    .transpose_axes(&[0, 2, 1, 3])?;
                attention(
                    &qkv.try_index((.., .., ..63, ..))?,
                    &qkv.try_index((.., .., 63..558, ..))?,
                    &qkv.try_index((.., .., 558.., ..))?,
                )?
            } else {
                let qkv = if fused {
                    Projection::Rotate(layout).apply(&h, w, tiles)?
                } else {
                    h.matmul(w)?
                };
                let qkv = if layout {
                    qkv.reshape(&[2, 18, 495, 64])?
                } else {
                    qkv.reshape(&[2, 495, 18, 64])?
                        .transpose_axes(&[0, 2, 1, 3])?
                };
                let qk = if fused {
                    qkv.try_index((.., ..12, .., ..))?
                } else {
                    fast::rope(
                        qkv.try_index((.., ..12, .., ..))?,
                        64,
                        true,
                        10000.,
                        1.,
                        0,
                        None,
                    )?
                };
                // The final layer has no downstream token mixing. Compute all 495 keys
                // and values, but the solver consumes only the 63 new query rows.
                // The trace computes all rows to check exact equality at the crop.
                let mut q = qk.try_index((.., ..6, .., ..))?;
                if last {
                    q = q.try_index((.., .., 432.., ..))?;
                }
                attention(
                    &q,
                    &qk.try_index((.., 6.., .., ..))?,
                    &qkv.try_index((.., 12.., .., ..))?,
                )?
            };
            let wo = self.w(&format!("{p}.attention.wo.weight"));
            x = if fused {
                Projection::Residual(&x).apply(&a, wo, tiles)?
            } else {
                &x + a.matmul(wo)?
            };
            let h = normalized(&format!("{p}.ffn_norm.norm"), &x)?;
            let w1 = self.w(&format!("{p}.feed_forward.w1.weight"));
            let w3 = self.w(&format!("{p}.feed_forward.w3.weight"));
            let gate = if fused {
                Projection::Gate(w3, layout).apply(&h, w1, tiles)?
            } else {
                silu(h.matmul(w1)?)? * h.matmul(w3)?
            };
            let w2 = self.w(&format!("{p}.feed_forward.w2.weight"));
            x = if fused {
                Projection::Residual(&x).apply(&gate, w2, tiles)?
            } else {
                &x + gate.matmul(w2)?
            };
            if i < 4 {
                skips.push(x.clone());
            }
        }
        let y = self.norm("dit.transformer.norm.norm", &x)?;
        if final_rows_only {
            Ok(y)
        } else {
            y.try_index((.., 2.., ..))
        }
    }
    // The unconditional branch has zero reference inputs before projection.
    // Both branches see the same 63 noisy frames. The prompt never evolves.
    pub(super) fn precompute_session_invariants(&self, grids: &[u8]) -> Result<Vec<(String, A)>> {
        let mut out = Vec::with_capacity(96);
        let state = self
            .w("dit.transformer.layers.0.attention_norm.norm.weight")
            .dtype();
        let style = self.linear("dit.style_in", &pair(self.w("style"))?)?;
        let cond_prompt = self.linear("dit.cond_projection", &pair(self.w("prompt"))?)?;
        let prompt_mel = pair(&cat(
            &[&op::zeros_like(self.w("reference"))?, self.w("reference")],
            2,
        )?)?;
        let prefix = self.linear(
            "dit.cond_x_merge_linear",
            &cat(&[prompt_mel, cond_prompt], 2)?,
        )?;
        let w_merge_0 = self.w("dit.cond_x_merge_linear.weight").try_index(0)?;
        let w_z = w_merge_0.try_index((..80, ..))?.contiguous()?;
        let w_c = w_merge_0.try_index((160.., ..))?.contiguous()?;
        let b_cond = self.w("dit.cond_projection.bias").reshape(&[1, 1, 384])?;
        let b_merge = self.w("dit.cond_x_merge_linear.bias");
        let uncond_single = b_cond
            .as_dtype(w_c.dtype())?
            .matmul(&w_c)?
            .as_type::<f32>()?
            .add(b_merge)?;
        let uncond_base = op::broadcast_to(&uncond_single, &[1, 63, 384])?.contiguous()?;
        out.push(("dit_merge_z_w".into(), w_z));
        out.push(("dit_merge_c_w".into(), w_c));
        out.push(("dit_merge_uncond_base".into(), uncond_base));

        for &steps in grids {
            let times_name = if steps == 10 {
                "times".to_owned()
            } else {
                format!("times_{steps}")
            };
            let angle = self.w(&times_name) * self.w("dit.t_embedder.freqs");
            let h = silu(self.linear(
                "dit.t_embedder.mlp.0",
                &cat(&[angle.cos()?, angle.sin()?], 1)?,
            )?)?;
            let time = self.linear("dit.t_embedder.mlp.2", &h)?;
            let params = self
                .linear("dit.transformer.norm.project_layer", &time)?
                .split_equal(2, 1)?;
            for step in 0..i32::from(steps) {
                let t = time.try_index(step)?.reshape(&[1, 1, 384])?;
                let step_prefix = cat(&[cat(&[&t, &t], 0)?, style.clone(), prefix.clone()], 1)?
                    .as_dtype(state)?
                    .contiguous()?;
                let sc = params[0].try_index(step)?.contiguous()?;
                let sh = params[1].try_index(step)?.contiguous()?;
                out.push((format!("dit_pfx_{steps}_{step}"), step_prefix));
                out.push((format!("dit_sc_{steps}_{step}"), sc));
                out.push((format!("dit_sh_{steps}_{step}"), sh));
            }
        }
        Ok(out)
    }
    // Compute the conditioning once per block, even across multiple segments.
    pub(super) fn conditioning(&self, reg: &A) -> Result<A> {
        let w_c = self.w("dit_merge_c_w");
        let b_merge = self.w("dit.cond_x_merge_linear.bias");
        let cond_reg0 = self.linear("dit.cond_projection", reg)?;
        let cond_tok0 = cond_reg0
            .as_dtype(w_c.dtype())?
            .matmul(w_c)?
            .as_type::<f32>()?
            .add(b_merge)?;
        cat(&[&cond_tok0, self.w("dit_merge_uncond_base")], 0)
    }
    // Keep the full grid's t and dt. The carry tensor stays on the device.
    pub(super) fn dit_segment(
        &self,
        tok_base: &A,
        z: &A,
        steps: u8,
        first: u8,
        end: u8,
    ) -> Result<A> {
        let state = self
            .w("dit.transformer.layers.0.attention_norm.norm.weight")
            .dtype();
        let w_z = self.w("dit_merge_z_w");
        let mut z = z.transpose_axes(&[0, 2, 1])?;
        let total = f32::from(steps);
        for step in i32::from(first)..i32::from(end) {
            let z_tok = z.as_dtype(w_z.dtype())?.matmul(w_z)?.as_type::<f32>()?;
            let tokens = (tok_base + &z_tok).as_dtype(state)?;
            let x = cat(&[self.w(&format!("dit_pfx_{steps}_{step}")), &tokens], 1)?;
            let h = self.transformer(x, true)? * self.w(&format!("dit_sc_{steps}_{step}"))
                + self.w(&format!("dit_sh_{steps}_{step}"));
            let h = silu(self.linear("dit.final_mlp.0", &h)?)?;
            let v = self.linear("dit.final_mlp.2", &h)?;
            let dt = (step + 1) as f32 / total - step as f32 / total;
            z += (v.try_index((0, 0.., ..))? * 1.7f32 - v.try_index((1, 0.., ..))? * 0.7f32) * dt;
        }
        z.transpose_axes(&[0, 2, 1])?.contiguous()
    }
    #[cfg(feature = "parity")]
    pub fn dit(&self, reg: &A, z: &A, trace: Option<&mut Vec<A>>) -> Result<A> {
        self.dit_steps(reg, z, 10, trace)
    }
    #[cfg(feature = "parity")]
    pub fn dit_steps(
        &self,
        reg: &A,
        z: &A,
        steps: u8,
        mut trace: Option<&mut Vec<A>>,
    ) -> Result<A> {
        if trace.is_none() {
            return self.dit_segment(&self.conditioning(reg)?, z, steps, 0, steps);
        }
        let times_name = match steps {
            10 => "times",
            8 => "times_8",
            6 => "times_6",
            4 => "times_4",
            2 => "times_2",
            _ => unreachable!("unsupported DiT step count"),
        };
        let cond = self.linear(
            "dit.cond_projection",
            &pair(&cat(&[self.w("prompt"), reg], 1)?)?,
        )?;
        let style = self.linear("dit.style_in", &pair(self.w("style"))?)?;
        let angle = self.w(times_name) * self.w("dit.t_embedder.freqs");
        let h = silu(self.linear(
            "dit.t_embedder.mlp.0",
            &cat(&[angle.cos()?, angle.sin()?], 1)?,
        )?)?;
        let time = self.linear("dit.t_embedder.mlp.2", &h)?;
        let params = self
            .linear("dit.transformer.norm.project_layer", &time)?
            .split_equal(2, 1)?;
        let mut z = z.transpose_axes(&[0, 2, 1])?;
        // The input embedding of all 430 prompt tokens is step-invariant.
        // Attention, including all K/V, is recomputed at every step.
        let prompt = pair(&cat(
            &[&op::zeros_like(self.w("reference"))?, self.w("reference")],
            2,
        )?)?;
        let prefix = self.linear(
            "dit.cond_x_merge_linear",
            &cat(&[prompt, cond.try_index((.., ..430, ..))?], 2)?,
        )?;
        let context = cat(
            &[
                op::zeros::<f32>(&[2, 63, 80])?,
                cond.try_index((.., 430.., ..))?,
            ],
            2,
        )?;
        let total = f32::from(steps);
        for step in 0..i32::from(steps) {
            let merged = cat(&[cat(&[&z, &z], 0)?, context.clone()], 2)?;
            let tokens = self.linear("dit.cond_x_merge_linear", &merged)?;
            let t = time.try_index(step)?.reshape(&[1, 1, 384])?;
            let x = cat(
                &[cat(&[&t, &t], 0)?, style.clone(), prefix.clone(), tokens],
                1,
            )?;
            let narrow = trace.is_none();
            let h = self.transformer(x, narrow)? * params[0].try_index(step)?
                + params[1].try_index(step)?;
            let h = silu(self.linear("dit.final_mlp.0", &h)?)?;
            let v = self.linear("dit.final_mlp.2", &h)?;
            if let Some(t) = trace.as_mut() {
                t.push(v.transpose_axes(&[0, 2, 1])?.contiguous()?);
            }
            let dt = (step + 1) as f32 / total - step as f32 / total;
            let start = if narrow { 0 } else { 430 };
            z += (v.try_index((0, start.., ..))? * 1.7f32
                - v.try_index((1, start.., ..))? * 0.7f32)
                * dt;
        }
        z.transpose_axes(&[0, 2, 1])?.contiguous()
    }
    fn residual(&self, name: &str, x: &A, k: i32) -> Result<A> {
        let mut x = x.clone();
        for (i, dil) in [1, 3, 5].into_iter().enumerate() {
            let mut y = x.clone();
            for (part, d) in [(1, dil), (2, 1)] {
                let alpha = self.w(&format!("{name}.activations{part}.{i}.alpha"));
                y += (&y * alpha).sin()?.square()? / (alpha + 1e-9f32);
                y = self.conv(&format!("{name}.convs{part}.{i}"), &y, 1, k / 2 * d, d, 1)?;
            }
            x += y;
        }
        Ok(x)
    }
    fn source(&self, f0: &A, phase: &A, noise: &A) -> Result<A> {
        // Metal has no double. Split the frame increment into exact binary
        // multiples and a small remainder, then round the phase only once.
        let hz = f0.reshape(&[63, 1, 1])?;
        let inc = &hz * self.w("harmonics") / 22050f32;
        let high = (&inc * 4096f32).floor()? / 4096f32;
        let low = &inc - &high;
        let elapsed = high.cumsum(0, false, false)? * 256f32;
        let frac = low.cumsum(0, false, false)? * 256f32 + &inc * self.w("ticks");
        let cycles = elapsed + frac;
        let theta = (&cycles - cycles.floor()?) * std::f32::consts::TAU + phase;
        let noise = noise.transpose()?.reshape(&[63, 256, 9])?;
        let waves = op::select(
            hz.gt(A::from_f32(10.))?,
            theta.sin()? * 0.1f32 + &noise * 0.003f32,
            noise * (0.1f32 / 3.),
        )?;
        op::tanh(self.linear("hift.m_source.l_linear", &waves.reshape(&[1, 16128, 9])?)?)
    }
    pub fn hift(&self, mel: &A, phase: &A, noise: &A) -> Result<[A; 4]> {
        let mel = mel.transpose_axes(&[0, 2, 1])?;
        let mut h = mel.clone();
        for i in 0..5 {
            let v = self.conv(
                &format!("hift.f0_predictor.condnet.{}", 2 * i),
                &h,
                1,
                1,
                1,
                1,
            )?;
            h = op::select(v.gt(A::from_f32(0.))?, &v, op::expm1(&v)?)?;
        }
        let f0 = self.linear("hift.f0_predictor.classifier", &h)?.abs()?;
        let src = self.source(&f0, phase, noise)?;
        let [wave, crop] = self.synthesize(&mel, &src)?;
        Ok([f0, src, wave, crop])
    }
    pub(super) fn synthesize(&self, mel: &A, src: &A) -> Result<[A; 2]> {
        let left = src.take_axis(A::from_slice(&[8, 7, 6, 5, 4, 3, 2, 1], &[8]), 1)?;
        let right = src.take_axis(A::from_iter((16119..16127).rev(), &[8]), 1)?;
        let spec = op::conv1d(cat(&[&left, src, &right], 1)?, self.w("dft"), 4, 0, 1, 1)?;
        let mut x = self.conv("hift.conv_pre", mel, 1, 3, 1, 1)?;
        for (i, k, stride, pad) in [(0, 7, 8, 4), (1, 11, 1, 0)] {
            let v = op::maximum(&x, &x * 0.1f32)?;
            let (t, c) = (v.dim(1), v.dim(2));
            let zero = op::zeros::<f32>(&[1, 1, c])?;
            let pairs = cat(&[&zero, &v, &zero], 1)?.as_strided(
                &[t + 1, c * 2][..],
                &[i64::from(c), 1][..],
                0,
            )?;
            // Full transposed convolution as eight polyphase filters. Remove
            // exactly the original padding of four samples on each side.
            x = pairs
                .matmul(self.w(&format!("hift.ups.{i}.weight")))?
                .reshape(&[1, (t + 1) * 8, c / 2])?
                .try_index((.., 4..4 + 8 * t, ..))?
                + self.w(&format!("hift.ups.{i}.bias"));
            if i == 1 {
                x = cat(&[x.try_index((.., 1..2, ..))?, x], 1)?;
            }
            let side = self.conv(&format!("hift.source_downs.{i}"), &spec, stride, pad, 1, 1)?;
            x += self.residual(&format!("hift.source_resblocks.{i}"), &side, k)?;
            let branch =
                |j, width| self.residual(&format!("hift.resblocks.{}", 3 * i + j), &x, width);
            x = (branch(0, 3)? + branch(1, 7)? + branch(2, 11)?) / 3f32;
        }
        let x = op::maximum(&x, &x * 0.01f32)?;
        let parts = self
            .conv("hift.conv_post", &x, 1, 3, 1, 1)?
            .split_equal(2, 2)?;
        let mag = op::minimum(parts[0].exp()?, A::from_f32(100.))?;
        let arg = parts[1].sin()?;
        let bins = cat(&[&mag * arg.cos()?, mag * arg.sin()?], 2)?;
        let wave = op::conv_transpose1d(bins, self.w("idft"), 4, 8, 1, 0, 1)?.reshape(&[16128])?
            / self.w("envelope");
        let wave = op::maximum(op::minimum(wave, A::from_f32(0.99))?, A::from_f32(-0.99))?;
        let crop = wave.try_index(10836..14805)?.contiguous()?;
        Ok([wave, crop])
    }
}
