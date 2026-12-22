use super::*;

// Match the MLX grid, including the rounding of each endpoint before
// subtraction. Reduced embeddings are immutable and uploaded once at load.
fn time_grid(steps: u8) -> impl Iterator<Item = (f32, f32)> {
    (0..steps).map(move |i| {
        let t = f32::from(i) / f32::from(steps);
        (1000. * t, f32::from(i + 1) / f32::from(steps) - t)
    })
}

#[test]
fn every_grid_integrates_the_full_interval() {
    for tier in RealtimeTier::ALL {
        for &steps in tier.warmup_steps() {
            let mut t = 0.;
            for (time, dt) in time_grid(steps) {
                assert_eq!(time, 1000. * t);
                assert!(dt > 0.);
                t += dt;
            }
            assert_eq!(t, 1.);
        }
    }
}

impl Builder<'_> {
    fn linear(
        &mut self,
        key: &str,
        [x, y]: [usize; 2],
        [t, k, c]: [usize; 3],
        bias: bool,
        act: usize,
    ) -> Result<()> {
        let w = self.w(&format!("{key}.weight"), &[k, c])?;
        if self.fused && self.half && bias && act == 0 {
            let b = self.w(&format!("{key}.bias"), &[c])?;
            return self.multiply([w, x, y], [t, k, c, 1], false, b);
        }
        self.gemm([w, x, y], [t, k, c, 1], false)?;
        if bias {
            let b = self.w(&format!("{key}.bias"), &[c])?;
            self.kernel("point", t * c, &[y, y, b, 0, t * c, c, act])?;
        }
        Ok(())
    }
    fn norm(
        &mut self,
        key: &str,
        x: usize,
        y: usize,
        t: usize,
        c: usize,
        act: usize,
    ) -> Result<()> {
        let g = self.w(&format!("{key}.weight"), &[c])?;
        let b = if key.starts_with("dit.") {
            0
        } else {
            self.w(&format!("{key}.bias"), &[c])?
        };
        self.kernel("layer", t * 256, &[y, x, g, b, c, act])
    }
    fn combine(&mut self, out: usize, x: usize, res: usize, n: usize, op: usize) -> Result<()> {
        self.kernel("point", n, &[out, x, 0, res, n, 1, op])
    }
    // Scratch large[2] holds unfolded columns in native [input_channel, tap] order.
    fn conv(
        &mut self,
        key: &str,
        [x, y]: [usize; 2],
        [t, k, c, width]: [usize; 4],
        [stride, pad, dil]: [usize; 3],
        act: usize,
    ) -> Result<()> {
        let w = self.w(&format!("{key}.weight"), &[c, k, width])?;
        let b = self.w(&format!("{key}.bias"), &[c])?;
        let rows = (t + 2 * pad - 1 - dil * (width - 1)) / stride + 1;
        ensure!(rows * k * width <= LARGE && rows * c <= LARGE, "卷积池越界");
        let col = self.large[2];
        self.kernel(
            "columns",
            rows * k * width,
            &[col, x, t, k, rows, width, stride, pad, dil, 1],
        )?;
        self.gemm([w, col, y], [rows, k * width, c, 1], true)?;
        self.kernel("point", rows * c, &[y, y, b, 0, rows * c, c, act])
    }
    fn attention(&mut self, [q, k, v, y]: [usize; 4], batch: usize, t: usize) -> Result<()> {
        let scores = self.large[2];
        self.gemm([k, q, scores], [t, 64, t, batch], true)?;
        self.kernel("softmax", batch * t * 256, &[scores, t])?;
        self.gemm([v, scores, y], [t, t, 64, batch], false)
    }
    pub(super) fn xlsr(&mut self) -> Result<usize> {
        let [a, b, col] = self.large;
        let (mut x, mut t, mut k) = (self.input, HISTORY, 1);
        for (i, width) in [10, 3, 3, 3, 3, 2, 2].into_iter().enumerate() {
            let stride = if i == 0 { 5 } else { 2 };
            let y = if i % 2 == 0 { a } else { b };
            let key = format!("xlsr.feature_extractor.conv_layers.{i}");
            self.conv(
                &format!("{key}.conv"),
                [x, y],
                [t, k, 512, width],
                [stride, 0, 1],
                0,
            )?;
            t = (t - width) / stride + 1;
            k = 512;
            x = y;
            self.norm(&format!("{key}.layer_norm"), x, x, t, k, 1)?;
        }
        ensure!(t == 136, "错误 XLS-R 帧数");
        self.norm("xlsr.feature_projection.layer_norm", x, x, t, 512, 0)?;
        self.linear(
            "xlsr.feature_projection.projection",
            [x, b],
            [t, 512, D],
            true,
            0,
        )?;
        let w = self.w("xlsr.encoder.pos_conv_embed.conv.weight", &[D, 64, 128])?;
        let bias = self.w("xlsr.encoder.pos_conv_embed.conv.bias", &[D])?;
        // Grouped positional convolution. Drop the last output (even kernel).
        for group in 0..16 {
            // One group at a time keeps the 128-tap expansion within the scratch pool.
            self.kernel("pos_columns", t * 8192, &[col, b, group])?;
            self.gemm(
                [
                    offset(w, group * 64 * 8192 / if self.half { 2 } else { 1 }),
                    col,
                    offset(a, group * t * 64),
                ],
                [t, 8192, 64, 1],
                true,
            )?;
        }
        self.kernel("position", t * D, &[b, a, bias])?;
        let n = t * D;
        for i in 0..12 {
            let key = format!("xlsr.encoder.layers.{i}");
            self.norm(&format!("{key}.layer_norm"), b, a, t, D, 0)?;
            for (j, kind) in ["q", "k", "v"].into_iter().enumerate() {
                self.linear(
                    &format!("{key}.attention.{kind}_proj"),
                    [a, self.s[3]],
                    [t, D, D],
                    true,
                    0,
                )?;
                self.kernel("heads", n, &[self.s[j], self.s[3], t, 16, 0])?;
            }
            self.attention([self.s[0], self.s[1], self.s[2], a], 16, t)?;
            self.kernel("heads", n, &[self.s[3], a, t, 16, 2])?;
            self.linear(
                &format!("{key}.attention.out_proj"),
                [self.s[3], a],
                [t, D, D],
                true,
                0,
            )?;
            self.combine(b, b, a, n, 0)?;
            self.norm(&format!("{key}.final_layer_norm"), b, a, t, D, 0)?;
            self.linear(
                &format!("{key}.feed_forward.intermediate_dense"),
                [a, self.s[0]],
                [t, D, 4096],
                true,
                1,
            )?;
            self.linear(
                &format!("{key}.feed_forward.output_dense"),
                [self.s[0], a],
                [t, 4096, D],
                true,
                0,
            )?;
            self.combine(b, b, a, n, 0)?;
        }
        self.norm("xlsr.encoder.layer_norm", b, b, t, D, 0)?;
        self.tap("xlsr", b, n);
        Ok(b)
    }
    pub(super) fn regulator(&mut self, x: usize) -> Result<usize> {
        let [a, b, col] = self.large;
        let w = self.w("regulator.content_in_proj.weight", &[D, H])?;
        let bias = self.w("regulator.content_in_proj.bias", &[H])?;
        self.gemm([w, offset(x, 100 * D), a], [36, D, H, 1], false)?;
        self.kernel("interpolate", N, &[a, bias, b])?;
        for i in [0, 3, 6, 9] {
            let w = self.w(&format!("regulator.model.{i}.weight"), &[H, H, 3])?;
            let bias = self.w(&format!("regulator.model.{i}.bias"), &[H])?;
            let g = self.w(&format!("regulator.model.{}.weight", i + 1), &[H])?;
            let beta = self.w(&format!("regulator.model.{}.bias", i + 1), &[H])?;
            self.kernel("unfold", 3 * N, &[b, col])?;
            self.gemm([w, col, b], [63, 3 * H, H, 1], true)?;
            self.kernel("norm_mish", 256, &[b, bias, g, beta])?;
        }
        let reg = self.s[15];
        let w = self.w("regulator.model.12.weight", &[H, H, 1])?;
        let bias = self.w("regulator.model.12.bias", &[H])?;
        self.gemm([w, b, reg], [63, H, H, 1], true)?;
        self.kernel("add_bias", N, &[reg, bias])?;
        self.tap("regulator", reg, N);
        Ok(reg)
    }
    pub(super) fn dit(&mut self, reg: usize, steps: u8) -> Result<()> {
        const R: usize = 2 * 495;
        const L: usize = R * H;
        const F: usize = 2 * 493;
        let z = offset(self.input, HISTORY);
        let [a, b, _] = self.large;
        let [
            x,
            y,
            qkv,
            heads,
            cond,
            style,
            time,
            params,
            skip0,
            skip1,
            skip2,
            skip3,
            ..,
        ] = self.s;
        let skips = [skip0, skip1, skip2, skip3];
        self.kernel("condition", F * H, &[a, self.prompt, reg])?;
        self.linear("dit.cond_projection", [a, cond], [F, H, H], true, 0)?;
        self.kernel("style_pair", 384, &[a, self.style])?;
        self.linear("dit.style_in", [a, style], [2, 192, H], true, 0)?;
        let n = usize::from(steps);
        let embedding = if steps == 10 {
            let freq = self.w("dit.t_embedder.freqs", &[128])?;
            self.kernel("times", 2560, &[a, freq])?;
            a
        } else {
            let freq = self
                .pack
                .tensor("dit.t_embedder.freqs", Dtype::F32)
                .context("缺少时间频率")?;
            ensure!(freq.shape == [128], "时间频率维度错误");
            let mut data = vec![0.; n * 256];
            for ((time, _), row) in time_grid(steps).zip(data.as_chunks_mut::<256>().0) {
                for (i, &bytes) in freq.little_endian.as_chunks::<4>().0.iter().enumerate() {
                    let (sin, cos) = (time * f32::from_le_bytes(bytes)).sin_cos();
                    row[i] = cos;
                    row[i + 128] = sin;
                }
            }
            let ptr = self.alloc(data.len())?;
            self.rt.floats(ptr, &data, data.len())?;
            ptr
        };
        self.linear("dit.t_embedder.mlp.0", [embedding, b], [n, 256, H], true, 2)?;
        self.linear("dit.t_embedder.mlp.2", [b, time], [n, H, H], true, 0)?;
        self.linear(
            "dit.transformer.norm.project_layer",
            [time, params],
            [n, H, 2 * H],
            true,
            0,
        )?;
        for (step, (_, dt)) in time_grid(steps).enumerate() {
            self.kernel("merge", F * 544, &[a, z, self.reference, cond])?;
            self.linear("dit.cond_x_merge_linear", [a, b], [F, 544, H], true, 0)?;
            self.kernel("tokens", L, &[x, b, offset(time, step * H), style])?;
            for i in 0..9 {
                let key = format!("dit.transformer.layers.{i}");
                if i > 4 {
                    self.kernel("skip_pair", 2 * L, &[y, x, skips[8 - i]])?;
                    self.linear(
                        &format!("{key}.skip_in_linear"),
                        [y, x],
                        [R, 2 * H, H],
                        true,
                        0,
                    )?;
                }
                // time_as_token disables adaptive modulation inside the nine blocks.
                self.norm(&format!("{key}.attention_norm.norm"), x, y, R, H, 0)?;
                self.linear(
                    &format!("{key}.attention.wqkv"),
                    [y, qkv],
                    [R, H, 3 * H],
                    false,
                    0,
                )?;
                if self.fused {
                    self.kernel("rope_pack", 12 * 512 * 32, &[heads, qkv])?;
                    self.kernel("attend", 12 * 31 * 256, &[y, heads])?;
                } else {
                    self.kernel("heads", 3 * L, &[heads, qkv, 495, 6, 1])?;
                    self.attention([heads, offset(heads, L), offset(heads, 2 * L), a], 12, 495)?;
                    self.kernel("heads", L, &[y, a, 495, 6, 3])?;
                }
                self.linear(&format!("{key}.attention.wo"), [y, a], [R, H, H], false, 0)?;
                self.combine(x, x, a, L, 0)?;
                self.norm(&format!("{key}.ffn_norm.norm"), x, y, R, H, 0)?;
                self.linear(
                    &format!("{key}.feed_forward.w1"),
                    [y, a],
                    [R, H, D],
                    false,
                    0,
                )?;
                self.linear(
                    &format!("{key}.feed_forward.w3"),
                    [y, b],
                    [R, H, D],
                    false,
                    0,
                )?;
                self.combine(a, a, b, R * D, 8)?;
                self.linear(
                    &format!("{key}.feed_forward.w2"),
                    [a, y],
                    [R, D, H],
                    false,
                    0,
                )?;
                self.combine(x, x, y, L, 0)?;
                if i < 4 {
                    self.combine(skips[i], x, 0, L, 0)?;
                }
            }
            self.norm("dit.transformer.norm.norm", x, y, R, H, 0)?;
            self.kernel("modulate", F * H, &[a, y, offset(params, step * 2 * H)])?;
            self.linear("dit.final_mlp.0", [a, b], [F, H, H], true, 2)?;
            self.linear("dit.final_mlp.2", [b, a], [F, H, 80], true, 0)?;
            if steps == 10 {
                self.kernel("velocity", F * 80, &[b, a])?;
                self.tap(&format!("dit_{step:02}"), b, F * 80);
                self.kernel("euler", Z, &[z, b, step])?;
            } else {
                self.kernel("reduced_euler", Z, &[z, a, dt.to_bits() as usize])?;
            }
        }
        self.tap("mel", z, Z);
        Ok(())
    }
    // Two convolutions per dilation. Keep x live across both Snake activations.
    fn residual(&mut self, key: &str, x: usize, t: usize, c: usize, k: usize) -> Result<()> {
        let [a, b, _] = self.large;
        for (i, dil) in [1, 3, 5].into_iter().enumerate() {
            for (part, d) in [(1, dil), (2, 1)] {
                let alpha = self.w(&format!("{key}.activations{part}.{i}.alpha"), &[c])?;
                self.kernel(
                    "snake",
                    t * c,
                    &[a, if part == 1 { x } else { b }, alpha, t * c, c],
                )?;
                self.conv(
                    &format!("{key}.convs{part}.{i}"),
                    [a, b],
                    [t, c, c, k],
                    [1, (k / 2) * d, d],
                    0,
                )?;
            }
            self.combine(x, x, b, t * c, 0)?;
        }
        Ok(())
    }
    pub(super) fn hift(&mut self) -> Result<usize> {
        let z = offset(self.input, HISTORY);
        let phase = offset(z, Z);
        let excitation = offset(phase, 9);
        let [a, b, _] = self.large;
        let [mel, f0, source, spec, x, side, branch, sum, wave, ..] = self.s;
        self.kernel("transpose_mel", Z, &[mel, z])?;
        for i in 0..5 {
            self.conv(
                &format!("hift.f0_predictor.condnet.{}", i * 2),
                [if i == 0 { mel } else { a }, a],
                [63, if i == 0 { 80 } else { 512 }, 512, 3],
                [1, 1, 1],
                3,
            )?;
        }
        self.linear(
            "hift.f0_predictor.classifier",
            [a, f0],
            [63, 512, 1],
            true,
            4,
        )?;
        self.tap("f0", f0, 63);
        let w = self.w("hift.m_source.l_linear.weight", &[9, 1])?;
        let bias = self.w("hift.m_source.l_linear.bias", &[1])?;
        self.kernel("harmonics", EX, &[a, f0, phase, excitation])?;
        self.kernel("source_wave", 16128, &[source, a, w, bias])?;
        self.tap("source", source, 16128);
        self.kernel("stft", 4033 * 18, &[spec, source])?;
        // Keep full F0 and phase. Back-propagating the first crop sample through
        // ISTFT, post-conv, both 60-frame residual radii, upsamplers and pre-conv
        // requires mel frame 30. Keep two extra frames of left context.
        let skip = if self.crop { 28 } else { 0 };
        let keep = 63 - skip;
        self.conv(
            "hift.conv_pre",
            [offset(mel, skip * 80), x],
            [keep, 80, 512, 7],
            [1, 3, 1],
            0,
        )?;
        let frames = keep * 64 + 1;
        for (i, t, c, k) in [(0, keep, 256, 7), (1, keep * 8, 128, 11)] {
            let w = self.w(&format!("hift.ups.{i}.weight"), &[2 * c, c, 16])?;
            let bias = self.w(&format!("hift.ups.{i}.bias"), &[c])?;
            self.combine(a, x, 0, t * 2 * c, 5)?;
            self.gemm([w, a, b], [t, 2 * c, c * 16, 1], false)?;
            let rows = 8 * t + i;
            let n = rows * c;
            self.kernel("upsample", n, &[x, b, bias, t, c, i])?;
            let (width, stride, pad) = if i == 0 { (16, 8, 4) } else { (1, 1, 0) };
            self.conv(
                &format!("hift.source_downs.{i}"),
                [offset(spec, skip * 64 * 18), side],
                [frames, 18, c, width],
                [stride, pad, 1],
                0,
            )?;
            self.residual(&format!("hift.source_resblocks.{i}"), side, rows, c, k)?;
            self.combine(x, x, side, n, 0)?;
            for (j, width) in [3, 7, 11].into_iter().enumerate() {
                self.combine(branch, x, 0, n, 0)?;
                self.residual(
                    &format!("hift.resblocks.{}", 3 * i + j),
                    branch,
                    rows,
                    c,
                    width,
                )?;
                self.combine(sum, branch, if j == 0 { 0 } else { sum }, n, 0)?;
            }
            self.combine(x, sum, 0, n, 7)?;
        }
        self.combine(a, x, 0, frames * 128, 6)?;
        self.conv("hift.conv_post", [a, b], [frames, 128, 18, 7], [1, 3, 1], 0)?;
        self.kernel("inverse_frames", frames * 16, &[a, b, frames])?;
        self.kernel(
            "overlap",
            keep * 256,
            &[offset(wave, skip * 256), a, frames],
        )?;
        if self.crop {
            self.tap("wave_tail", offset(wave, 16128 - 5292), 5292);
        } else {
            self.tap("waveform", wave, 16128);
        }
        self.tap("crop", offset(wave, 16128 - 5292), CROP);
        Ok(wave)
    }
}
