//! Validate the entire fixed layout before compiling. The graph captures only
//! indices, never arrays. Weights and voice are explicit, resident MLX inputs.
use super::{Dit, Options};
use anyhow::{Context, Result, ensure};
use half::f16;
use mlx_rs::{Array, transforms::eval};
use std::collections::HashMap;
use voice_pack::{Dtype, Pack};

#[derive(Clone)]
pub struct Slots {
    pub index: HashMap<String, usize>,
    pub dit: Dit,
}
struct Loader<'a> {
    pack: &'a Pack,
    options: Options,
    slots: Slots,
    arrays: Vec<Array>,
}
impl Loader<'_> {
    fn insert(&mut self, name: &str, array: Array) {
        self.slots.index.insert(name.into(), self.arrays.len());
        self.arrays.push(array);
    }
    fn read(&self, name: &str, shape: &[usize]) -> Result<Array> {
        let dit = self.options.dit;
        let edge = name.starts_with("dit.") && !name.starts_with("dit.transformer.layers.");
        let original = name.starts_with("dit.")
            && (dit == Dit::Original
                || (edge && matches!(dit, Dit::Edge | Dit::Stable | Dit::Layout)));
        let widen = name.starts_with("dit.")
            && (dit == Dit::Rounded
                || (edge && matches!(dit, Dit::EdgeRounded | Dit::StableRounded)));
        let half = self.options.mixed
            && !original
            && shape.len() >= 2
            && (name.starts_with("xlsr.") || name.starts_with("dit."));
        let dtype = if half { Dtype::F16 } else { Dtype::F32 };
        let t = self
            .pack
            .tensor(name, dtype)
            .with_context(|| format!("missing {name} ({dtype:?})"))?;
        ensure!(t.shape == shape, "wrong shape {name}: {:?}", t.shape);
        let dims: Vec<_> = shape.iter().map(|&x| x as i32).collect();
        let mut a = if half {
            Array::from_iter(
                t.little_endian
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(f16::from_le_bytes),
                &dims,
            )
        } else {
            Array::from_iter(
                t.little_endian
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes),
                &dims,
            )
        };
        if half && (widen || name.starts_with("xlsr.feature_extractor.")) {
            a = a.as_type::<f32>()?;
        }
        if self.options.mixed
            && matches!(
                dit,
                Dit::Baseline
                    | Dit::Tiles
                    | Dit::Compact
                    | Dit::Packed
                    | Dit::Edge
                    | Dit::EdgeRounded
            )
            && name.starts_with("dit.transformer.layers.")
            && name.ends_with(".norm.weight")
        {
            a = a.as_type::<f16>()?;
        }
        if dims.len() == 3 {
            // ConvTranspose weights are [in,out,tap], Conv weights [out,in,tap].
            a = if name.starts_with("hift.ups.") {
                // Stride 8, width 16: for each of eight phases only the
                // preceding and current frame contribute, in that order.
                let halves = a.transpose_axes(&[0, 2, 1])?.split_equal(2, 1)?;
                mlx_rs::ops::concatenate(&[&halves[1], &halves[0]], 0)?
                    .reshape(&[dims[0] * 2, 8 * dims[1]])?
                    .contiguous()?
            } else {
                a.transpose_axes(&[0, 2, 1])?.contiguous()?
            };
        }
        // Keep the two CFG batches separate near the output. Collapsing
        // them selects split-K only for the shorter final projection, changing
        // accumulation order relative to the full diagnostic trace.
        if dims.len() == 2
            && (name == "dit.cond_x_merge_linear.weight"
                || name.starts_with("dit.final_mlp.")
                || (a.dtype() == mlx_rs::Dtype::Float32
                    && (name.starts_with("dit.transformer.layers.8.attention.wo")
                        || name.starts_with("dit.transformer.layers.8.feed_forward.w2"))))
        {
            a = mlx_rs::ops::stack(&[&a, &a], 0)?;
        }
        Ok(a)
    }
    fn weight(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.insert(name, self.read(name, shape)?);
        Ok(())
    }
    // The three projections share an input. Validate each original tensor
    // before concatenating output columns once, outside the compiled graph.
    fn qkv(&mut self, prefix: &str) -> Result<()> {
        for (suffix, shape, axis) in [("weight", &[1024, 1024][..], 1), ("bias", &[1024][..], 0)] {
            let parts =
                ["q", "k", "v"].map(|p| self.read(&format!("{prefix}.{p}_proj.{suffix}"), shape));
            let [q, k, v] = parts;
            self.insert(
                &format!("{prefix}.qkv.{suffix}"),
                mlx_rs::ops::concatenate(&[q?, k?, v?], axis)?,
            );
        }
        Ok(())
    }
    fn affine(&mut self, name: &str, shape: &[usize], bias: usize) -> Result<()> {
        self.weight(&format!("{name}.weight"), shape)?;
        if bias != 0 {
            self.weight(&format!("{name}.bias"), &[bias])?;
        }
        Ok(())
    }
    fn residual(&mut self, name: &str, c: usize, k: usize) -> Result<()> {
        for i in 0..3 {
            for j in 1..=2 {
                self.weight(&format!("{name}.activations{j}.{i}.alpha"), &[c])?;
                self.affine(&format!("{name}.convs{j}.{i}"), &[c, c, k], c)?;
            }
        }
        Ok(())
    }
}

pub fn load(
    pack: &Pack,
    options: Options,
    voice: &[Vec<f32>; 3],
    grids: &[u8],
) -> Result<(Slots, Vec<Array>)> {
    let mut l = Loader {
        pack,
        options,
        slots: Slots {
            index: HashMap::new(),
            dit: options.dit,
        },
        arrays: vec![],
    };
    for (i, k) in [10, 3, 3, 3, 3, 2, 2].into_iter().enumerate() {
        let p = format!("xlsr.feature_extractor.conv_layers.{i}");
        l.affine(
            &format!("{p}.conv"),
            &[512, if i == 0 { 1 } else { 512 }, k],
            512,
        )?;
        l.affine(&format!("{p}.layer_norm"), &[512], 512)?;
    }
    l.affine("xlsr.feature_projection.layer_norm", &[512], 512)?;
    l.affine("xlsr.feature_projection.projection", &[512, 1024], 1024)?;
    l.affine("xlsr.encoder.pos_conv_embed.conv", &[1024, 64, 128], 1024)?;
    for i in 0..12 {
        let p = format!("xlsr.encoder.layers.{i}");
        for n in ["layer_norm", "final_layer_norm"] {
            l.affine(&format!("{p}.{n}"), &[1024], 1024)?;
        }
        l.qkv(&format!("{p}.attention"))?;
        l.affine(&format!("{p}.attention.out_proj"), &[1024, 1024], 1024)?;
        l.affine(
            &format!("{p}.feed_forward.intermediate_dense"),
            &[1024, 4096],
            4096,
        )?;
        l.affine(
            &format!("{p}.feed_forward.output_dense"),
            &[4096, 1024],
            1024,
        )?;
    }
    l.affine("xlsr.encoder.layer_norm", &[1024], 1024)?;
    l.affine("regulator.content_in_proj", &[1024, 384], 384)?;
    for i in [0, 3, 6, 9] {
        l.affine(&format!("regulator.model.{i}"), &[384, 384, 3], 384)?;
        l.affine(&format!("regulator.model.{}", i + 1), &[384], 384)?;
    }
    l.affine("regulator.model.12", &[384, 384, 1], 384)?;
    l.weight("dit.t_embedder.freqs", &[128])?;
    for (p, a, b) in [
        ("cond_projection", 384, 384),
        ("style_in", 192, 384),
        ("t_embedder.mlp.0", 256, 384),
        ("t_embedder.mlp.2", 384, 384),
        ("cond_x_merge_linear", 544, 384),
        ("transformer.norm.project_layer", 384, 768),
        ("final_mlp.0", 384, 384),
        ("final_mlp.2", 384, 80),
    ] {
        l.affine(&format!("dit.{p}"), &[a, b], b)?;
    }
    for i in 0..9 {
        let p = format!("dit.transformer.layers.{i}");
        if i > 4 {
            l.affine(&format!("{p}.skip_in_linear"), &[768, 384], 384)?;
        }
        for n in ["attention_norm", "ffn_norm"] {
            l.affine(&format!("{p}.{n}.norm"), &[384], 0)?;
        }
        for (n, a, b) in [
            ("attention.wqkv", 384, 1152),
            ("attention.wo", 384, 384),
            ("feed_forward.w1", 384, 1024),
            ("feed_forward.w3", 384, 1024),
            ("feed_forward.w2", 1024, 384),
        ] {
            l.affine(&format!("{p}.{n}"), &[a, b], 0)?;
        }
    }
    l.affine("dit.transformer.norm.norm", &[384], 0)?;
    for i in 0..5 {
        l.affine(
            &format!("hift.f0_predictor.condnet.{}", 2 * i),
            &[512, if i == 0 { 80 } else { 512 }, 3],
            512,
        )?;
    }
    l.affine("hift.f0_predictor.classifier", &[512, 1], 1)?;
    l.affine("hift.m_source.l_linear", &[9, 1], 1)?;
    l.affine("hift.conv_pre", &[512, 80, 7], 512)?;
    for (i, c, k) in [(0, 256, 7), (1, 128, 11)] {
        l.affine(&format!("hift.ups.{i}"), &[2 * c, c, 16], c)?;
        l.affine(
            &format!("hift.source_downs.{i}"),
            &[c, 18, if i == 0 { 16 } else { 1 }],
            c,
        )?;
        l.residual(&format!("hift.source_resblocks.{i}"), c, k)?;
        for (j, width) in [3, 7, 11].into_iter().enumerate() {
            l.residual(&format!("hift.resblocks.{}", 3 * i + j), c, width)?;
        }
    }
    l.affine("hift.conv_post", &[18, 128, 7], 18)?;
    l.insert("style", Array::from_slice(&voice[0], &[1, 1, 192]));
    l.insert(
        "reference",
        Array::from_slice(&voice[1], &[1, 80, 430]).transpose_axes(&[0, 2, 1])?,
    );
    l.insert("prompt", Array::from_slice(&voice[2], &[1, 430, 384]));
    l.insert(
        "nearest",
        Array::from_iter((0..63).map(|t| t * 36 / 63), &[63]),
    );
    // Real DFT matrix in [re0..8, im0..8] order, periodic Hann, hop=4.
    let mut forward = vec![];
    let mut inverse = vec![];
    let mut envelope = vec![0f64; 4032 * 4 + 16];
    for i in 0..18 {
        let k = i % 9;
        for j in 0..16 {
            let theta = std::f64::consts::TAU * j as f64 / 16.;
            let w = 0.5 - 0.5 * theta.cos();
            let a = k as f64 * theta;
            let basis = if i < 9 { a.cos() } else { -a.sin() };
            forward.push((w * basis) as f32);
            inverse.push((w * basis / if k == 0 || k == 8 { 16. } else { 8. }) as f32);
            if i == 0 {
                for t in 0..4033 {
                    envelope[t * 4 + j] += w * w;
                }
            }
        }
    }
    l.insert("dft", Array::from_slice(&forward, &[18, 16, 1]));
    l.insert(
        "idft",
        Array::from_slice(&inverse, &[18, 16])
            .transpose()?
            .reshape(&[1, 16, 18])?
            .contiguous()?,
    );
    l.insert(
        "envelope",
        Array::from_iter(envelope[8..16136].iter().map(|x| *x as f32), &[16128]),
    );
    l.insert(
        "harmonics",
        Array::from_iter((1..=9).map(|i| i as f32), &[1, 1, 9]),
    );
    l.insert(
        "ticks",
        Array::from_iter((1..=256).map(|i| i as f32), &[1, 256, 1]),
    );
    for &steps in grids {
        if steps == 10 {
            l.insert(
                "times",
                Array::from_iter((0..10).map(|i| (100 * i) as f32), &[10, 1]),
            );
            continue;
        }
        l.insert(
            &format!("times_{steps}"),
            Array::from_iter(
                (0..steps).map(|i| (f32::from(i) / f32::from(steps)) * 1000.),
                &[i32::from(steps), 1],
            ),
        );
    }
    // Precompute all voice-session and step-grid invariants once per loaded voice
    // so live blocks never re-project the 430 static prompt tokens or time embeddings.
    let precomputed = super::model::Model {
        slots: &l.slots,
        inputs: &l.arrays,
    }
    .precompute_session_invariants(grids)?;
    for (name, arr) in precomputed {
        l.insert(&name, arr);
    }
    if options.dit == Dit::Packed {
        // Pack only the projection matrices, after joining XLS-R's Q/K/V.
        // Reference, convolution and other linear weights keep their original layout.
        let mut pending = Vec::with_capacity(12);
        for (name, &idx) in &l.slots.index {
            if (name.starts_with("dit.transformer.layers.")
                || name.starts_with("xlsr.encoder.layers."))
                && l.arrays[idx].ndim() == 2
            {
                l.arrays[idx] = super::projection::pack_rhs(&l.arrays[idx])?;
                // Evaluate in batches so the lazy pack operations do not keep
                // every original projection alive alongside the packed weights.
                pending.push(l.arrays[idx].clone());
                if pending.len() == 12 {
                    eval(&pending)?;
                    pending.clear();
                }
            }
        }
    }
    eval(&l.arrays)?;
    Ok((l.slots, l.arrays))
}
