//! Fixed-shape Metal projections. Keep FP32 accumulation through the epilogue.
use mlx_rs::{
    Array, Dtype,
    error::Result,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

/// Pack [K,N] as [N/32,K/8,lane,8]. Each lane reads its four pairs of
/// adjacent columns in one 8x32 strip. Split row and column bits to match
/// the SIMD matrix layout in tile.metal. No arithmetic on the half values.
pub(super) fn pack_rhs(w: &Array) -> Result<Array> {
    let [k, n] = *w.shape() else { unreachable!() };
    assert_eq!(w.dtype(), Dtype::Float16);
    assert!(k % 8 == 0 && n % 32 == 0);
    w.reshape(&[k / 8, 2, 4, n / 32, 4, 2, 2, 2])?
        .transpose_axes(&[3, 0, 1, 5, 2, 6, 4, 7])?
        .contiguous()?
        .reshape(&[n / 32, k / 8, 32, 8])
}

pub(super) enum Projection<'a> {
    Rotate(bool),
    LastQkv,
    Gate(&'a Array, bool),
    Residual(&'a Array),
    Skip(&'a Array, &'a Array),
    Xls(&'a Array),
}

impl<'a> Projection<'a> {
    pub(super) fn apply(self, x: &Array, w: &Array, tiles: bool) -> Result<Array> {
        use Dtype::{Float16, Float32};
        let [batch, rows, width] = *x.shape() else {
            unreachable!("expected batched projection")
        };
        let (k, n, packed) = match *w.shape() {
            [k, n] => (k, n, false),
            [nb, kb, 32, 8] if tiles => (kb * 8, nb * 32, true),
            _ => unreachable!("expected projection matrix"),
        };
        let m = batch * rows;
        assert_eq!(w.dtype(), Float16);
        let wide_skip = matches!(self, Self::Skip(..)) && x.dtype() == Float32;
        assert!(wide_skip || x.dtype() == Float16);
        assert!(m >= 32 && k >= 32 && n >= 32 && k % 32 == 0 && n % 32 == 0);
        assert_eq!(
            width * if matches!(self, Self::Skip(..)) { 2 } else { 1 },
            k
        );
        let compact = matches!(self, Self::LastQkv);
        let shape = if compact {
            assert!(tiles);
            vec![2, 63 + 495 * 2, 6, 64]
        } else {
            vec![batch, rows, n]
        };
        let mut args = vec![x, w];
        let mut names = vec!["lhs", "rhs"];
        let mut extra = |name, a: &'a Array, dims: &[i32], dtype| {
            assert_eq!(a.shape(), dims);
            assert_eq!(a.dtype(), dtype);
            args.push(a);
            names.push(name);
        };
        let layout = matches!(self, Self::Rotate(true) | Self::Gate(_, true));
        let (kind, dtype) = match self {
            Self::Rotate(_) | Self::LastQkv => {
                assert_eq!((batch, rows, k, n), (2, 495, 384, 1152));
                ("ROTATE", Float16)
            }
            Self::Gate(v, _) => {
                extra("other", v, w.shape(), Float16);
                ("GATE", Float16)
            }
            Self::Residual(r) => {
                assert!(matches!(r.dtype(), Float16 | Float32));
                extra("other", r, &shape, r.dtype());
                ("RESIDUAL", r.dtype())
            }
            Self::Skip(s, b) => {
                extra("other", s, x.shape(), x.dtype());
                extra("bias", b, &[n], Float32);
                ("SKIP", x.dtype())
            }
            Self::Xls(b) => {
                extra("bias", b, &[n], Float32);
                ("XLS", Float32)
            }
        };
        let (suffix, flags) = if compact {
            ("_last", "#define TILE16 1\n#define LAST_QKV 1\n")
        } else if tiles {
            assert!(!layout && !wide_skip);
            ("_16x32", "#define TILE16 1\n")
        } else if layout {
            ("_layout", "#define LAYOUT 1\n")
        } else if wide_skip {
            ("_wide", "#define WIDE_SKIP 1\n")
        } else {
            ("", "")
        };
        let packing = if packed { "#define PACKED_RHS 1\n" } else { "" };
        let layout_tag = if packed { "_packed" } else { "" };
        let height = if tiles { 16 } else { 32 };
        let kernel = MetalKernel::new(
            &format!("seed_{kind}{suffix}{layout_tag}"),
            &names,
            &["out"],
            include_str!("tile.metal"),
            MetalKernelOptions {
                header: format!(
                    "#include <metal_simdgroup_matrix>\n#define {kind} 1\n{flags}{packing}"
                ),
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let config = MetalKernelApplyOptions {
            template_args: [("M", m), ("K", k), ("N", n)]
                .into_iter()
                .map(|(s, v)| (s.into(), TemplateArg::Int(v)))
                .collect(),
            ..Default::default()
        };
        // SAFETY: The checked dense inputs cover every 8x8 load (including
        // either K/2 half for Skip). Each Apple SIMD group writes a 16x32 or
        // 32x32 tile. The shifted bottom tile masks rows owned by its predecessor.
        // Packed RHS reads 32 lanes x 8 halves per aligned 8x32 strip.
        // LastQkv maps 4 query tiles and 31 key/value tiles per batch to
        // disjoint 63, 495, 495 row spans with 384 columns each.
        let mut y = unsafe {
            kernel.apply(
                &args,
                &[MetalKernelOutput { shape, dtype }],
                (n, (m + height - 1) / height, 1),
                (32, 1, 1),
                config,
            )?
        };
        Ok(y.remove(0))
    }
}

/// Fuse the FP32 norm and FP16 conversion. Each SIMD group consumes one
/// 384-channel row, with no intermediate FP32 activation buffer.
pub(super) fn rms_half(x: &Array, weight: &Array) -> Result<Array> {
    let [2, rows @ (495 | 63), 384] = *x.shape() else {
        unreachable!()
    };
    assert_eq!(
        (x.dtype(), weight.dtype()),
        (Dtype::Float32, Dtype::Float32)
    );
    assert_eq!(weight.shape(), &[384]);
    let kernel = MetalKernel::new(
        "seed_rms_half",
        &["state", "weight"],
        &["out"],
        include_str!("rms.metal"),
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    // SAFETY: 32 lanes x 3 float4 values exactly cover each contiguous row.
    let mut y = unsafe {
        kernel.apply(
            &[x, weight],
            &[MetalKernelOutput {
                shape: x.shape().to_vec(),
                dtype: Dtype::Float16,
            }],
            (32, 2 * rows, 1),
            (32, 1, 1),
            MetalKernelApplyOptions::default(),
        )?
    };
    Ok(y.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    fn synthetic(shape: &[i32], salt: u32) -> Array {
        let mut state = salt;
        let data = (0..shape.iter().product::<i32>()).map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            f16::from_f32(((state >> 24) as f32 - 128.) / 1024.)
        });
        Array::from_iter(data, shape)
    }

    #[test]
    fn packed_encoder_and_gate_match_dense_weights() -> anyhow::Result<()> {
        // The ninth encoder tile overlaps the eighth by eight rows. Compare all
        // 136 rows, and use asymmetric matrices to catch swapped channel bits.
        let x = synthetic(&[1, 136, 1024], 10);
        let w = synthetic(&[1024, 4096], 11);
        let bias = synthetic(&[4096], 12).as_type::<f32>()?;
        let dense = Projection::Xls(&bias).apply(&x, &w, false)?;
        let blocked = Projection::Xls(&bias).apply(&x, &pack_rhs(&w)?, true)?;
        assert!(dense.try_as_slice::<f32>()? == blocked.try_as_slice::<f32>()?);
        let x = synthetic(&[2, 495, 384], 21);
        let w = synthetic(&[384, 1024], 22);
        let v = synthetic(&[384, 1024], 23);
        let dense = Projection::Gate(&v, false).apply(&x, &w, true)?;
        let packed = Projection::Gate(&pack_rhs(&v)?, false).apply(&x, &pack_rhs(&w)?, true)?;
        assert!(dense.try_as_slice::<f16>()? == packed.try_as_slice::<f16>()?);
        Ok(())
    }

    // Exercise distinct MLX pipeline names in the same process. Compare
    // every retained half, including rows straddling the CFG boundary.
    #[test]
    fn compact_qkv_matches_full_projection() -> anyhow::Result<()> {
        let x = synthetic(&[2, 495, 384], 1);
        let w = synthetic(&[384, 1152], 2);
        let full = Projection::Rotate(false).apply(&x, &w, false)?;
        let packed = Projection::LastQkv.apply(&x, &w, true)?;
        let tiled = Projection::Rotate(false).apply(&x, &w, true)?;
        let bits = |a: &Array| -> anyhow::Result<Vec<u16>> {
            Ok(a.try_as_slice::<f16>()?
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        let full = bits(&full)?;
        assert!(bits(&tiled)? == full);
        let rhs = pack_rhs(&w)?;
        assert!(bits(&Projection::Rotate(false).apply(&x, &rhs, true)?)? == full);
        assert!(bits(&Projection::LastQkv.apply(&x, &rhs, true)?)? == bits(&packed)?);
        let packed = bits(&packed)?;
        let mut dest = packed.chunks_exact(384);
        for batch in full.chunks_exact(495 * 1152) {
            for (offset, start) in [(0, 432), (384, 0), (768, 0)] {
                for row in batch.chunks_exact(1152).skip(start) {
                    assert_eq!(dest.next().unwrap(), &row[offset..offset + 384]);
                }
            }
        }
        assert!(dest.next().is_none() && dest.remainder().is_empty());
        Ok(())
    }
}
