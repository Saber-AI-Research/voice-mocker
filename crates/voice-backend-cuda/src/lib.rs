//! CUDA Driver + cuBLASLt. The standalone regulator remains a component reference.
mod ffi;
mod tiny;
use anyhow::{Context, Result, ensure};
use ffi::{Device, Driver, Handle, Lt, check};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    ptr::{null, null_mut},
};
pub use tiny::{Options, Tiny, Voice};
use voice_pack::{Dtype, Pack};

const H: usize = 384;
const D: usize = 1024;
const N: usize = 63 * H;
const WEIGHTS: usize = D * H + H + 4 * (3 * H * H + 3 * H) + H * H + H;
pub const POOL_BYTES: usize = 4 * (WEIGHTS + 36 * D + 6 * N);
const KERNEL_PIN: &str = "57bb9248b4ef9aca5383363ec3f0198590f1b52af14b6f55f06a4b6d4d38c053";

fn weights(pack: &Pack) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(4 * WEIGHTS);
    let mut append = |layer: &str, dims: &[usize]| -> Result<()> {
        for (attr, shape) in [("weight", dims), ("bias", &[H][..])] {
            let key = format!("regulator.{layer}.{attr}");
            let t = pack
                .tensor(&key, Dtype::F32)
                .with_context(|| format!("缺少 {key}"))?;
            ensure!(t.shape == shape, "形状不匹配 {key}");
            data.extend_from_slice(t.little_endian);
        }
        Ok(())
    };
    append("content_in_proj", &[D, H])?;
    for i in [0, 3, 6, 9] {
        append(&format!("model.{i}"), &[H, H, 3])?;
        append(&format!("model.{}", i + 1), &[H])?;
    }
    append("model.12", &[H, H, 1])?;
    ensure!(data.len() == 4 * WEIGHTS, "权重长度不匹配");
    Ok(data)
}

#[derive(Default)]
struct Plan {
    op: Handle,
    w: Handle,
    x: Handle,
    y: Handle,
}
impl Plan {
    fn create(&mut self, lt: &Lt, frames: u64, in_dim: u64, conv: bool) -> Result<()> {
        const FP32: i32 = 0;
        const PEDANTIC: i32 = 69;
        let rows = if conv { in_dim } else { H as u64 };
        // SAFETY: create valid column-major views of transposed row-major arrays.
        // All descriptors are owned by Regulator, including on partial failure.
        unsafe {
            check(
                (lt.cublasLtMatmulDescCreate)(&mut self.op, PEDANTIC, FP32),
                "Lt descriptor",
            )?;
            if conv {
                let trans = 1i32;
                check(
                    (lt.cublasLtMatmulDescSetAttribute)(self.op, 3, (&raw const trans).cast(), 4),
                    "Lt transpose",
                )?;
            }
            for (dest, m, n) in [
                (&mut self.w, rows, if conv { H as u64 } else { in_dim }),
                (&mut self.x, in_dim, frames),
                (&mut self.y, H as u64, frames),
            ] {
                check(
                    (lt.cublasLtMatrixLayoutCreate)(dest, FP32, m, n, m as i64),
                    "Lt layout",
                )?;
            }
        }
        Ok(())
    }
}

pub struct Regulator {
    driver: Driver,
    lt: Lt,
    ctx: Handle,
    module: Handle,
    handle: Handle,
    kernels: [Handle; 4],
    pool: Device,
    plans: [Plan; 3],
}
impl Regulator {
    /// Load the pinned sm_89 image into a new worker-owned context.
    ///
    /// # Safety
    /// Both absolute paths and their transitive dependencies must be trusted
    /// native CUDA driver / cuBLASLt 12 libraries with the 64-bit C ABI.
    pub unsafe fn load(driver: &Path, lt: &Path, cubin: &[u8], pack: &Pack) -> Result<Self> {
        ensure!(
            driver.is_absolute() && lt.is_absolute(),
            "需要受信的绝对库路径"
        );
        ensure!(
            format!("{:x}", Sha256::digest(cubin)) == KERNEL_PIN,
            "regulator.cubin 摘要错误"
        );
        // SAFETY: caller guarantees both library origins and the ABI.
        let driver = unsafe { Driver::open(driver) }?;
        let dev = driver.device(0)?;
        let lt = unsafe { Lt::open(lt) }?;
        let data = weights(pack)?;
        let mut r = Self {
            driver,
            lt,
            ctx: null_mut(),
            module: null_mut(),
            handle: null_mut(),
            kernels: [null_mut(); 4],
            pool: 0,
            plans: Default::default(),
        };
        let d = &r.driver;
        // SAFETY: pin identifies this exact cubin; weights have checked byte
        // counts and fit in the prefix of the one device allocation.
        unsafe {
            check((d.cuCtxCreate_v2)(&mut r.ctx, 0, dev), "cuCtxCreate")?;
            check(
                (d.cuModuleLoadData)(&mut r.module, cubin.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            for (kernel, name) in
                r.kernels
                    .iter_mut()
                    .zip([c"interpolate", c"unfold", c"norm_mish", c"add_bias"])
            {
                check(
                    (d.cuModuleGetFunction)(kernel, r.module, name.as_ptr()),
                    "cuModuleGetFunction",
                )?;
            }
            check((d.cuMemAlloc_v2)(&mut r.pool, POOL_BYTES), "cuMemAlloc")?;
            check(
                (d.cuMemcpyHtoD_v2)(r.pool, data.as_ptr().cast(), data.len()),
                "upload weights",
            )?;
            check((r.lt.cublasLtCreate)(&mut r.handle), "cublasLtCreate")?;
        }
        r.plans[0].create(&r.lt, 36, 1024, false)?;
        r.plans[1].create(&r.lt, 63, 1152, true)?;
        r.plans[2].create(&r.lt, 63, 384, true)?;
        Ok(r)
    }
    fn gemm(&self, index: usize, w: Device, x: Device, y: Device) -> Result<()> {
        let p = &self.plans[index];
        let (alpha, beta) = (1f32, 0f32);
        // SAFETY: only called from run with the fixed shape and disjoint
        // weight/input/output ranges corresponding to the selected plan.
        unsafe {
            check(
                (self.lt.cublasLtMatmul)(
                    self.handle,
                    p.op,
                    (&raw const alpha).cast(),
                    w as _,
                    p.w,
                    x as _,
                    p.x,
                    (&raw const beta).cast(),
                    y as _,
                    p.y,
                    y as _,
                    p.y,
                    null(),
                    null_mut(),
                    0,
                    null_mut(),
                ),
                "cublasLtMatmul",
            )
        }
    }
    fn launch<const K: usize>(&self, index: usize, n: usize, mut args: [Device; K]) -> Result<()> {
        let mut ptrs: [Handle; K] = std::array::from_fn(|i| (&raw mut args[i]).cast());
        // SAFETY: kernel names, arities and block size match regulator.cu;
        // cuLaunchKernel copies these stack arguments before returning.
        unsafe {
            check(
                (self.driver.cuLaunchKernel)(
                    self.kernels[index],
                    n.div_ceil(256) as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    null_mut(),
                    ptrs.as_mut_ptr(),
                    null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }
    pub fn run(&mut self, semantic: &[f32], out: &mut [f32]) -> Result<()> {
        ensure!(
            semantic.len() == 36 * D && out.len() == N && semantic.iter().all(|x| x.is_finite()),
            "调节器输入无效"
        );
        let mut p = self.pool;
        let input = p + 4 * WEIGHTS as u64;
        let tmp = input + 4 * 36 * D as u64;
        let x = tmp + 4 * N as u64;
        let columns = x + 4 * N as u64;
        let result = columns + 12 * N as u64;
        debug_assert_eq!(result + 4 * N as u64, p + POOL_BYTES as u64);
        let mut current = null_mut();
        // SAFETY: synchronous H2D, exclusive caller, correct context and length.
        unsafe {
            check(
                (self.driver.cuCtxGetCurrent)(&mut current),
                "cuCtxGetCurrent",
            )?;
            ensure!(current == self.ctx, "CUDA 工作线程上下文已切换");
            check(
                (self.driver.cuMemcpyHtoD_v2)(input, semantic.as_ptr().cast(), 4 * 36 * D),
                "semantic upload",
            )?;
        }
        self.gemm(0, p, input, tmp)?;
        p += 4 * (D * H) as u64;
        self.launch(0, N, [tmp, p, x])?;
        p += 4 * H as u64;
        for _ in 0..4 {
            self.launch(1, 3 * N, [x, columns])?;
            self.gemm(1, p, columns, x)?;
            p += 12 * (H * H) as u64;
            self.launch(2, 256, [x, p, p + 4 * H as u64, p + 8 * H as u64])?;
            p += 12 * H as u64;
        }
        self.gemm(2, p, x, result)?;
        p += 4 * (H * H) as u64;
        self.launch(3, N, [result, p])?;
        // SAFETY: synchronous copy of the final N floats; no borrowed host
        // buffers retained across return, even when another launch fails.
        unsafe {
            check(
                (self.driver.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), result, 4 * N),
                "regulator download",
            )?;
        }
        ensure!(out.iter().all(|x| x.is_finite()), "调节器产生非有限值");
        Ok(())
    }
}
impl Drop for Regulator {
    fn drop(&mut self) {
        // SAFETY: owned handles are null until initialized. Context is confined
        // to this thread; avoid synchronizing an unrelated current context.
        unsafe {
            let d = &self.driver;
            if self.ctx.is_null() {
                return;
            }
            let mut current = null_mut();
            if (d.cuCtxGetCurrent)(&mut current) == 0 && current == self.ctx {
                (d.cuCtxSynchronize)();
                for p in &self.plans {
                    if !p.op.is_null() {
                        (self.lt.cublasLtMatmulDescDestroy)(p.op);
                    }
                    for layout in [p.w, p.x, p.y] {
                        if !layout.is_null() {
                            (self.lt.cublasLtMatrixLayoutDestroy)(layout);
                        }
                    }
                }
                if !self.handle.is_null() {
                    (self.lt.cublasLtDestroy)(self.handle);
                }
                if self.pool != 0 {
                    (d.cuMemFree_v2)(self.pool);
                }
                if !self.module.is_null() {
                    (d.cuModuleUnload)(self.module);
                }
            }
            (d.cuCtxDestroy_v2)(self.ctx);
        }
    }
}
