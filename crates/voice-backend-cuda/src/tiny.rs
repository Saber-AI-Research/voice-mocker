//! Fixed P120/60 plan. All sizes here are in f32 elements except device addresses.
use super::*;
use std::{collections::HashMap, ffi::CString};
use voice_dsp::{CROP, frontend::normalize_xlsr};
use voice_infer::{
    Backend, BlockInput, BlockStats, Budget, Caps, HISTORY, Noise, Profile, RealtimeTier,
};
mod graph;
mod model;
mod tune;
#[derive(Clone, Copy, Default)]
pub struct Options {
    pub fused: bool,
    /// Offline defaults to the original ten-step graph.
    pub tier: RealtimeTier,
    /// Experimental L1: skip 28 left-context mel frames in the synthesis network.
    pub crop: bool,
}

pub use voice_infer::PreparedVoice as Voice;
// Includes weights, aligned scratch, one bound voice and all explicit inputs.
const FP32_POOL: usize = 1000 * 1024 * 1024;
const MIXED_POOL: usize = 672 * 1024 * 1024;
const Z: usize = 80 * 63;
const EX: usize = 9 * 16128;
const INPUT: usize = HISTORY + Z + 9 + EX;
const LARGE: usize = 7_000_000;
const SMALL: usize = 1_200_000;
const fn offset(x: usize, n: usize) -> usize {
    x + 4 * n
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Gemm {
    rows: usize,
    k: usize,
    cols: usize,
    batch: usize,
    transpose: bool,
    half: bool,
    bias: usize,
}
impl Gemm {
    fn init(self, p: &mut Plan, lt: &Lt) -> Result<()> {
        let Self {
            rows,
            k,
            cols,
            batch,
            transpose,
            half,
            bias,
        } = self;
        // Column-major Lt views compute Y^T = W^T X^T, with optional native Conv weights.
        let (m, n) = if transpose { (k, cols) } else { (cols, k) };
        // SAFETY: owned descriptors, nonzero static dimensions, host scalar attributes.
        unsafe {
            check(
                (lt.cublasLtMatmulDescCreate)(&mut p.op, if half { 68 } else { 69 }, 0),
                "Lt op",
            )?;
            if bias != 0 {
                let epilogue = 4i32;
                check(
                    (lt.cublasLtMatmulDescSetAttribute)(p.op, 7, (&raw const epilogue).cast(), 4),
                    "Lt epilogue",
                )?;
                check(
                    (lt.cublasLtMatmulDescSetAttribute)(p.op, 8, (&raw const bias).cast(), 8),
                    "Lt bias",
                )?;
            }
            let trans = i32::from(transpose);
            check(
                (lt.cublasLtMatmulDescSetAttribute)(p.op, 3, (&raw const trans).cast(), 4),
                "Lt transpose",
            )?;
            let dtype = if half { 2 } else { 0 };
            for (layout, r, c, ty) in [
                (&mut p.w, m, n, dtype),
                (&mut p.x, k, rows, dtype),
                (&mut p.y, cols, rows, 0),
            ] {
                check(
                    (lt.cublasLtMatrixLayoutCreate)(layout, ty, r as u64, c as u64, r as i64),
                    "Lt layout",
                )?;
                if batch > 1 {
                    let b = batch as i32;
                    let stride = (r * c) as i64;
                    check(
                        (lt.cublasLtMatrixLayoutSetAttribute)(*layout, 5, (&raw const b).cast(), 4),
                        "Lt batches",
                    )?;
                    check(
                        (lt.cublasLtMatrixLayoutSetAttribute)(
                            *layout,
                            6,
                            (&raw const stride).cast(),
                            8,
                        ),
                        "Lt stride",
                    )?;
                }
            }
        }
        Ok(())
    }
}
enum Op {
    // Only the DiT portion varies. None resumes the shared HiFT tail.
    Select(Option<u8>),
    Kernel(Handle, u32, [usize; 12]),
    Multiply(usize, usize, usize, usize),
    #[cfg(feature = "parity")]
    Tap(String, usize, usize),
}
struct Runtime {
    d: Driver,
    lt: Lt,
    ctx: Handle,
    module: Handle,
    reduced_module: Handle,
    tier: RealtimeTier,
    handle: Handle,
    base: Device,
    pool_bytes: usize,
    plans: Vec<Plan>,
    ops: Vec<Op>,
    graph: graph::Graph,
}
// SAFETY: detached CUDA context, opaque handles only used with exclusive access
// and a thread-local context push. No pointers into the Rust owner are stored.
unsafe impl Send for Runtime {}
struct Current<'a>(&'a Driver);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut ctx = null_mut();
        unsafe {
            (self.0.cuCtxPopCurrent_v2)(&mut ctx);
        }
    }
}
impl Runtime {
    fn enter(&self) -> Result<Current<'_>> {
        unsafe {
            check((self.d.cuCtxPushCurrent_v2)(self.ctx), "push CUDA context")?;
        }
        Ok(Current(&self.d))
    }
    fn upload(&self, ptr: usize, bytes: &[u8]) -> Result<()> {
        ensure!(
            ptr >= self.base as usize && ptr + bytes.len() <= self.base as usize + self.pool_bytes,
            "设备池越界"
        );
        unsafe {
            check(
                (self.d.cuMemcpyHtoD_v2)(ptr as u64, bytes.as_ptr().cast(), bytes.len()),
                "H2D",
            )
        }
    }
    fn floats(&self, ptr: usize, x: &[f32], n: usize) -> Result<()> {
        ensure!(
            x.len() == n && x.iter().all(|v| v.is_finite()),
            "CUDA 输入长度或数值无效"
        );
        // SAFETY: f32 contains no padding, shared borrow for the synchronous upload.
        self.upload(ptr, unsafe {
            std::slice::from_raw_parts(x.as_ptr().cast(), 4 * n)
        })
    }
    fn read(&self, ptr: usize, x: &mut [f32]) -> Result<()> {
        ensure!(
            ptr >= self.base as usize
                && offset(ptr, x.len()) <= self.base as usize + self.pool_bytes,
            "设备池越界"
        );
        unsafe {
            check(
                (self.d.cuMemcpyDtoH_v2)(x.as_mut_ptr().cast(), ptr as u64, 4 * x.len()),
                "D2H",
            )?;
        }
        ensure!(x.iter().all(|v| v.is_finite()), "CUDA 产生非有限值");
        Ok(())
    }
    fn execute(
        &self,
        stream: Handle,
        start: usize,
        steps: u8,
        mut visit: Option<&mut Visitor<'_>>,
    ) -> Result<()> {
        let (one, zero) = (1f32, 0f32);
        #[cfg(not(feature = "parity"))]
        let _ = &mut visit;
        let mut selected = true;
        for op in &self.ops[start..] {
            // SAFETY: only the fixed model builder constructs operations. Arguments are
            // 64-bit device pointers or unsigned long long, copied by the driver on launch.
            unsafe {
                match op {
                    Op::Select(grid) => selected = grid.is_none_or(|n| n == steps),
                    _ if !selected => continue,
                    Op::Kernel(f, blocks, args) => {
                        let mut ptrs: [Handle; 12] =
                            std::array::from_fn(|i| (&raw const args[i]).cast_mut().cast());
                        check(
                            (self.d.cuLaunchKernel)(
                                *f,
                                *blocks,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                ptrs.as_mut_ptr(),
                                null_mut(),
                            ),
                            "Tiny launch",
                        )?;
                    }
                    Op::Multiply(id, w, x, y) => {
                        let p = &self.plans[*id];
                        check(
                            (self.lt.cublasLtMatmul)(
                                self.handle,
                                p.op,
                                (&raw const one).cast(),
                                *w as _,
                                p.w,
                                *x as _,
                                p.x,
                                (&raw const zero).cast(),
                                *y as _,
                                p.y,
                                *y as _,
                                p.y,
                                null(),
                                null_mut(),
                                0,
                                stream,
                            ),
                            "Tiny Lt matmul",
                        )?;
                    }
                    #[cfg(feature = "parity")]
                    Op::Tap(name, ptr, n) => {
                        if let Some(cb) = visit.as_mut() {
                            let mut v = vec![0.; *n];
                            self.read(*ptr, &mut v)?;
                            cb(name, &v)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
type Visitor<'a> = dyn FnMut(&str, &[f32]) -> Result<()> + 'a;
impl Drop for Runtime {
    fn drop(&mut self) {
        if self.ctx.is_null() {
            return;
        }
        // SAFETY: no outstanding host borrows. Destroy only objects we created.
        unsafe {
            if let Ok(_current) = self.enter() {
                (self.d.cuCtxSynchronize)();
                self.graph.release(&self.d);
                for p in &self.plans {
                    for h in [p.w, p.x, p.y] {
                        if !h.is_null() {
                            (self.lt.cublasLtMatrixLayoutDestroy)(h);
                        }
                    }
                    if !p.op.is_null() {
                        (self.lt.cublasLtMatmulDescDestroy)(p.op);
                    }
                }
                if !self.handle.is_null() {
                    (self.lt.cublasLtDestroy)(self.handle);
                }
                if self.base != 0 {
                    (self.d.cuMemFree_v2)(self.base);
                }
                if !self.reduced_module.is_null() {
                    (self.d.cuModuleUnload)(self.reduced_module);
                }
                if !self.module.is_null() {
                    (self.d.cuModuleUnload)(self.module);
                }
            }
            (self.d.cuCtxDestroy_v2)(self.ctx);
        }
    }
}
struct Builder<'a> {
    rt: &'a mut Runtime,
    pack: &'a Pack,
    next: usize,
    weights: HashMap<String, usize>,
    funcs: HashMap<&'static str, Handle>,
    gemms: HashMap<Gemm, usize>,
    half: bool,
    crop: bool,
    fused: bool,
    cast: usize,
    large: [usize; 3],
    s: [usize; 16],
    input: usize,
    style: usize,
    reference: usize,
    prompt: usize,
}
impl Builder<'_> {
    fn alloc(&mut self, n: usize) -> Result<usize> {
        let p = self.next;
        self.next = offset(p, n).next_multiple_of(256);
        ensure!(
            self.next <= self.rt.base as usize + self.rt.pool_bytes,
            "Tiny 设备池不足"
        );
        Ok(p)
    }
    fn w(&mut self, name: &str, shape: &[usize]) -> Result<usize> {
        let matrix = self.half && shape.len() >= 2;
        let t = self
            .pack
            .tensor(name, if matrix { Dtype::F16 } else { Dtype::F32 })
            .with_context(|| format!("缺少 {name}"))?;
        ensure!(t.shape == shape, "权重形状不符 {name}");
        if let Some(p) = self.weights.get(name) {
            return Ok(*p);
        }
        let p = self.alloc(t.little_endian.len().div_ceil(4))?;
        self.rt.upload(p, t.little_endian)?;
        self.weights.insert(name.into(), p);
        Ok(p)
    }
    fn kernel(&mut self, name: &'static str, n: usize, args: &[usize]) -> Result<()> {
        let f = if let Some(f) = self.funcs.get(name) {
            *f
        } else {
            let mut f = null_mut();
            let c = CString::new(name)?;
            unsafe {
                check(
                    (self.rt.d.cuModuleGetFunction)(
                        &mut f,
                        if name == "reduced_euler" {
                            self.rt.reduced_module
                        } else {
                            self.rt.module
                        },
                        c.as_ptr(),
                    ),
                    name,
                )?;
            }
            self.funcs.insert(name, f);
            f
        };
        let mut a = [0; 12];
        a[..args.len()].copy_from_slice(args);
        self.rt.ops.push(Op::Kernel(f, n.div_ceil(256) as u32, a));
        Ok(())
    }
    fn gemm(&mut self, args: [usize; 3], dims: [usize; 4], transpose: bool) -> Result<()> {
        self.multiply(args, dims, transpose, 0)
    }
    fn multiply(
        &mut self,
        [w, x, y]: [usize; 3],
        [rows, k, cols, batch]: [usize; 4],
        transpose: bool,
        bias: usize,
    ) -> Result<()> {
        let half = self.half && batch == 1;
        for (ptr, count) in [
            (
                w,
                if half {
                    (k * cols).div_ceil(2)
                } else {
                    k * cols
                },
            ),
            (x, rows * k),
            (y, rows * cols),
        ] {
            ensure!(
                ptr >= self.rt.base as usize && offset(ptr, count * batch) <= self.next,
                "GEMM 设备地址越界"
            );
        }
        let x = if half {
            ensure!(rows * k <= LARGE, "转换池越界");
            self.kernel("to_half", rows * k, &[self.cast, x, rows * k])?;
            self.cast
        } else {
            x
        };
        let g = Gemm {
            rows,
            k,
            cols,
            batch,
            transpose,
            half,
            bias,
        };
        let id = if let Some(i) = self.gemms.get(&g) {
            *i
        } else {
            let i = self.rt.plans.len();
            self.rt.plans.push(Plan::default());
            g.init(&mut self.rt.plans[i], &self.rt.lt)?;
            self.gemms.insert(g, i);
            i
        };
        self.rt.ops.push(Op::Multiply(id, w, x, y));
        Ok(())
    }
    fn tap(&mut self, name: &str, p: usize, n: usize) {
        #[cfg(feature = "parity")]
        self.rt.ops.push(Op::Tap(name.to_owned(), p, n));
        #[cfg(not(feature = "parity"))]
        let _ = (name, p, n);
    }
}

pub struct Tiny {
    cache_key: String,
    mixed: bool,
    fused: bool,
    rt: Runtime,
    input: usize,
    wave: usize,
    host: Vec<f32>,
    noise: Noise,
    #[cfg(feature = "parity")]
    hift: usize,
}
impl Tiny {
    /// Create a P120/60 session bound to an ORT CPU prepared voice.
    /// # Safety
    /// Libraries and their dependencies must be trusted x64 CUDA 12.9 compatible
    /// binaries. The independent SHA-256 pin must identify this revision of tiny.cu.
    pub unsafe fn load(
        driver: &Path,
        lt: &Path,
        image: &[u8],
        pin: &str,
        pack: &Pack,
        voice: Voice<'_>,
        options: Options,
    ) -> Result<Self> {
        ensure!(
            driver.is_absolute() && lt.is_absolute() && usize::BITS == 64,
            "需要 64 位绝对库路径"
        );
        ensure!(
            format!("{:x}", Sha256::digest(image)) == pin,
            "tiny.cubin 摘要错误"
        );
        let d = unsafe { Driver::open(driver) }?;
        let dev = d.device(0)?;
        let lt = unsafe { Lt::open(lt) }?;
        let cache_key = tune::key(&d, dev, pack, pin, options, driver)?;
        let mixed = pack
            .tensor("xlsr.feature_projection.projection.weight", Dtype::F32)
            .is_none();
        let mut rt = Runtime {
            d,
            lt,
            ctx: null_mut(),
            module: null_mut(),
            reduced_module: null_mut(),
            tier: options.tier,
            handle: null_mut(),
            base: 0,
            pool_bytes: if mixed { MIXED_POOL } else { FP32_POOL },
            plans: vec![],
            ops: vec![],
            graph: graph::Graph::default(),
        };
        unsafe {
            check((rt.d.cuCtxCreate_v2)(&mut rt.ctx, 0, dev), "create context")?;
        }
        // cuCtxCreate pushes the new context. Always restore the caller's context.
        let pop = Current(&rt.d);
        unsafe {
            check(
                (rt.d.cuModuleLoadData)(&mut rt.module, image.as_ptr().cast()),
                "load tiny.cubin",
            )?;
            if options.tier != RealtimeTier::Standard10 {
                let ptx = CString::new(include_str!("tiny/reduced.ptx"))?;
                check(
                    (rt.d.cuModuleLoadData)(&mut rt.reduced_module, ptx.as_ptr().cast()),
                    "加载减步采样内核，请检查 NVIDIA 驱动",
                )?;
            }
            check((rt.lt.cublasLtCreate)(&mut rt.handle), "create Lt")?;
            check(
                (rt.d.cuMemAlloc_v2)(&mut rt.base, rt.pool_bytes),
                "Tiny 设备池",
            )?;
        }
        drop(pop);
        let mut ctx = null_mut();
        unsafe {
            check((rt.d.cuCtxPushCurrent_v2)(rt.ctx), "push context")?;
        }
        let result = Self::build(&mut rt, pack, voice, options);
        unsafe {
            check((rt.d.cuCtxPopCurrent_v2)(&mut ctx), "pop context")?;
        }
        let (input, wave, _hift) = result?;
        Ok(Self {
            cache_key,
            mixed,
            fused: options.fused,
            rt,
            input,
            wave,
            host: vec![0.; INPUT],
            noise: Noise::default(),
            #[cfg(feature = "parity")]
            hift: _hift,
        })
    }
    fn build(
        rt: &mut Runtime,
        pack: &Pack,
        voice: Voice<'_>,
        options: Options,
    ) -> Result<(usize, usize, usize)> {
        let mixed = pack
            .tensor("xlsr.feature_projection.projection.weight", Dtype::F32)
            .is_none();
        let Options { fused, crop, tier } = options;
        ensure!(!fused || mixed, "融合版需要混精包");
        let mut b = Builder {
            fused,
            crop,
            cast: 0,
            next: rt.base as usize,
            rt,
            pack,
            weights: HashMap::new(),
            funcs: HashMap::new(),
            gemms: HashMap::new(),
            half: false,
            large: [0; 3],
            s: [0; 16],
            input: 0,
            style: 0,
            reference: 0,
            prompt: 0,
        };
        for i in 0..3 {
            b.large[i] = b.alloc(LARGE)?;
        }
        for i in 0..16 {
            b.s[i] = b.alloc(SMALL)?;
        }
        b.input = b.alloc(INPUT)?;
        b.style = b.alloc(192)?;
        b.reference = b.alloc(80 * 430)?;
        b.prompt = b.alloc(430 * 384)?;
        for (p, x, n) in [
            (b.style, voice.style, 192),
            (b.reference, voice.mel, 80 * 430),
            (b.prompt, voice.prompt, 430 * 384),
        ] {
            b.rt.floats(p, x, n)?;
        }
        if mixed {
            b.cast = b.alloc(LARGE / 2)?;
        }
        b.half = mixed;
        let semantic = b.xlsr()?;
        b.half = false;
        let reg = b.regulator(semantic)?;
        b.half = mixed;
        for &steps in tier.warmup_steps() {
            b.rt.ops.push(Op::Select(Some(steps)));
            b.dit(reg, steps)?;
        }
        b.rt.ops.push(Op::Select(None));
        b.half = false;
        let hift = b.rt.ops.len();
        let wave = b.hift()?;
        Ok((b.input, wave, hift))
    }
    pub fn pool_bytes(&self) -> usize {
        self.rt.pool_bytes
    }
    #[cfg(feature = "parity")]
    pub fn replay(
        &mut self,
        history: &[f32],
        draws: &Noise,
        mel: Option<&[f32]>,
        mut visit: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(history.len() == HISTORY, "上下文长度错误");
        let _guard = self.rt.enter()?;
        self.rt
            .floats(offset(self.input, HISTORY + Z), &draws.phase, 9)?;
        self.rt
            .floats(offset(self.input, HISTORY + Z + 9), &draws.excitation, EX)?;
        if let Some(z) = mel {
            self.rt.floats(offset(self.input, HISTORY), z, Z)?;
            self.rt.execute(null_mut(), self.hift, 10, Some(&mut visit))
        } else {
            normalize_xlsr(history, &mut self.host[..HISTORY]);
            visit("normalized", &self.host[..HISTORY])?;
            self.rt.floats(self.input, &self.host[..HISTORY], HISTORY)?;
            self.rt.floats(offset(self.input, HISTORY), &draws.cfm, Z)?;
            self.rt.execute(
                null_mut(),
                0,
                self.rt.tier.initial_steps(),
                Some(&mut visit),
            )
        }
    }
}
impl Backend for Tiny {
    fn caps(&self) -> Caps {
        Caps {
            provider: if self.mixed {
                "cuda-tiny-mixed"
            } else {
                "cuda-tiny-f32"
            },
            profile: Profile::P120_60,
            adaptive_steps: self.rt.tier.adaptive(),
            realtime: self.mixed && self.fused && self.rt.graph.active,
        }
    }
    fn supports_tier(&self, tier: RealtimeTier) -> bool {
        self.rt.tier == tier
    }
    fn block(
        &mut self,
        input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats> {
        ensure!(
            self.rt.tier.warmup_steps().contains(&budget.steps) && input.history.len() == HISTORY,
            "CUDA 未准备请求的步数或上下文长度错误"
        );
        let _guard = self.rt.enter()?;
        normalize_xlsr(input.history, &mut self.host[..HISTORY]);
        self.noise.fill(input.seed, input.index);
        self.host[HISTORY..HISTORY + Z].copy_from_slice(&self.noise.cfm);
        self.host[HISTORY + Z..HISTORY + Z + 9].copy_from_slice(&self.noise.phase);
        self.host[HISTORY + Z + 9..].copy_from_slice(&self.noise.excitation);
        self.submit(out, budget.steps)?;
        Ok(BlockStats::default())
    }
    fn reset(&mut self) {
        self.host.fill(0.);
    }
}
