//! A graph owns the staging addresses for both transfers. Never capture borrowed buffers.
use super::*;

#[derive(Default)]
pub(super) struct Graph {
    stream: Handle,
    raw: Handle,
    execs: Vec<(u8, Handle)>,
    staging: Handle,
    pub(super) active: bool,
    kernels: usize,
    broken: std::cell::Cell<bool>,
}
impl Graph {
    pub(super) fn release(&self, d: &Driver) {
        // SAFETY: the owning context has been made current and synchronized.
        unsafe {
            for &(_, exec) in &self.execs {
                (d.cuGraphExecDestroy)(exec);
            }
            if !self.raw.is_null() {
                (d.cuGraphDestroy)(self.raw);
            }
            if !self.staging.is_null() {
                (d.cuMemFreeHost)(self.staging);
            }
            if !self.stream.is_null() {
                (d.cuStreamDestroy_v2)(self.stream);
            }
        }
    }
}
impl Tiny {
    /// Capture the fixed plan once. Returns the actual number of kernel nodes,
    /// including any auxiliary launches made by cuBLASLt.
    pub fn capture(&mut self) -> Result<usize> {
        let d = &self.rt.d;
        unsafe {
            check((d.cuCtxPushCurrent_v2)(self.rt.ctx), "push capture context")?;
        }
        let _guard = Current(d);
        let g = &mut self.rt.graph;
        ensure!(g.stream.is_null(), "不能重复录制");
        // SAFETY: all host and device allocations remain stable until graph destruction.
        unsafe {
            check((d.cuStreamCreate)(&mut g.stream, 1), "graph stream")?;
            check(
                (d.cuMemHostAlloc)(&mut g.staging, 4 * (INPUT + CROP), 0),
                "pinned staging",
            )?;
            let stream = g.stream;
            let staging = g.staging;
            // Capture only the selected tier. All graphs share weights, workspace,
            // stream and staging buffers and are submitted serially.
            for &steps in self.rt.tier.warmup_steps() {
                check((d.cuStreamBeginCapture_v2)(stream, 1), "begin capture")?;
                let result = (|| -> Result<()> {
                    check(
                        (d.cuMemcpyHtoDAsync_v2)(self.input as u64, staging, 4 * INPUT, stream),
                        "capture H2D",
                    )?;
                    self.rt.execute(stream, 0, steps, None)?;
                    check(
                        (d.cuMemcpyDtoHAsync_v2)(
                            staging.add(4 * INPUT),
                            offset(self.wave, 16128 - 5292) as u64,
                            4 * CROP,
                            stream,
                        ),
                        "capture D2H",
                    )
                })();
                let g = &mut self.rt.graph;
                let end = (d.cuStreamEndCapture)(stream, &mut g.raw);
                result?;
                check(end, "end capture")?;
                let mut count = 0;
                check(
                    (d.cuGraphGetNodes)(g.raw, null_mut(), &mut count),
                    "node count",
                )?;
                let mut nodes = vec![null_mut(); count];
                check(
                    (d.cuGraphGetNodes)(g.raw, nodes.as_mut_ptr(), &mut count),
                    "graph nodes",
                )?;
                let mut kernels = 0;
                let mut copies = 0;
                for node in nodes {
                    let mut kind = -1;
                    check((d.cuGraphNodeGetType)(node, &mut kind), "node type")?;
                    match kind {
                        0 => kernels += 1,
                        1 => copies += 1,
                        _ => {}
                    }
                }
                ensure!(copies == 2 && kernels > 0, "整块捕获不完整");
                let mut exec = null_mut();
                check(
                    (d.cuGraphInstantiateWithFlags)(&mut exec, g.raw, 0),
                    "instantiate",
                )?;
                g.execs.push((steps, exec));
                g.kernels += kernels;
                check(
                    (d.cuGraphDestroy)(std::mem::take(&mut g.raw)),
                    "release captured graph",
                )?;
            }
            self.rt.graph.active = true;
            Ok(self.rt.graph.kernels)
        }
    }
    pub(super) fn submit(&self, out: &mut [f32; CROP], steps: u8) -> Result<()> {
        let g = &self.rt.graph;
        if !g.active {
            self.rt.floats(self.input, &self.host, INPUT)?;
            self.rt.execute(null_mut(), 0, steps, None)?;
            return self.rt.read(offset(self.wave, 16128 - 5292), out);
        }
        ensure!(
            !g.broken.get() && self.host.iter().all(|v| v.is_finite()),
            "Graph 不可用或输入非有限"
        );
        let d = &self.rt.d;
        let &(_, exec) = g
            .execs
            .iter()
            .find(|(n, _)| *n == steps)
            .context("缺少所选步数的 CUDA Graph")?;
        // SAFETY: callers hold exclusive session access. If submission fails the
        // staging allocation cannot be reused until destruction synchronizes it.
        g.broken.set(true);
        unsafe {
            std::ptr::copy_nonoverlapping(self.host.as_ptr(), g.staging.cast(), INPUT);
            check((d.cuGraphLaunch)(exec, g.stream), "launch graph")?;
            check((d.cuStreamSynchronize)(g.stream), "sync graph")?;
            std::ptr::copy_nonoverlapping(
                g.staging.cast::<f32>().add(INPUT),
                out.as_mut_ptr(),
                CROP,
            );
        }
        g.broken.set(false);
        ensure!(out.iter().all(|x| x.is_finite()), "Graph 非有限输出");
        Ok(())
    }
    #[cfg(feature = "parity")]
    pub fn prepared_block(
        &mut self,
        normalized: &[f32],
        draws: &Noise,
        out: &mut [f32; CROP],
    ) -> Result<()> {
        ensure!(
            normalized.len() == HISTORY && draws.cfm.len() == Z && draws.excitation.len() == EX,
            "错误输入尺寸"
        );
        let _guard = self.rt.enter()?;
        self.host[..HISTORY].copy_from_slice(normalized);
        self.host[HISTORY..HISTORY + Z].copy_from_slice(&draws.cfm);
        self.host[HISTORY + Z..HISTORY + Z + 9].copy_from_slice(&draws.phase);
        self.host[HISTORY + Z + 9..].copy_from_slice(&draws.excitation);
        self.submit(out, self.rt.tier.initial_steps())
    }
}
