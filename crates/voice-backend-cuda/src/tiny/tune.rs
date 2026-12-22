//! Time both submission methods for the loaded precision/plan. No audio or
//! voice-derived measurement is persisted, only the winning method.
use super::*;
use std::{
    fs,
    io::{ErrorKind, Write},
    time::Instant,
};

pub(super) fn key(
    d: &Driver,
    dev: i32,
    pack: &Pack,
    pin: &str,
    options: Options,
    library: &Path,
) -> Result<String> {
    let mut uuid = [0u8; 16];
    let mut driver = 0;
    // SAFETY: the driver writes one CUuuid and one integer into owned storage.
    unsafe {
        check((d.cuDeviceGetUuid_v2)(&mut uuid, dev), "GPU UUID")?;
        check((d.cuDriverGetVersion)(&mut driver), "driver version")?;
    }
    // The driver API version alone does not distinguish driver patch releases.
    let resolved = library.canonicalize()?;
    let metadata = resolved.metadata()?;
    let digest = Sha256::new()
        .chain_update(resolved.as_os_str().as_encoded_bytes())
        .chain_update(metadata.len().to_le_bytes())
        .chain_update(
            metadata
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
                .to_le_bytes(),
        )
        .chain_update(b"vm-tune/1")
        .chain_update(env!("CARGO_PKG_VERSION"))
        .chain_update(include_bytes!("../tiny.rs"))
        .chain_update(include_bytes!("model.rs"))
        .chain_update(include_bytes!("graph.rs"))
        .chain_update(include_bytes!("reduced.ptx"))
        .chain_update(options.tier.warmup_steps())
        .chain_update(include_bytes!("tune.rs"))
        .chain_update(uuid)
        .chain_update(driver.to_le_bytes())
        .chain_update(pack.digest())
        .chain_update(pin)
        .chain_update([options.fused as u8, options.crop as u8])
        .finalize();
    Ok(format!("{digest:x}"))
}
impl Tiny {
    /// Call once before use, in a private per-user cache directory. Returns
    /// (cache hit, graph kernel count), with zero kernels denoting direct mode.
    pub fn tune(&mut self, dir: &Path) -> Result<(bool, usize)> {
        ensure!(!self.rt.graph.active, "已经录制 Graph");
        fs::create_dir_all(dir)?;
        let path = dir.join(format!("{}.plan", self.cache_key));
        match fs::read(&path) {
            Ok(v) if v == b"graph\n" => return Ok((true, self.capture()?)),
            Ok(v) if v == b"direct\n" => return Ok((true, 0)),
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
        self.noise.fill(1234, 0);
        self.host[..HISTORY].fill(0.);
        self.host[HISTORY..HISTORY + Z].copy_from_slice(&self.noise.cfm);
        self.host[HISTORY + Z..HISTORY + Z + 9].copy_from_slice(&self.noise.phase);
        self.host[HISTORY + Z + 9..].copy_from_slice(&self.noise.excitation);
        let measure = |session: &Self| -> Result<(_, _)> {
            let _guard = session.rt.enter()?;
            let mut out = [0.; CROP];
            session.submit(&mut out, session.rt.tier.initial_steps())?;
            let mut timings = [0u128; 9];
            for dt in &mut timings {
                let start = Instant::now();
                session.submit(&mut out, session.rt.tier.initial_steps())?;
                *dt = start.elapsed().as_nanos();
            }
            timings.sort_unstable();
            Ok((timings[4], out))
        };
        let (direct, baseline) = measure(self)?;
        let count = self.capture()?;
        let (graph, actual) = measure(self)?;
        ensure!(baseline == actual, "Graph 自检不一致");
        let use_graph = graph < direct;
        self.rt.graph.active = use_graph;
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        file.write_all(if use_graph { b"graph\n" } else { b"direct\n" })?;
        drop(file);
        fs::rename(tmp, path)?;
        self.reset();
        Ok((false, if use_graph { count } else { 0 }))
    }
}
