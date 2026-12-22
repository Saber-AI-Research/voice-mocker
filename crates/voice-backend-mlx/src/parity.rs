//! Optional diagnostic exports. No intermediate host reads in the Backend.
use super::*;
use mlx_rs::transforms::eval;
use std::time::Instant;

pub struct Replay {
    r: Runner,
    stages: [Graph; 4],
    isolated: Graph,
}
fn stage(slots: weights::Slots, compiled: bool, n: usize) -> Graph {
    let f = move |args: &[Array]| -> Result<Vec<Array>, Exception> {
        let m = Model {
            slots: &slots,
            inputs: args,
        };
        let a = &args[args.len() - 5..];
        let x = &a[4];
        Ok(vec![match n {
            0 => m.xlsr(x)?,
            1 => m.regulator(x)?,
            2 => m.dit(x, &a[1], None)?,
            _ => m.hift(x, &a[2], &a[3])?[3].clone(),
        }])
    };
    if compiled {
        Box::new(compile(f, false))
    } else {
        Box::new(f)
    }
}
fn check(x: &[f32], n: &Noise) -> Result<()> {
    validate(x)?;
    ensure!(
        n.cfm.len() == 80 * 63
            && n.excitation.len() == 9 * 16128
            && n.cfm
                .iter()
                .chain(&n.phase)
                .chain(n.excitation.iter())
                .all(|x| x.is_finite()),
        "invalid noise"
    );
    Ok(())
}
impl Replay {
    pub fn load(pack: &Pack, v: PreparedVoice<'_>, options: Options) -> Result<Self> {
        let voice = copy_voice(v)?;
        let r = Runner::load(pack, &voice, options, None)?;
        let stages = std::array::from_fn(|i| stage(r.slots.clone(), options.compiled, i));
        let slots = r.slots.clone();
        let hift = move |args: &[Array]| -> Result<Vec<Array>, Exception> {
            let m = Model {
                slots: &slots,
                inputs: args,
            };
            let a = &args[args.len() - 3..];
            Ok(m.hift(&a[0], &a[1], &a[2])?.to_vec())
        };
        let isolated: Graph = if options.compiled {
            Box::new(compile(hift, false))
        } else {
            Box::new(hift)
        };
        Ok(Self {
            r,
            stages,
            isolated,
        })
    }
    /// Returns elapsed milliseconds for lazy construction and for synchronized completion.
    pub fn prepared(&mut self, x: &[f32], n: &Noise, out: &mut [f32; CROP]) -> Result<[f64; 2]> {
        check(x, n)?;
        let start = Instant::now();
        let y = self.r.submit(x, n)?;
        let build = start.elapsed();
        Runner::read(&y, out)?;
        Ok([
            build.as_secs_f64() * 1000.,
            start.elapsed().as_secs_f64() * 1000.,
        ])
    }
    pub fn stages(&mut self, x: &[f32], n: &Noise, out: &mut [f32; CROP]) -> Result<[f64; 4]> {
        check(x, n)?;
        self.r.inputs(x, n);
        let args = &mut self.r.args;
        let len = args.len() - 4;
        args.push(args[len].clone());
        let mut times = [0.; 4];
        for (i, f) in self.stages.iter_mut().enumerate() {
            let start = Instant::now();
            let y = f(args)?.pop().context("missing stage")?;
            y.eval()?;
            times[i] = start.elapsed().as_secs_f64() * 1000.;
            args[len + 4] = y;
        }
        Runner::read(&args[len + 4], out)?;
        args.truncate(len);
        Ok(times)
    }
    /// Offline only. Feed both solvers the same history/noise and cross their
    /// regulator outputs to isolate acoustic conditioning from solver precision.
    pub fn inspect(
        &mut self,
        x: &[f32],
        n: &Noise,
        regulator: Option<&[f32]>,
    ) -> Result<Vec<Vec<f32>>> {
        check(x, n)?;
        self.r.inputs(x, n);
        let args = &mut self.r.args;
        let len = args.len() - 4;
        let mut outputs = vec![];
        args.push(args[len].clone());
        if let Some(reg) = regulator {
            ensure!(reg.len() == 63 * 384, "invalid regulator");
            args[len + 4] = Array::from_slice(reg, &[1, 63, 384]);
        }
        for f in &mut self.stages[if regulator.is_some() { 2 } else { 0 }..3] {
            let y = f(args)?.pop().context("missing stage")?;
            args[len + 4] = y.clone();
            outputs.push(y);
        }
        args[len + 1] = args.pop().unwrap();
        outputs.extend((self.isolated)(args)?);
        args.truncate(len);
        eval(&outputs)?;
        outputs
            .iter()
            .map(|y| Ok(y.try_as_slice::<f32>()?.to_vec()))
            .collect()
    }
    /// Hold the harmonic source fixed while changing the conditioning mel.
    pub fn source_control(&self, mel: &[f32], src: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            mel.len() == 80 * 63 && src.len() == 16128,
            "invalid control"
        );
        let model = Model {
            slots: &self.r.slots,
            inputs: &self.r.args,
        };
        let mel = Array::from_slice(mel, &[1, 80, 63]).transpose_axes(&[0, 2, 1])?;
        let src = Array::from_slice(src, &[1, 16128, 1]);
        let y = model.synthesize(&mel, &src)?;
        Ok(y[1].try_as_slice::<f32>()?.to_vec())
    }
    pub fn replay(
        &mut self,
        history: &[f32],
        n: &Noise,
        isolated: Option<&[f32]>,
        mut tap: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<()> {
        check(history, n)?;
        let names = [
            "normalized",
            "xlsr",
            "regulator",
            "dit_00",
            "dit_01",
            "dit_02",
            "dit_03",
            "dit_04",
            "dit_05",
            "dit_06",
            "dit_07",
            "dit_08",
            "dit_09",
            "mel",
            "f0",
            "source",
            "waveform",
            "crop",
        ];
        let mut x = vec![0.; HISTORY];
        normalize_xlsr(history, &mut x);
        self.r.inputs(&x, n);
        let args = &self.r.args;
        let len = args.len() - 4;
        let outputs = if let Some(mel) = isolated {
            ensure!(
                mel.len() == 80 * 63 && mel.iter().all(|x| x.is_finite()),
                "invalid mel"
            );
            self.r.args[len + 1] = Array::from_slice(mel, &[1, 80, 63]);
            (self.isolated)(&self.r.args)?
        } else {
            (self.r.trace)(args)?
        };
        self.r.args.truncate(len);
        eval(&outputs)?;
        ensure!(
            outputs.len() == if isolated.is_some() { 4 } else { 18 },
            "incomplete trace"
        );
        for (name, y) in names[names.len() - outputs.len()..].iter().zip(outputs) {
            tap(name, y.try_as_slice::<f32>()?)?;
        }
        Ok(())
    }
}
