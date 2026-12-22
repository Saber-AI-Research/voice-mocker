mod run;
#[cfg(feature = "devices")]
use anyhow::Context;
use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand};
#[cfg(not(any(vm_mlx_bundle, vm_cuda_bundle)))]
use run::Run;
#[cfg(any(vm_mlx_bundle, vm_cuda_bundle))]
use run::bundle::Offline as Run;
use std::path::PathBuf;
use voice_core::{Clip, Library, Recording, Stop};
use zeroize::Zeroizing;

#[derive(Parser)]
#[command(
    name = "voice-mocker",
    version,
    about = "本地音色库 · 仅导入本人或获授权的 WAV，建议超过 5 秒、单人安静、无音乐"
)]
struct Cli {
    /// 独立私有目录。不指定时只在内存中使用，退出即清除。
    #[arg(long)]
    library: Option<PathBuf>,
    /// 从管道读一行口令；默认用终端隐藏输入。不要把口令放在命令行。
    #[arg(long, requires = "library")]
    password_stdin: bool,
    #[command(subcommand)]
    action: Action,
}
#[derive(Args)]
struct Source {
    wav: PathBuf,
    #[arg(long, default_value_t = 0)]
    start_ms: u32,
    /// 确认使用本人或已获授权的录音
    #[arg(long)]
    authorized: bool,
}
impl Source {
    fn clip(&self) -> Result<Clip> {
        ensure!(self.authorized, "请确认授权后加 --authorized");
        Recording::open(&self.wav)?.select(self.start_ms, true)
    }
}
#[derive(Subcommand)]
enum Action {
    /// 检查 WAV 可截取范围，不导入
    Range {
        wav: PathBuf,
    },
    /// 试听选中的五秒，不落盘
    Preview {
        #[command(flatten)]
        source: Source,
        #[arg(long)]
        phones: String,
    },
    /// 只有同时指定 --library 和 --save 才保存
    Add {
        #[command(flatten)]
        source: Source,
        #[arg(long)]
        name: String,
        #[arg(long)]
        save: bool,
        #[arg(long)]
        phones: Option<String>,
    },
    List {
        #[arg(default_value = "")]
        query: String,
    },
    Select {
        id: u64,
    },
    Listen {
        #[arg(long)]
        phones: String,
    },
    Rename {
        name: String,
    },
    Replace {
        #[command(flatten)]
        source: Source,
        #[arg(long)]
        confirm: u64,
    },
    Delete {
        #[arg(long)]
        confirm: u64,
    },
    Levels {
        #[arg(long)]
        monitor: u8,
        #[arg(long)]
        meeting: u8,
    },
    Devices,
    #[cfg(not(any(vm_mlx_bundle, vm_cuda_bundle)))]
    Inspect(run::Model),
    /// 核验随包资源，不加载 ORT 或启动 GPU
    #[cfg(any(vm_mlx_bundle, vm_cuda_bundle))]
    VerifyBundle,
    Convert {
        #[command(flatten)]
        run: Run,
        input: PathBuf,
        output: PathBuf,
    },
    Benchmark {
        #[command(flatten)]
        run: Run,
        input: PathBuf,
    },
    #[cfg(feature = "devices")]
    Live {
        #[command(flatten)]
        run: run::Run,
        #[arg(long)]
        mic: String,
        #[arg(long)]
        phones: String,
        /// 仅研发诊断：显式选择已安装的虚拟设备，不记忆发送开关
        #[arg(long, requires = "confirm_send")]
        test_port: Option<String>,
        #[arg(long, requires = "test_port")]
        confirm_send: bool,
    },
}
fn preview(clip: &Clip, phones: &str, volume: u8, stop: Stop) -> Result<()> {
    #[cfg(feature = "devices")]
    {
        voice_audio::devices::preview(clip, phones, volume, stop)
    }
    #[cfg(not(feature = "devices"))]
    {
        let _ = (clip, phones, volume, stop);
        anyhow::bail!("请使用启用 devices 的构建")
    }
}
fn library(dir: Option<PathBuf>, stdin: bool) -> Result<Library> {
    let Some(dir) = dir else {
        return Ok(Library::default());
    };
    let mut pass = Zeroizing::new(String::new());
    if stdin {
        std::io::stdin().read_line(&mut pass)?;
    } else {
        *pass = rpassword::prompt_password("本地库口令：")?;
    }
    Library::open(&dir, pass.trim_end_matches(['\r', '\n']))
}
fn main() -> Result<()> {
    let entered = std::time::Instant::now();
    let cli = Cli::parse();
    match &cli.action {
        Action::Convert { run, .. } | Action::Benchmark { run, .. } => run.validate(false)?,
        #[cfg(feature = "devices")]
        Action::Live { run, .. } => run.validate(true)?,
        _ => {}
    }
    let mut lib = library(cli.library, cli.password_stdin)?;
    match cli.action {
        Action::Range { wav } => {
            let recording = Recording::open(&wav)?;
            println!(
                "{}",
                serde_json::json!({"rate":recording.rate(),"max_start_ms":recording.max_start_ms()?,"duration_ms":5000})
            );
            return Ok(());
        }
        Action::Preview { source, phones } => {
            return preview(&source.clip()?, &phones, 65, lib.begin());
        }
        Action::Add {
            source,
            name,
            save,
            phones,
        } => {
            let clip = source.clip()?;
            if let Some(out) = phones {
                preview(&clip, &out, 65, lib.begin())?;
            }
            lib.add(&name, clip, save)?;
        }
        Action::List { query } => {
            for v in lib.search(&query) {
                println!(
                    "{}",
                    serde_json::json!({"id":v.id().to_string(),"name":v.name(),"selected":lib.selected().is_some_and(|s|s.id()==v.id()),"saved":v.saved(),"monitor":v.levels().0,"meeting":v.levels().1})
                );
            }
            if lib.selected().is_none() {
                eprintln!("请导入本人或已获授权的参考音，建议超过 5 秒，安静单人无音乐。");
            }
            return Ok(());
        }
        Action::Select { id } => lib.select(id)?,
        Action::Listen { phones } => {
            let v = lib.current()?;
            let clip = v.clip();
            let volume = v.levels().0;
            return preview(&clip, &phones, volume, lib.begin());
        }
        Action::Rename { name } => lib.rename(&name)?,
        Action::Replace { source, confirm } => {
            ensure!(lib.current()?.id() == confirm, "替换确认不匹配");
            lib.replace(source.clip()?)?;
        }
        Action::Delete { confirm } => lib.delete(confirm)?,
        Action::Levels { monitor, meeting } => lib.levels(monitor, meeting)?,
        #[cfg(not(any(vm_mlx_bundle, vm_cuda_bundle)))]
        Action::Inspect(model) => return model.inspect(),
        #[cfg(any(vm_mlx_bundle, vm_cuda_bundle))]
        Action::VerifyBundle => return run::bundle::verify(),
        Action::Convert { run, input, output } => {
            return run.file(&mut lib, input, Some(output), entered);
        }
        Action::Benchmark { run, input } => return run.file(&mut lib, input, None, entered),
        #[cfg(feature = "devices")]
        Action::Live {
            run,
            mic,
            phones,
            test_port,
            ..
        } => return run.live(&mut lib, mic, phones, test_port),
        Action::Devices => {
            #[cfg(feature = "devices")]
            {
                use voice_audio::devices::list;
                println!(
                    "{}",
                    serde_json::json!({"inputs":list(true).context("无法枚举麦克风")?,"outputs":list(false)?})
                );
                return Ok(());
            }
            #[cfg(not(feature = "devices"))]
            anyhow::bail!("请使用启用 devices 的构建")
        }
    }
    println!(
        "{}",
        serde_json::json!({"selected":lib.selected().map(|v|v.id().to_string()),"saved":lib.selected().is_some_and(|v|v.saved()),"needs_import":lib.selected().is_none(),"mic":false,"sending":false})
    );
    Ok(())
}
