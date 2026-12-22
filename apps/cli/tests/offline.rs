use std::process::{Command, Output};

fn cli(command: &str, device: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_voice-mocker"))
        .args([
            command,
            "--model",
            "missing",
            "--sha256",
            &"0".repeat(64),
            "--ort",
            "missing",
            "--device",
            device,
        ])
        .args(args)
        .output()
        .unwrap()
}
fn rejected(result: Output, code: i32, reason: &str) {
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(code), "{message}");
    assert!(result.stdout.is_empty());
    assert!(message.contains(reason), "{message}");
}
#[test]
fn authorization_and_cache_are_separate_from_inference() {
    let pin = "0".repeat(64);
    for (args, reason) in [
        (vec!["--reference", "ref"], "--authorized"),
        (vec!["--pack", "pack"], "--pack-sha256"),
        (vec!["--pack-sha256", &pin], "--pack"),
        (
            vec![
                "--reference",
                "ref",
                "--authorized",
                "--cache-pack",
                "pack",
                "--pack-sha256",
                &pin,
            ],
            "--cache-pack",
        ),
        (
            vec!["--pack", "a", "--cache-pack", "b", "--pack-sha256", &pin],
            "--cache-pack",
        ),
        (vec!["--precision", "stable"], "--precision"),
        (vec!["--start-ms", "1000"], "--reference"),
    ] {
        let mut options = vec!["input"];
        options.extend(args);
        rejected(cli("benchmark", "mlx", &options), 2, reason);
    }
}
#[test]
fn cpu_rejects_mlx_options() {
    rejected(
        cli("benchmark", "cpu", &["input", "--precision", "mixed"]),
        1,
        "仅供 MLX",
    );
    rejected(
        cli(
            "convert",
            "cpu",
            &[
                "input",
                "out",
                "--pack",
                "pack",
                "--pack-sha256",
                &"0".repeat(64),
            ],
        ),
        1,
        "仅供 MLX",
    );
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[test]
fn unsupported_platform_never_falls_back() {
    rejected(
        cli(
            "benchmark",
            "mlx",
            &["input", "--pack", "pack", "--pack-sha256", &"0".repeat(64)],
        ),
        1,
        "Apple Silicon",
    );
}
#[cfg(feature = "devices")]
#[test]
fn mlx_live_rejected_before_io() {
    rejected(
        cli("live", "mlx", &["--mic", "missing", "--phones", "missing"]),
        1,
        "禁止实时监听",
    );
}
