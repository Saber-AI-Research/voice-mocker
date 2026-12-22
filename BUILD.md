# 原生构建与发布

使用 rustup 和仓库固定的 Rust 1.100.1、Python 3.11+，从仓库根目录执行。无需麦克风、音色或模型即可运行测试。需要访问 crates.io。不要混用其他构建的 target 目录。

- macOS arm64 使用完整 Xcode，启用 Metal Toolchain，安装 CMake 3.31 和 libclang。在 Bash 中先 `source scripts/mlx.sh`。它下载并按 SHA-256 校验 MLX 0.32.2 及原生依赖，设置 CMake、Metal 和 macOS 14 部署环境。保持同一 shell。
- Windows x64 使用 Visual Studio 2022 Desktop development with C++、Windows SDK 和 MSVC Rust 工具链。Python 命令为 `python`。公开包在运行时加载外部 CUDA 资源，构建无需 GPU。
- Ubuntu 24.04 x64 安装 build-essential、pkg-config、libssl-dev、libasound2-dev、libxkbcommon-x11-dev、libwayland-dev、libfontconfig1-dev、libvulkan-dev、libegl-dev、libxcb1-dev。Linux 只打包 CLI，桌面代码参加测试。

```sh
if [ "$(uname -s)" = Darwin ]; then
    # 在 GPUI 初始化 AppKit 前单独运行依赖墙钟计时的合成测试
    timing=tests::synthetic_continuous_stream_proves_no_dry_leak_and_handles_backlog_and_overflow
    cargo test --locked -p voice-mocker-desktop --bin voice-mocker-desktop "$timing" -- --exact
    cargo test --locked --workspace -- --test-threads=1 --skip "$timing"
else
    cargo test --locked --workspace -- --test-threads=1
fi
python3 scripts/package.py
```

脚本仅从本次原生构建取一个程序、静态资源、文档和依赖声明，输出到 `out/`。它会解压、比对文件、检查 `--version`，macOS 还会核对临时签名。`cargo run --locked -p voice-mocker -- --help` 可直接使用 CLI。开发用桌面入口为 `cargo run --locked -p voice-mocker-desktop -- --help`。

## 维护者

从已审查的公开源码构建。核对 Cargo.lock、许可、打包清单与所有待公开文件。对照 main 上 Native 的三平台结果，确认发布说明、版本与目标提交后创建带注释的 `v0.1.0-preview.1` 标签并单独推送。后续版本同步更新应用清单、Info.plist、脚本、工作流和版本说明。标签触发三平台重建，成功后创建草稿。下载并核验各包的 SHA256SUMS、授权声明和文件范围，确认同标签源码可用后发布预览。某平台失败时保留失败记录，仅可单独发布已核验资产并注明缺项。不要重用或移动已发布标签。

重建以固定源码和依赖为基础，不保证不同 SDK、工具链路径、压缩时间或签名生成逐字节相同的归档。正式签名与公证需要独立配置受保护的发行身份。
