# 原生构建与发布

使用 rustup 和仓库固定的 Rust 1.100.1、Python 3.11+，从仓库根目录执行。无需麦克风、音色或模型即可运行测试。需要访问 crates.io。不要混用其他构建的 target 目录。

- macOS arm64 使用完整 Xcode，启用 Metal Toolchain，安装 CMake 3.31 和 libclang。在 Bash 中先 `source scripts/mlx.sh`。它下载并按 SHA-256 校验 MLX 0.32.2 及原生依赖，设置 CMake、Metal 和 macOS 14 部署环境。保持同一 shell。
- Windows x64 使用 Visual Studio 2022 Desktop development with C++、Windows SDK 和 MSVC Rust 工具链。Python 命令为 `python`。整合包在运行时加载应用私有的 CUDA 资源，构建和资源校验无需 GPU。
- Ubuntu 24.04 x64 安装 build-essential、pkg-config、libssl-dev、libasound2-dev、libxkbcommon-x11-dev、libwayland-dev、libfontconfig1-dev、libvulkan-dev、libegl-dev、libxcb1-dev。Linux 只打包 CLI，桌面代码参加测试。

```sh
cargo test --locked --workspace -- --test-threads=1
python3 scripts/package.py
```

脚本输出到 `out/`。桌面目标默认构建 `full` 包。`scripts/bundle.py` 从 GitHub Releases 和 PyPI 下载锁定 SHA-256 的模型与运行库归档到 `target/bundle-inputs/`，仅提取指定文件和许可，不安装 wheel。Windows 分发前须阅读 THIRD_PARTY.md 及 NVIDIA 条款。Linux 只打包 CLI。脚本解压、比对文件和检查 `--version`，桌面还运行 `verify-bundle`，macOS 另核对临时签名。`cargo run --locked -p voice-mocker -- --help` 可直接使用 CLI。开发用桌面入口为 `cargo run --locked -p voice-mocker-desktop -- --help`。

## 维护者

从已审查的公开源码构建。核对 Cargo.lock、许可、打包清单与所有待公开文件。对照 main 上 Native 的三平台结果，确认发布说明、版本与目标提交后创建带注释的 `v0.1.0-preview.2` 标签并单独推送。后续版本同步更新应用清单、Info.plist、脚本、工作流和版本说明。标签触发三平台重建，成功后创建草稿。下载并核验各包的 SHA256SUMS、授权声明和文件范围，确认同标签源码可用后发布预览。某平台失败时保留失败记录，仅可单独发布已核验资产并注明缺项。不要重用或移动已发布标签。官网只识别同一公开应用版本内的 `Voice-Mocker-<版本>-full-macos-arm64.zip`、`Voice-Mocker-<版本>-full-windows-x64.zip` 和 `SHA256SUMS`。保留这些文件名格式，勿将轻量版改名冒充整合包。

重建以固定源码和依赖为基础，不保证不同 SDK、工具链路径、压缩时间或签名生成逐字节相同的归档。正式签名与公证需要独立配置受保护的发行身份。
