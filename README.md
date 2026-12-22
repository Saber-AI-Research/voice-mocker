# Voice Mocker

原生 Rust 变声工作台。选取一段获得授权的 WAV，在本机管理参考音色，配好模型后用耳机监听转换结果。没有预置人物音色，不会自动把音频送入会议软件。

[官网整合包](https://voicemocker.saber-ai.org/) · [版本与下载](https://github.com/Saber-AI-Research/voice-mocker/releases) · [模型与运行库](MODELS.md) · [构建和发布](BUILD.md) · [第三方许可](THIRD_PARTY.md)

**0.1.0-preview.2 桌面整合包**。下载带 `full-macos-arm64` 或 `full-windows-x64` 的 ZIP，完整解压即可从应用目录读取 Tiny 模型、参考音编码图及运行库。无需另行导出模型、安装 Python 或联网获取权重。请保留包内 Notices。首次使用需自备获授权的参考 WAV。旧版 preview.1 仍需自配模型。Linux CLI 单独提供。

| 目标 | 内容 | 限制 |
| --- | --- | --- |
| macOS 14+ Apple Silicon | `macos-arm64.zip` 中的 Voice Mocker.app，MLX / Metal | 临时签名，无 Developer ID 和公证 |
| Windows 11 x64 | `windows-x64.zip` 中的 `voice-mocker-desktop.exe` | 无 Authenticode 签名，实时后端针对 NVIDIA sm_89，需支持 CUDA 12.9 的驱动与 [微软 VC++ x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) |
| Linux x86_64 | `linux-x64-cli.zip` 中的 `voice-mocker` | Ubuntu 24.04 构建目标，文件工具和 ORT CPU 离线对照，不提供实时桌面包 |

## 开始使用

1. 从同一版本下载 ZIP 和 `SHA256SUMS`。用 `shasum -a 256 文件名.zip`、`Get-FileHash 文件名.zip -Algorithm SHA256` 或 `sha256sum 文件名.zip` 核对相应行。完整解压到新目录。如果系统阻止运行，请改用源码构建，保留系统防护。
2. 桌面版启动时可能申请麦克风权限。戴好耳机，调低监听音量。导入至少 5 秒、无配乐的单人 WAV，只使用自己的声音或已取得明确授权的录音。选择「仅本次使用」或「保存并使用」。保存的音色会留在本机，卸载应用前请单独处理。请勿用于冒充他人或误导听众。
3. 桌面整合包直接打开应用，选择输入和耳机，点击「开始变声」。运算强度有很弱、弱（默认）、中、强、自动，影响计算负载与细节。静音或停止后可以调整输入降噪和自然美声。在「音频设置」开启开发者模式可查看耗时、队列、超期与丢块。完成后点击「停止」。
4. Linux 可直接运行 `./voice-mocker --help` 和 `./voice-mocker range reference.wav`，后者只检查文件可选范围。`convert` 需要完整的本地模型和 ORT，参数见 `./voice-mocker convert --help`。

## 项目与许可

`apps` 提供桌面和命令行入口。`crates` 包含音频、存储、推理调度、MLX / CUDA / ORT 后端和模型包校验。`kernels/cuda` 是设备端源码。

Copyright © 2026 Voice Mocker contributors. 自有代码以 [GPL-3.0-only](LICENSE) 发布，参考 Seed-VC Tiny。项目自有代码的 CUDA 链接附加许可见 [第三方声明](THIRD_PARTY.md)。第三方代码、权重、数据和运行库各有许可。提交问题和改动前请阅读 [贡献指南](CONTRIBUTING.md)。
