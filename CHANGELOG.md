# Voice Mocker v0.1.0-preview.2

[官网](https://voicemocker.saber-ai.org/) · [使用说明](https://github.com/Saber-AI-Research/voice-mocker/blob/v0.1.0-preview.2/README.md) · [模型来源与对应源文件](https://github.com/Saber-AI-Research/voice-mocker/releases/tag/models-tiny-1) · [第三方条款](https://github.com/Saber-AI-Research/voice-mocker/blob/v0.1.0-preview.2/THIRD_PARTY.md)

桌面版请选择文件名带 `full` 的 ZIP。核对 SHA256SUMS 后完整解压，打开应用并导入至少五秒获授权的 WAV。随包提供 Tiny 混精权重、参考音编码图及 ONNX Runtime，无需另行下载模型。没有人物音色。

- macOS 14+ Apple Silicon 使用 MLX 和 Metal，仅临时签名，未经公证。
- Windows 11 x64 需要 NVIDIA sm_89、支持 CUDA 12.9 的驱动和 VC++ x64 运行库。应用未签名，内含独立授权的 cuBLASLt。下载前请阅读 [NVIDIA 条款](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html)。
- Linux x64 仍单独提供命令行工具，不含模型。

开发预览。macOS 托管机器的合成计时测试曾出现波动。资源校验未覆盖真实 GPU 实时转换、麦克风或干净系统安装。

## v0.1.0-preview.1 历史记录

首次公开开发预览。支持本机参考音管理、音频设备选择、五档运算强度、可选输入降噪与自然美声。开发者模式默认关闭，开启后显示实时指标。

下载前请看 [使用说明](https://github.com/Saber-AI-Research/voice-mocker#readme)。仅下载本页列出的资产并核对 SHA256SUMS。macOS arm64 使用临时签名，未公证。Windows x64 未签名。Linux x64 仅提供 CLI。请完整解压到新目录。

**需要自备转换模型和运行库。** 未配模型无法变声。没有随包人物音色、Seed-VC 权重、ORT 或 CUDA DLL。输入降噪包含 BSD 授权的 RNNoise 参数。请查看同版本 MODELS.md 和 THIRD_PARTY.md。未验收真实麦克风、GPU 实时性能或干净系统安装。
