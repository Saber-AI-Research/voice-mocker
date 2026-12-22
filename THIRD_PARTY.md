# 来源与第三方声明

自有 Rust、CUDA、Metal、打包与文档按 GPL-3.0-only 发布，见 LICENSE。以 [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc/tree/51383efd921027683c89e5348211d93ff12ac2a8) 的 GPLv3 推理流程为参考。2026 年 Voice Mocker contributors 将 Tiny 的处理阶段实现为本地 Rust 后端，并适配固定形状导出、缓存、流式调度和桌面交互。保留上游作者的权利。HiFT 的上游 generator 另标注 Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu)，Apache-2.0。上游 Python 工程仅用于导出。模型条款见 MODELS.md。

## 随程序提供

- 项目图标由项目方使用 GPT Image 生成，PNG 和 ICNS 为其衍生尺寸，随本项目按相同条款提供。不授予商标权。GPUI Kit 0.13 和 GPUI 组件使用 Apache-2.0，图标集另见 gpui-kit-assets 的 LICENSE-LUCIDE（ISC 与 MIT）。
- `nnnoiseless` 0.5.2 采用 BSD-3-Clause。`DenoiseState::new` 静态包含 `src/weights.rnn`，即使默认关闭也应随包保留声明。该文件 87,521 字节，SHA-256 为 `e6de5fbfadf7ec91d1b24d6a6ccfd0290cb4d8bf555c5eab3ce41506f67a58b1`。六个三字节层头之外的全部参数与 [Xiph RNNoise 的 rnn_data.c](https://github.com/xiph/rnnoise/blob/231b9c02d14a74cb449a98004cb7a2cf1bdeca2f/src/rnn_data.c) 逐数组相符。两份 BSD 声明位于源码 `crates/voice-audio/` 和包内 `Notices/`。没有使用外部降噪权重。
- Rust 依赖版本、源与校验值见 Cargo.lock。包内 Notices/dependencies.txt 列出该程序的 Cargo 常规依赖与许可证，Notices 同时包含随 crate 提供的许可和补充文本。双重许可可选择兼容的 MIT 或 Apache-2.0 分支。MPL-2.0 组件保持原许可，可通过清单中对应 crates.io 版本取得未修改源码。完整对应项目源码和构建脚本见 [版本标签](https://github.com/Saber-AI-Research/voice-mocker/tags)。
- Apple Silicon 构建使用 mlx-rs 0.34.0、mlx-sys 0.7.0（MIT 或 Apache-2.0）、MLX 0.32.2 和 MLX-C（MIT）、fmt、nlohmann/json、gguf-tools（MIT 系列）及 Apple metal-cpp（Apache-2.0）。保留原生许可和着色器。Xcode、Apple SDK 和系统框架由开发者或操作系统提供，不复制 SDK。

## 整合包与外部资源

- 桌面 full 包附带转换后的模型，见 `Notices/Voice-Mocker-Tiny.md`。`ort` 是 Rust 绑定。动态加载的 Microsoft ONNX Runtime 1.23.2（MIT）及其第三方声明见 `Notices/ORT.txt` 与 `Notices/ORT-ThirdParty.txt`。
- Windows full 包包含项目生成的 `tiny.cubin` 和应用私有的原版 `cublasLt64_12.dll`。NVIDIA 保留其权利。该 DLL 仅限本应用调用，适用 `Notices/cuBLAS.txt` 及 [CUDA 12.9.1 EULA 第 1.1.2 节和附件 A](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html)。请在下载和使用前阅读条款。不得将该库作为独立产品再分发。进一步分发须自行满足相应协议。项目 GPL 不适用于 NVIDIA 组件。
- 驱动、完整 CUDA Toolkit、MSVC 运行库和人物声音不在包内。历史实验中的其他模型也不在本发行范围。

### Additional permission under GNU GPL version 3 section 7

For the original Voice Mocker code whose copyright we hold, we grant additional permission to link or combine that code with the NVIDIA CUDA driver and cuBLASLt library and convey the resulting work. This permission does not relicense any third-party work or grant any rights in NVIDIA software, model weights or upstream Seed-VC code. Their respective terms continue to apply.
