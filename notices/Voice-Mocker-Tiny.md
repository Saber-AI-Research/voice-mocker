# Voice Mocker Tiny 1

2026-12-22 · Voice Mocker contributors。以下是公开上游权重的转换版本。没有人物录音、用户音色库或训练数据。仅使用已取得授权的声音。

- [Plachta / Seed-VC](https://huggingface.co/Plachta/Seed-VC/tree/257283f9f41585055e8f858fba4fd044e5caed6e) 的 Tiny DiT 与长度调节器按模型卡 GPL-3.0 提供。相应的混精转换部分按 GPLv3 发布。许可全文见 LICENSE。
- [Meta / XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/1a640f32ac3e39899438a2931f9924c02f080a54)、[FunASR / CAMPPlus](https://huggingface.co/funasr/campplus/tree/e4b6ede7ce16997aff4ae69fbca1f0175e2afede)、[FunAudioLLM / CosyVoice 300M](https://huggingface.co/FunAudioLLM/CosyVoice-300M/tree/24c40509c3c5ea6fe06b5f8790ff99e3714a6bee) 的 HiFT 部分按各模型卡 Apache-2.0 提供。见 Apache-2.0.txt。各上游作者保留原有权利。
- 修改内容包括截取 XLS-R 前 12 层、合并权重归一化、转置线性层、混合精度转换、固定 5 秒参考音编码图和张量重排。mixed.vmpack 包含 1,377 个张量。prepare.onnx 是由上游模型导出的图。manifest.json 还记录离线对照图的校验值，桌面运行仅需 prepare.onnx。
- tiny.cubin 来自项目的 kernels/cuda/tiny.cu，面向 sm_89，按项目 GPLv3 条款提供。模型资源归档不含 NVIDIA 运行库。

[下载对应模型源文件](https://github.com/Saber-AI-Research/voice-mocker/releases/tag/models-tiny-1)。资源归档的 source 目录包含原始 Seed-VC Tiny 检查点和配置。请勿运行不可信的序列化数据。其他输入的下载地址和 SHA-256 见 models.json。转换脚本、设备端源码及构建说明见[同标签源码](https://github.com/Saber-AI-Research/voice-mocker/tree/models-tiny-1)。上游推理代码见 [Seed-VC](https://github.com/Plachtaa/seed-vc/tree/51383efd921027683c89e5348211d93ff12ac2a8)。
