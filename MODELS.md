# 模型、导出与本地运行

从 preview.2 起，桌面 `full` 整合包已内置转换所需的 `mixed.vmpack`、`prepare.onnx`、`manifest.json` 和 ORT 1.23.2。macOS 还含 MLX 着色器，Windows 还含 `tiny.cubin` 和 cuBLASLt。保留整份应用目录，正常双击即可。验证完整性时，在解压目录运行 `"./Voice Mocker.app/Contents/MacOS/voice-mocker-desktop" verify-bundle` 或 `./voice-mocker-desktop.exe verify-bundle`，不打开设备。通过校验表示资源匹配，不保证硬件实时性能。

[模型来源、修改及许可](notices/Voice-Mocker-Tiny.md) · [模型资源与对应源文件](https://github.com/Saber-AI-Research/voice-mocker/releases/tag/models-tiny-1)。下文供自行导出、开发和 Linux 离线对照使用。仅在你认可相应条款并有使用权时自行取得。表中为上游模型卡标注，训练数据、使用者声音、衍生图和组合包的权利必须分别判断。

| 输入 | 作用 | 模型卡 |
| --- | --- | --- |
| [Plachta/Seed-VC](https://huggingface.co/Plachta/Seed-VC) | Tiny DiT、长度调节器与 YAML | GPL-3.0 |
| [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | XLS-R 前 12 层与配置 | Apache-2.0 |
| [funasr/campplus](https://huggingface.co/funasr/campplus) | 说话人向量 | Apache-2.0 |
| [FunAudioLLM/CosyVoice-300M](https://huggingface.co/FunAudioLLM/CosyVoice-300M) | HiFT 声码器与基频预测 | Apache-2.0 |

## 独立获取

从同标签源码根目录运行。`scripts/models.json` 固定了 6 个原始文件的仓库修订和 SHA-256。第一条命令只在显式请求时从 Hugging Face 取缺失文件，第二条只检查本地文件。校验不通过时停止，不覆盖已有文件。应用本身不自动下载模型。

```sh
python3 scripts/models.py --fetch models/weights
python3 scripts/models.py models/weights
```

## 实验性导出

此路径尚未通过完整模型推理验收。原始检查点不是应用可读的模型包。只在隔离环境中运行已审查的模型和上游代码，PyTorch 检查点反序列化可能执行代码。使用独立的 Python 3.11 环境，参照 Seed-VC 依赖，需 CPU PyTorch、torchaudio、transformers 4.46.3、numpy 1.26、scipy、librosa、munch、einops、descript-audio-codec、PyYAML 和 onnx。使用支持 `torch.onnx.export` 的 `dynamo=False` 与 `external_data=False` 参数的 PyTorch 版本。不要把输出提交到仓库。

```sh
git clone https://github.com/Plachtaa/seed-vc.git models/seed-vc
git -C models/seed-vc checkout --detach 51383efd921027683c89e5348211d93ff12ac2a8
python3 -B research/export/pack.py models/mixed.vmpack --precision mixed
python3 -B research/export/stages.py models/graphs
```

记录导出时打印的整包和 manifest.json 摘要，分别作为 PACK_SHA 和 MANIFEST_SHA。不要用未经验证的第三方图或动态库。原生实时路径使用 `vm-ort/2` 清单、`prepare.onnx` 和 `vm-pack/2` 混合精度包（1,377 个张量）。CLI 离线 CPU 还需要 `xlsr.onnx`、`regulator.onnx`、`dit.onnx`、`hift.onnx`。从 [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2) 获取匹配平台的 1.23.2 CPU 动态库，核验供应方和来源。

```sh
# macOS，设置好变量后在解压目录启动
"./Voice Mocker.app/Contents/MacOS/voice-mocker-desktop" --device mlx --model "$GRAPHS" --sha256 "$MANIFEST_SHA" --pack "$PACK" --pack-sha256 "$PACK_SHA" --ort "$ORT"
# Linux，检查完整图包后进行离线文件转换
./voice-mocker inspect --model "$GRAPHS" --sha256 "$MANIFEST_SHA"
./voice-mocker convert input.wav output.wav --reference reference.wav --authorized --device cpu --model "$GRAPHS" --sha256 "$MANIFEST_SHA" --ort "$ORT"
```

GRAPHS 指向模型图目录，PACK 和 ORT 指向文件，均使用绝对路径。Windows x64 的 PowerShell 参数形式如下。

```powershell
.\voice-mocker-desktop.exe --device cuda --model $GRAPHS --sha256 $MANIFEST_SHA --pack $PACK --pack-sha256 $PACK_SHA --ort $ORT
```

Windows 还要求图目录内有 `tiny.cubin` 和 `cublasLt64_12.dll`，并严格检查它们与 ORT 的大小和 SHA-256。对照 `apps/desktop/src/runtime.rs` 的 `verify_win_cuda_runtime` 和 `BUNDLE_*` 常量。参考来源为 CUDA 12.9 的 nvcc V12.9.86（`nvcc -arch=sm_89 -cubin kernels/cuda/tiny.cu -o tiny.cubin`）、NVIDIA cuBLAS 12.9.1.4 和 ORT 1.23.2 的 Windows x64 wheel。工具链差异可能导致输出不匹配，请保留校验，未匹配时不能运行 CUDA。自行构建须核对供应方协议及再分发条件。
