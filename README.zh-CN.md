# IndexTTS-2.5 / 2.0 wgpu

**用 Rust + wgpu 与纯安全 Rust CPU 后端原生运行 IndexTTS-2.5 与 IndexTTS-2.0 零样本多语种语音合成 —— 严格无损（不做量化）、多格式音频解码、情绪控制与纯 Rust 文本正则。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/index-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/index-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/index-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/index-tts-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/index-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装)

[English](README.md) · **简体中文**

[IndexTTS](https://github.com/index-tts/index-tts) 的原生 Rust 实现，同时支持
**IndexTTS-2.5**（[arXiv:2601.03888](https://arxiv.org/abs/2601.03888)）与
**IndexTTS-2.0**（[arXiv:2506.21619](https://arxiv.org/abs/2506.21619)）——
包含 Wav2Vec2-BERT、CAMPPlus、语义编解码器（2.5 `codec.pth` / 2.0 MaskGCT
`RepCodec`）、自回归 GPT 主干（含 Conformer + Perceiver 条件编码与可选
QwenEmotion）、流匹配 S2Mel DiT + WaveNet 解码器以及 BigVGAN 22.05 kHz
声码器 —— GPU 部分通过 [wgpu](https://github.com/gfx-rs/wgpu) 加速。

目标很简单：让 IndexTTS-2.5 和 IndexTTS-2.0 **在本地原生跑起来** —— 运行时
不需要 Python、不需要 PyTorch、不需要 ONNX Runtime、不需要 C++
SentencePiece/OpenFST，也不需要 CUDA toolkit。

### 特性

* 🦀 纯 Rust —— 一个二进制，不用装别的东西
* 🎮 通过 wgpu 使用 GPU（Vulkan / Metal / GL / WebGPU），各家显卡同一条代码路径，无硬件/厂商 ID 分支
* 🧮 原生纯安全 Rust CPU 后端（`--device cpu`，且 `--device auto` 在无可用硬件 GPU 时自动回退）—— 零 `unsafe`、零架构专属内联指令、零外部 BLAS 依赖，基于 `rayon` 多核分块 `4x8` GEMM/GEMV
* 💎 严格无损 —— `f16` 权重（GPU 为 `f16-packed u32`，CPU 为 `NR=8` 预打包 / 行主序 `f16`）+ `f32` 计算基线，按能力运行时门控 `shader_f16` / `subgroup` kernel（不做 int8/W8/FP8 量化）
* 🖥️ Windows / macOS / Linux
* 🔁 双版本权重自动识别 —— 同时支持 **IndexTTS-2.5**（`tiktoken`、`codec.pth`）与 **IndexTTS-2.0**（纯 Rust SentencePiece Unigram `bpe.model`、MaskGCT `RepCodec`、34 行说话人/语速条件与 `gpt_layer`）
* 🎭 完整情绪控制 —— 参考音频（`--emo-audio` + `--emo-alpha`）、8 维向量（`--emo-vector`）、随机矩阵采样（`--use-random`）及 `QwenEmotion` 文本推断情绪（`--use-emo-text`、`--emo-text`）
* 🎧 纯 Rust `symphonia` 音频解码（等价于 `librosa.load`）—— 直接读取 WAV、FLAC、MP3、OGG/Vorbis、M4A/MP4/AAC/ALAC、AIFF、ADPCM 与 MKV/WebM 参考音频
* 🌏 Tokenizer 映射全部 106 个 IndexTTS Whisper 语言代码；纯 Rust 文本正则（零 FST/C++）覆盖 `zh`/`zh/en`/`en/zh`/`zhen`/`yue`、`en`、`es`、`fr`、`pt`、`de`、`cs`、`ar`、`ja`（可选 `memmap2` MeCab 102 字典，无字典自动回退内置分词），以及 `it`/`ru` 保守单位/百分比规则
* 🎙️ 常驻引擎与 LRU 音色/情绪特征缓存（另支持分阶段低显存模式）、`--low-vram` 长文本自动切分、流式回调 API（`infer_stream` / `--stream` / `--quick-streaming-tokens`）、YAML 词表覆盖与 `--json` 输出
* 🧪 分阶段黄金对齐测试集（`nn_parity`、`gpt_parity`、`s2mel_parity`、`stage_parity`、`v2_parity`、`text_parity`）与静态 WGSL 校验（`naga`）

### 安装

```bash
git clone https://github.com/eclipse005/index-tts-wgpu.git
cd index-tts-wgpu
cargo build --release        # target/release/index-tts
```

需要较新的 stable Rust（edition 2021）。GPU 驱动（Vulkan / Metal / GL）为可选项 ——
无可用硬件 GPU 时，`--device auto` 会自动回退到纯 Rust CPU 后端（也可直接传
`--device cpu`）。编译**不需要** CUDA toolkit、Python 环境、ONNX Runtime、
OpenFST、SentencePiece C++ 或模型权重。（本机追求更高 CPU 吞吐时，可选用
`RUSTFLAGS="-C target-cpu=native" cargo build --release`。）

| 依赖 | 什么时候需要 |
|---|---|
| `onnxruntime` | 不需要。所有阶段全部以纯 Rust + wgpu 原生运行。 |
| `symphonia` | 已内建编译（`pcm`、`wav`、`flac`、`mp3`、`ogg`、`vorbis`、`aac`、`isomp4`、`alac`、`aiff`、`adpcm`、`mkv`、`opt-simd`）。MPL-2.0，见 [NOTICE](NOTICE)。 |
| `INDEX_TTS_JA_DIC` | 可选。指向 MeCab 102 字典目录（如 `unidic_lite/dicdir`）可启用字典日语分词；未设置时自动回退内置分词。 |

### 下载模型

权重**不在**本仓库内。请下载官方 checkpoint（权利归原作者）：

* **IndexTTS-2.5**：[IndexTeam/IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5)（Hugging Face）
* **IndexTTS-2.0**：[IndexTeam/IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2)（Hugging Face）· [ModelScope](https://modelscope.cn/models/IndexTeam/IndexTTS-2)

默认按顺序查找 `INDEX_TTS_MODEL_DIR`、`./checkpoints`、`./checkpoints_25`、
`./checkpoints_2`，也可以通过 `--model-dir <dir>` 显式指定。

**IndexTTS-2.5 必需文件：**

* `config.yaml`、`gpt.pth`、`s2mel.pth`、`codec.pth`
* `multilingual_zh_ja_yue_char_del.tiktoken`、`pinyin.vocab`
* `wav2vec2bert_stats.pt`、`feat1.pt`、`feat2.pt`
* 可选：`qwen0.6bemo4-merge/`（用于 `--use-emo-text`）

**IndexTTS-2.0 必需文件：**

* `config.yaml`、`gpt.pth`、`s2mel.pth`、`bpe.model`
* `wav2vec2bert_stats.pt`、`feat1.pt`、`feat2.pt`
* `semantic_codec_model.safetensors`（MaskGCT `RepCodec`，通常置于 `hf_cache/`）
* 可选：`qwen0.6bemo4-merge/`（用于 `--use-emo-text`）

**`hf_cache/` 共享辅助权重**（2.0 与 2.5 可通过符号链接或 NTFS junction 共用同一份 `hf_cache/`）：

* `w2v-bert-2.0/`（`model.safetensors`、`config.json`）
* `campplus_cn_common.bin`
* `bigvgan/`（`bigvgan_generator.pt`、`config.json`）
* `semantic_codec_model.safetensors`（2.0 必需）

### 快速上手

列出所有可见 wgpu 适配器与能力（`*` 标记当前选中项）：

```bash
index-tts devices
```

零模型/零 GPU 预览纯 Rust 文本正则与分段结果：

```bash
index-tts normalize --lang DE --text "Treffen um 14:30 Uhr, 20% Rabatt." --json
```

合成语音（支持 WAV、MP3、FLAC、OGG、M4A/AAC 等格式参考音频）：

```bash
index-tts tts \
  --model-dir ./checkpoints \
  --lang ZH \
  --spk-audio ./reference.mp3 \
  --text "你好，欢迎使用纯 Rust 和 wgpu 驱动的语音合成引擎。" \
  --out ./out.wav \
  --resident \
  --stream \
  --quick-streaming-tokens 24 \
  --json
```

只需把 `--model-dir` 指向 2.0 目录即可自动切换 IndexTTS-2.0：

```bash
index-tts tts \
  --model-dir ./checkpoints_2 \
  --lang EN \
  --spk-audio ./reference.wav \
  --text "Hello from IndexTTS 2.0 running natively on wgpu." \
  --use-emo-text \
  --out ./out_v2.wav
```

运行内置多场景基准测试（常驻模式、特征缓存复用、热启动 RTF）：

```bash
index-tts bench --model-dir ./checkpoints --spk-audio ./reference.wav --use-qwen-emo --num-beams 3 --seed 42
```

### 参数

`tts` 子命令（同时兼容 snake_case 别名，如 `--spk_audio`、`--model_dir`、
`--emo_audio`、`--num_beams`）：

| 参数 | 说明 |
|---|---|
| `--text <str>` | 输入文本（必需） |
| `--spk-audio <path>` | 参考说话人音频（WAV/MP3/FLAC/OGG/M4A/AAC/ALAC/AIFF/MKV；别名 `--voice`，必需） |
| `-o, --out <wav>` | 输出 WAV 路径（22050 Hz, 16-bit PCM），默认 `output.wav` |
| `--lang <code>` | 语言代码（106 个 IndexTTS 代码；支持 `zh-CN`、`en-GB`、`pt-BR` 等区域标签），默认 `ZH` |
| `--model-dir <dir>` | 权重目录（默认读 `INDEX_TTS_MODEL_DIR` / `./checkpoints` / `./checkpoints_25` / `./checkpoints_2`） |
| `--device <sel>` | 后端选择器（`auto`、`discrete`、`integrated`、`cpu`、`wgpu-cpu`、`vulkan:N`、`metal:N`、`gl:N`、`#N`、`N` 或名称子串）。`auto` 在无可用硬件 GPU 时自动回退到纯 Rust CPU 后端 |
| `--emo-audio <path>` | 可选情绪参考音频 |
| `--emo-alpha <f>` | 情绪混合权重，范围 `0.0..=1.0`，默认 `1.0` |
| `--emo-vector <8 floats>` | 逗号分隔的 8 维情绪向量（`happy,angry,sad,afraid,disgusted,melancholic,surprised,calm`） |
| `--use-random` | 从情绪矩阵随机采样，替代余弦相似度匹配 |
| `--use-emo-text` | 通过 `QwenEmotion` 从文本推断情绪向量 |
| `--emo-text <str>` | `--use-emo-text` 启用时的情绪提示文本（默认使用 `--text`） |
| `--qwen-max-new-tokens <n>` | `QwenEmotion` 最大生成 token 数，默认 `256` |
| `--duration-factor <f>` | 时长缩放系数（`> 0.0`），默认 `1.0` |
| `--max-text-tokens-per-segment <n>` | 单段最大文本 token 数，默认 `120` |
| `--interval-silence <ms>` | 段间静音时长（毫秒），默认 `200` |
| `--no-tn` | 关闭文本正则 |
| `--glossary <yaml>` | 可选术语词表 YAML 路径 |
| `--greedy` | 确定性 greedy 单 beam 解码 |
| `--temperature <f>` | 采样温度（`>= 0.0`），默认 `0.8` |
| `--top-p <f>` | Nucleus 采样阈值，范围 `(0.0, 1.0]`，默认 `0.8` |
| `--top-k <n>` | Top-k 采样上限，默认 `30` |
| `--num-beams <n>` | 采样 beam 宽度（`>= 1`），默认 `3` |
| `--repetition-penalty <f>` | 重复惩罚（`> 0.0`），默认 `10.0` |
| `--length-penalty <f>` | Beam search 长度惩罚，默认 `0.0` |
| `--typical-sampling` | 启用 typical sampling |
| `--typical-mass <f>` | Typical sampling 阈值，范围 `(0.0, 1.0]`，默认 `0.9` |
| `--max-mel-tokens <n>` | 单段最大 mel token 数（`>= 1`），默认 `1500` |
| `--seed <n>` | 采样与扩散噪声随机种子 |
| `--diffusion-steps <n>` | CFM Euler 扩散步数（`>= 1`），默认 `25` |
| `--cfg-rate <f>` | CFM classifier-free guidance 系数（`>= 0.0`），默认 `0.7` |
| `--low-vram` | 启用 `>40` 字符按标点自动切分 |
| `--resident` | 常驻显存/内存模式（默认按阶段加载以降低峰值占用） |
| `--stream` | 启用 `infer_stream`，打印 TTFB 与分块日志后写出 `--out` |
| `--quick-streaming-tokens <n>` | 首个 GPT 块提前输出阈值（需配合 `--stream`） |
| `-q, --quiet` | 抑制 stderr 上的非错误进度输出 |
| `--json` | 在 stdout 输出结构化 JSON 摘要 |

### 作为库使用

命令行只是 `index_tts_wgpu` 的一层薄壳。推荐使用 `IndexTtsEngine` 常驻模型并复用
说话人/情绪特征缓存（单次调用也可使用 `pipeline::synthesize`）：

```rust
use index_tts_wgpu::{
    config::Paths,
    engine::{EngineOptions, IndexTtsEngine, InferParams},
};

fn speak(model_dir: &std::path::Path, spk_audio: &str, text: &str) -> anyhow::Result<()> {
    let paths = Paths::discover(Some(model_dir))?;
    let mut engine = IndexTtsEngine::new(
        paths,
        EngineOptions {
            resident: true,
            ..Default::default()
        },
    )?;
    let params = InferParams {
        text: text.to_string(),
        lang: "ZH".to_string(),
        spk_audio_prompt: spk_audio.to_string(),
        output_path: Some("out.wav".to_string()),
        ..Default::default()
    };
    let result = engine.infer(&params)?;
    println!(
        "wrote {:.2}s audio at {} Hz in {:.2}s",
        result.stats.audio_s, result.sample_rate, result.stats.total_s
    );
    Ok(())
}
```

需要边合成边输出音频块时，调用 `engine.infer_stream(&params, |chunk| { ... })`
即可在每段完成后立即收到归一化 `[-1, 1]` f32 PCM。

### 为什么选择 wgpu？

本移植不绑定 CUDA 或任何厂商运行时，而用 **wgpu** 作为 GPU 抽象层，因此同一个
Rust 二进制能跑在 NVIDIA、AMD、Intel、Apple 以及软件适配器上。权重以无损
`f16-packed u32` 存储、默认 `f32` 计算；`shader_f16` 与 `subgroupAdd` /
`subgroupShuffleXor` kernel 按适配器能力在运行时自动启用，零设备 ID 分支。
超大权重矩阵（如 `QwenEmotion` 的 `lm_head` 与 Conformer `embed.out.0`）会自动按
`max_storage_buffer_binding_size` 分片。

与同作者的 [confucius4-tts-wgpu](https://github.com/eclipse005/confucius4-tts-wgpu)、
[ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu)、
[m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) 一样，DX12 被故意编译掉：
`wgpu 30` 默认的 `dx12` 后端会拉 `windows = 0.62`，在锁 `windows = 0.61` 的宿主里与
`gpu-allocator` 冲突。

### 性能参考

以下数据均使用默认可移植的 `cargo build --release`（未开 `target-cpu=native`，
`num_beams=3`，`seed=42`）在 Windows（`Intel Core Ultra 7 265K`，20 线程；
GPU：`NVIDIA P104-100`）上实测：

| 后端 / 模型 | 模式 | `zh_greedy` | `zh_short` | `zh_warm` | `long_chunked` | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| GPU v2.5 (`P104-100`) | 常驻 | RTF 1.665 | RTF 0.691 | RTF 0.680 | RTF 0.589 | 4,193 MiB |
| CPU v2.5（纯 Rust） | 常驻 | RTF 4.111 (42.2 tok/s) | RTF 4.088 | RTF 3.737 | RTF 3.571 | 4,475 MiB |
| CPU v2.5 + `QwenEmotion` | 常驻 | — | RTF 5.177 (4.11s) | — | — | 5,942 MiB |
| CPU v2.5 + `QwenEmotion` | 分阶段 | — | RTF 5.959 (4.11s) | — | — | 4,260 MiB |
| CPU v2.0（纯 Rust） | 常驻 | RTF 4.953 (34.0 tok/s) | RTF 5.621 | RTF 8.736* | RTF 5.385 | 4,923 MiB |

<sub>*单次运行受 20 核大小核调度抖动影响。</sub>

### 项目状态

IndexTTS-2.5 与 IndexTTS-2.0 均已在 **GPU 与纯 Rust CPU 双后端**通过与官方
Python 实现的分阶段黄金对齐测试（`nn_parity` 15/15 双后端、`gpt_parity` 含确定性
`beam=3` 40/40 `first_diff=None`、`s2mel_parity`、`stage_parity`、
`text_parity`，以及 `v2_parity`：12/12 SPM、121/121 `s_ref`、174/174 greedy
`first_diff=None`、`bigvgan_wav rel_l2=2.876e-5` GPU / `3.565e-5` CPU）。

* **GPU + 纯 Rust CPU 双后端**：`--device cpu` 完全不初始化 `wgpu`；`--device auto` 在无可用硬件 GPU 时自动回退到纯 Rust CPU 后端。
* **TN 语言范围**：tokenizer 映射全部 106 个 Whisper 语言代码，但纯 Rust TN 规则目前覆盖 `zh`/`zh/en`/`en/zh`/`zhen`/`yue`、`en`、`es`、`fr`、`pt`、`de`、`cs`、`ar`、`ja` 及 `it`/`ru` 保守规则，其余代码原样透传。
* **CLI `--stream`** 通过 `infer_stream` 打印 TTFB 与分块信息，但写 `--out` 前会在内存汇总 PCM（作为库调用时回调会立即收到每个音频块）。
* **`--seed`** 在本 crate 内可复现，但与 PyTorch RNG 不同。
* 权重只从本地磁盘加载（不含内置模型下载）。

### 相关项目

* [IndexTTS](https://github.com/index-tts/index-tts) —— 官方仓库与参考实现
* [IndexTTS-2.5 权重](https://huggingface.co/IndexTeam/IndexTTS-2.5) · [IndexTTS-2.0 权重](https://huggingface.co/IndexTeam/IndexTTS-2)
* [wgpu](https://github.com/gfx-rs/wgpu)
* [confucius4-tts-wgpu](https://github.com/eclipse005/confucius4-tts-wgpu) —— 同作者的兄弟语音移植，沿用相同的 wgpu 与构建约定
* [ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) —— 同作者的兄弟语音移植，沿用相同的 wgpu 与构建约定
* [m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) —— 同作者的兄弟语音移植，沿用相同的 wgpu 与构建约定

### 许可证

Apache-2.0，见 [LICENSE](LICENSE)。第三方致谢（`spoken-tn` Apache-2.0、
`pokka-core`/MeCab Apache-2.0、`symphonia` MPL-2.0）见 [NOTICE](NOTICE)。

本仓库是**独立的 Rust 推理实现**，用于加载并运行官方发布的 IndexTTS-2.5 与
IndexTTS-2.0 checkpoint —— 不是 IndexTeam / Bilibili 的官方发布物，也与原作者
无关。模型权重权利归各自所有者。
