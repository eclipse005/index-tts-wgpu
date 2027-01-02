# IndexTTS-2.5 / 2.0 wgpu

**IndexTTS-2.5 and IndexTTS-2.0 zero-shot multilingual TTS in Rust with wgpu + pure safe Rust CPU backend — strictly lossless (no quantization), multi-format audio decoding, emotion control, and pure-Rust text normalization.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/index-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/index-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/index-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/index-tts-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/index-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install)

**English** · [简体中文](README.zh-CN.md)

A native Rust implementation of
[IndexTTS](https://github.com/index-tts/index-tts) supporting both
**IndexTTS-2.5** ([arXiv:2601.03888](https://arxiv.org/abs/2601.03888)) and
**IndexTTS-2.0** ([arXiv:2506.21619](https://arxiv.org/abs/2506.21619)) —
combining Wav2Vec2-BERT, CAMPPlus, semantic codec (2.5 `codec.pth` / 2.0 MaskGCT
`RepCodec`), an autoregressive GPT backbone (with Conformer + Perceiver
conditioning and optional QwenEmotion), a flow-matching S2Mel DiT + WaveNet
decoder, and a BigVGAN 22.05 kHz vocoder — using
[wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run IndexTTS-2.5 and IndexTTS-2.0 **locally and natively** —
no Python, no PyTorch, no ONNX Runtime, no C++ SentencePiece/OpenFST, and no
CUDA toolkit at runtime.

### Features

* 🦀 Pure Rust — one binary, nothing else to install
* 🎮 GPU acceleration through wgpu (Vulkan / Metal / GL / WebGPU), one code path for every vendor with zero device-ID branches
* 🧮 Native pure safe Rust CPU backend (`--device cpu`, automatic fallback on `--device auto` when no hardware GPU is available) — zero `unsafe`, zero arch-specific intrinsics, zero external BLAS crates, multi-core `rayon` tiled `4x8` GEMM/GEMV
* 💎 Strictly lossless — `f16` weights (`f16-packed u32` on GPU, `NR=8` pre-packed / row-major `f16` on CPU) with `f32` compute baseline and capability-gated `shader_f16` / `subgroup` kernels (no int8/W8/FP8 quantization)
* 🖥️ Windows / macOS / Linux
* 🔁 Dual checkpoint support — auto-detects **IndexTTS-2.5** (`tiktoken`, `codec.pth`) and **IndexTTS-2.0** (pure-Rust SentencePiece Unigram `bpe.model`, MaskGCT `RepCodec`, 34-row speaker/speed conditioning, `gpt_layer`)
* 🎭 Full emotion control — reference audio (`--emo-audio` + `--emo-alpha`), 8-dim vector (`--emo-vector`), random matrix sampling (`--use-random`), and text-driven `QwenEmotion` (`--use-emo-text`, `--emo-text`)
* 🎧 Pure-Rust `librosa.load`-equivalent audio decoder via `symphonia` — accepts WAV, FLAC, MP3, OGG/Vorbis, M4A/MP4/AAC/ALAC, AIFF, ADPCM, and MKV/WebM reference clips
* 🌏 Tokenizer supports all 106 Whisper language codes from IndexTTS; pure-Rust text normalization (zero FST/C++) covers `zh`/`zh/en`/`en/zh`/`zhen`/`yue`, `en`, `es`, `fr`, `pt`, `de`, `cs`, `ar`, `ja` (optional `memmap2` MeCab 102 dict with built-in fallback), plus conservative `it`/`ru` unit/percent rules
* 🎙️ Resident engine with LRU speaker/emotion feature caching (plus staged low-VRAM mode), `--low-vram` auto-chunking, streaming callback API (`infer_stream` / `--stream` / `--quick-streaming-tokens`), glossary YAML overrides, and `--json` output
* 🧪 Stage-by-stage golden parity suites (`nn_parity`, `gpt_parity`, `s2mel_parity`, `stage_parity`, `v2_parity`, `text_parity`) and static WGSL validation (`naga`)

### Install

```bash
git clone https://github.com/eclipse005/index-tts-wgpu.git
cd index-tts-wgpu
cargo build --release        # target/release/index-tts
```

Requires a recent stable Rust (edition 2021). A GPU driver exposing Vulkan,
Metal, or GL is optional — if no usable hardware GPU is available, `--device auto`
falls back automatically to the pure-Rust CPU backend (or pass `--device cpu`
directly). Building does **not** need a CUDA toolkit, a Python environment,
ONNX Runtime, OpenFST, SentencePiece C++, or the model weights. (For extra CPU
throughput on the local machine, you can optionally build with
`RUSTFLAGS="-C target-cpu=native" cargo build --release`.)

| Dependency | When |
|---|---|
| `onnxruntime` | Not required. Every stage runs natively in pure Rust + wgpu. |
| `symphonia` | Compiled in (`pcm`, `wav`, `flac`, `mp3`, `ogg`, `vorbis`, `aac`, `isomp4`, `alac`, `aiff`, `adpcm`, `mkv`, `opt-simd`). MPL-2.0; see [NOTICE](NOTICE). |
| `INDEX_TTS_JA_DIC` | Optional. Point to a MeCab 102 dictionary directory (e.g. `unidic_lite/dicdir`) for dictionary-backed Japanese segmentation; otherwise uses the built-in fallback. |

### Model download

Weights are **not** included in this repository. Download the official
checkpoints (rights remain with the original authors):

* **IndexTTS-2.5**: [IndexTeam/IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) (Hugging Face)
* **IndexTTS-2.0**: [IndexTeam/IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2) (Hugging Face) · [ModelScope](https://modelscope.cn/models/IndexTeam/IndexTTS-2)

By default, checkpoint discovery checks `INDEX_TTS_MODEL_DIR`, then
`./checkpoints`, `./checkpoints_25`, and `./checkpoints_2`. You can also pass
`--model-dir <dir>` explicitly.

**IndexTTS-2.5 required files:**

* `config.yaml`, `gpt.pth`, `s2mel.pth`, `codec.pth`
* `multilingual_zh_ja_yue_char_del.tiktoken`, `pinyin.vocab`
* `wav2vec2bert_stats.pt`, `feat1.pt`, `feat2.pt`
* Optional: `qwen0.6bemo4-merge/` (for `--use-emo-text`)

**IndexTTS-2.0 required files:**

* `config.yaml`, `gpt.pth`, `s2mel.pth`, `bpe.model`
* `wav2vec2bert_stats.pt`, `feat1.pt`, `feat2.pt`
* `semantic_codec_model.safetensors` (MaskGCT `RepCodec`, usually under `hf_cache/`)
* Optional: `qwen0.6bemo4-merge/` (for `--use-emo-text`)

**Shared auxiliary files under `hf_cache/`** (2.0 and 2.5 can share one
`hf_cache/` via a symlink or NTFS junction):

* `w2v-bert-2.0/` (`model.safetensors`, `config.json`)
* `campplus_cn_common.bin`
* `bigvgan/` (`bigvgan_generator.pt`, `config.json`)
* `semantic_codec_model.safetensors` (needed by 2.0)

### Quick Start

List all wgpu adapters and capabilities (`*` marks the selected one):

```bash
index-tts devices
```

Preview pure-Rust text normalization and segmentation (zero GPU/model load):

```bash
index-tts normalize --lang DE --text "Treffen um 14:30 Uhr, 20% Rabatt." --json
```

Synthesize speech (works with WAV, MP3, FLAC, OGG, M4A/AAC, etc.):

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

Switch to IndexTTS-2.0 weights simply by pointing `--model-dir` to the 2.0 folder:

```bash
index-tts tts \
  --model-dir ./checkpoints_2 \
  --lang EN \
  --spk-audio ./reference.wav \
  --text "Hello from IndexTTS 2.0 running natively on wgpu." \
  --use-emo-text \
  --out ./out_v2.wav
```

Run the built-in multi-case benchmark (resident mode, prompt caching, warm RTF):

```bash
index-tts bench --model-dir ./checkpoints --spk-audio ./reference.wav --use-qwen-emo --num-beams 3 --seed 42
```

### Options

`tts` subcommand (snake_case aliases such as `--spk_audio`, `--model_dir`,
`--emo_audio`, `--num_beams` are also accepted):

| Option | Description |
|---|---|
| `--text <str>` | Input text (required) |
| `--spk-audio <path>` | Reference speaker audio (WAV/MP3/FLAC/OGG/M4A/AAC/ALAC/AIFF/MKV; alias `--voice`, required) |
| `-o, --out <wav>` | Output WAV path (22050 Hz, 16-bit PCM), default `output.wav` |
| `--lang <code>` | Language code (106 IndexTTS codes; regional tags like `zh-CN`, `en-GB`, `pt-BR` mapped), default `ZH` |
| `--model-dir <dir>` | Checkpoint directory (defaults to `INDEX_TTS_MODEL_DIR` / `./checkpoints` / `./checkpoints_25` / `./checkpoints_2`) |
| `--device <sel>` | Backend selector (`auto`, `discrete`, `integrated`, `cpu`, `wgpu-cpu`, `vulkan:N`, `metal:N`, `gl:N`, `#N`, `N`, or substring). `auto` falls back to the pure-Rust CPU backend when no usable hardware GPU is available |
| `--emo-audio <path>` | Optional emotion reference audio |
| `--emo-alpha <f>` | Emotion blend weight in `0.0..=1.0`, default `1.0` |
| `--emo-vector <8 floats>` | Comma-separated 8-dim emotion vector (`happy,angry,sad,afraid,disgusted,melancholic,surprised,calm`) |
| `--use-random` | Pick random emotion matrix entries instead of cosine similarity match |
| `--use-emo-text` | Infer emotion vector from text via `QwenEmotion` |
| `--emo-text <str>` | Prompt for `QwenEmotion` when `--use-emo-text` is set (defaults to `--text`) |
| `--qwen-max-new-tokens <n>` | Token budget for `QwenEmotion`, default `256` |
| `--duration-factor <f>` | Duration scaling factor (`> 0.0`), default `1.0` |
| `--max-text-tokens-per-segment <n>` | Max text tokens per segment, default `120` |
| `--interval-silence <ms>` | Inter-segment silence in milliseconds, default `200` |
| `--no-tn` | Disable text normalization |
| `--glossary <yaml>` | Optional glossary YAML path |
| `--greedy` | Deterministic greedy single-beam decoding |
| `--temperature <f>` | Sampling temperature (`>= 0.0`), default `0.8` |
| `--top-p <f>` | Nucleus sampling threshold in `(0.0, 1.0]`, default `0.8` |
| `--top-k <n>` | Top-k sampling limit, default `30` |
| `--num-beams <n>` | Beam width for beam-sample decoding (`>= 1`), default `3` |
| `--repetition-penalty <f>` | Repetition penalty (`> 0.0`), default `10.0` |
| `--length-penalty <f>` | Beam search length penalty, default `0.0` |
| `--typical-sampling` | Enable typical sampling warper |
| `--typical-mass <f>` | Typical sampling mass in `(0.0, 1.0]`, default `0.9` |
| `--max-mel-tokens <n>` | Max generated mel tokens per segment (`>= 1`), default `1500` |
| `--seed <n>` | Random seed for sampling and diffusion noise |
| `--diffusion-steps <n>` | CFM Euler diffusion steps (`>= 1`), default `25` |
| `--cfg-rate <f>` | CFM classifier-free guidance rate (`>= 0.0`), default `0.7` |
| `--low-vram` | Enable automatic `>40`-char punctuation chunking |
| `--resident` | Keep models resident in VRAM/RAM (default is staged low-memory loading) |
| `--stream` | Run `infer_stream`, logging TTFB and chunk count before writing `--out` |
| `--quick-streaming-tokens <n>` | Emit an early first chunk once this many GPT tokens are generated (requires `--stream`) |
| `-q, --quiet` | Suppress non-error progress output on stderr |
| `--json` | Print structured JSON summary to stdout |

### Library

The CLI is a thin wrapper over `index_tts_wgpu`. Use `IndexTtsEngine` to keep
models resident and reuse cached speaker/emotion features across requests (or
`pipeline::synthesize` for one-shot calls):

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

Use `engine.infer_stream(&params, |chunk| { ... })` to receive normalized
`[-1, 1]` f32 audio chunks immediately as each segment is synthesized.

### Why wgpu?

Instead of binding to CUDA or a vendor-specific runtime, this port targets
**wgpu** so one Rust binary runs across NVIDIA, AMD, Intel, Apple, and software
adapters. Weights are stored losslessly as `f16-packed u32` with an `f32`
compute baseline; `shader_f16` and `subgroupAdd`/`subgroupShuffleXor` kernels
are selected at runtime from reported adapter capabilities with zero device-ID
branches, and oversized weight matrices (e.g. `QwenEmotion`'s `lm_head` and
Conformer `embed.out.0`) automatically shard below `max_storage_buffer_binding_size`.

DX12 is compiled out on purpose, matching the sibling
[confucius4-tts-wgpu](https://github.com/eclipse005/confucius4-tts-wgpu),
[ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu), and
[m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) ports: `wgpu 30`'s
default `dx12` backend pulls `windows = 0.62`, which conflicts with hosts using
`gpu-allocator` on `windows = 0.61`.

### Benchmarks

Measured with the default portable `cargo build --release` binary (no
`target-cpu=native`, `num_beams=3`, `seed=42`) on Windows (`Intel Core Ultra 7
265K`, 20 threads; GPU: `NVIDIA P104-100`):

| Backend / Model | Mode | `zh_greedy` | `zh_short` | `zh_warm` | `long_chunked` | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| GPU v2.5 (`P104-100`) | resident | RTF 1.665 | RTF 0.691 | RTF 0.680 | RTF 0.589 | 4,193 MiB |
| CPU v2.5 (pure Rust) | resident | RTF 4.111 (42.2 tok/s) | RTF 4.088 | RTF 3.737 | RTF 3.571 | 4,475 MiB |
| CPU v2.5 + `QwenEmotion` | resident | — | RTF 5.177 (4.11s) | — | — | 5,942 MiB |
| CPU v2.5 + `QwenEmotion` | staged | — | RTF 5.959 (4.11s) | — | — | 4,260 MiB |
| CPU v2.0 (pure Rust) | resident | RTF 4.953 (34.0 tok/s) | RTF 5.621 | RTF 8.736* | RTF 5.385 | 4,923 MiB |

<sub>*Single-run hybrid P/E-core scheduling jitter on the 20-core host.</sub>

### Project Status

Both IndexTTS-2.5 and IndexTTS-2.0 pass stage-by-stage golden parity tests
against the official Python implementation on **both GPU and pure-Rust CPU**
(`nn_parity` 15/15 dual-backend, `gpt_parity` incl. deterministic `beam=3` 40/40
`first_diff=None`, `s2mel_parity`, `stage_parity`, `text_parity`, and
`v2_parity` incl. 12/12 SPM, 121/121 `s_ref`, 174/174 greedy codes
`first_diff=None`, `bigvgan_wav rel_l2=2.876e-5` GPU / `3.565e-5` CPU).

* **Dual backend (GPU + pure-Rust CPU)**: `--device cpu` skips `wgpu` entirely; `--device auto` automatically falls back to the pure-Rust CPU backend when no usable hardware GPU is available.
* **TN language scope**: although the tokenizer maps all 106 Whisper language codes, pure-Rust TN rules currently cover `zh`/`zh/en`/`en/zh`/`zhen`/`yue`, `en`, `es`, `fr`, `pt`, `de`, `cs`, `ar`, `ja`, plus conservative `it`/`ru` rules; other codes pass through unchanged.
* **CLI `--stream`** emits TTFB and chunk logs via `infer_stream`, then buffers PCM in memory before writing `--out` (library callers receive chunks immediately).
* **`--seed`** is reproducible within this crate, but uses a different RNG than PyTorch.
* Checkpoints are loaded from local disk only (no built-in model download).

### Related

* [IndexTTS](https://github.com/index-tts/index-tts) — official repository and reference implementation
* [IndexTTS-2.5 weights](https://huggingface.co/IndexTeam/IndexTTS-2.5) · [IndexTTS-2.0 weights](https://huggingface.co/IndexTeam/IndexTTS-2)
* [wgpu](https://github.com/gfx-rs/wgpu)
* [confucius4-tts-wgpu](https://github.com/eclipse005/confucius4-tts-wgpu) — sibling speech port sharing the same wgpu and build conventions
* [ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) — sibling speech port sharing the same wgpu and build conventions
* [m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) — sibling speech port sharing the same wgpu and build conventions

### License

Apache-2.0; see [LICENSE](LICENSE). Third-party attributions (`spoken-tn`
Apache-2.0, `pokka-core`/MeCab Apache-2.0, `symphonia` MPL-2.0) are listed in
[NOTICE](NOTICE).

This repository is an **independent Rust inference implementation** for loading
and running the officially released IndexTTS-2.5 and IndexTTS-2.0 checkpoints —
not an official IndexTeam / Bilibili release, and not affiliated with the
original authors. Model weights remain under the terms of their respective
licenses.
