# LFM3 Core AI (`LFM3-Omni-2B` & `LFM3-VL-2B`, macOS 27+)

Native macOS 27+ Apple Core AI (`.aimodel`) conversion, unified Swift 6.2 runtime (`LFM3Core`, `LFM3Omni`, `LFM3VL`), native Swift CLIs (`lfm3-omni`, `lfm3-vl`), and offline Python build/oracle pipeline (`builder/`) for Liquid AI's **LFM3-Omni-2B** (text + image + video + 16 kHz audio in, text + 24 kHz LiquidCodec speech out) and **LFM3-VL-2B** (vision-language + `<think>` reasoning).

Zero Python runtime dependencies for consumers — links directly against Apple's `CoreAI.framework`, `Metal`, `Accelerate`, `AVFoundation`, and `ImageIO`.

## Pre-Converted Core AI Weights (Hugging Face)

- **LFM3-Omni-2B Core AI (`artifacts/omni/`):** `harshav/LFM3-Omni-2B-CoreAI` (derived from `LiquidAI/LFM3-Omni-2B @ c01718a568e5`)
- **LFM3-VL-2B Core AI (`artifacts/vl/`):** `harshav/LFM3-VL-2B-CoreAI` (derived from `LiquidAI/LFM3-VL-2B @ 23387beda43c`)

## Benchmarks (Apple M4 Max, 64 GB, macOS 27.3 Beta 2)

### LFM3-Omni-2B (5 Core AI Towers + Depth-3 `ComputeStream` Pipeline)

| Variant | Decoder Size | Total (All 5 Towers) | Warm Load | Prefill (1024) | Decode (Depth-3 GPU) | Top-1 | Logits Cos | Hidden Cos | Rewind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpu-int8-all`** *(default)* | 2,253 MB | **3,239 MB** | **1.18 s** | **1,817 tok/s** | **155.1 tok/s** (`6.45 ms/tok`) | 4/4 (100%) | **0.999976** | **0.999789** | 4/4 |
| **`gpu-int4-w13`** *(fast)* | 1,893 MB | **2,879 MB** | **0.90 s** | **1,924 tok/s** | **167.8 tok/s** (`5.96 ms/tok` @ 256+128) | 4/4 (100%) | **0.996696** | 0.973931 | 4/4 |

Shared Omni towers: **Vision (`384×384`)** `58.9 ms` (`cos 0.999987`), **Audio Encoder (`2s` 16 kHz)** `5.8 ms` (`345× RT`, `cos 0.999879`), **MaskGIT Depthformer (`1 pass`)** `2.46 ms` (`cos 1.000000`), **LiquidCodec (`0.96s` 24 kHz)** `3.9 ms` (`246× RT`, **`56.1 dB SNR`**).

End-to-end 5-tower **interleaved TTS -> 24 kHz WAV -> 16 kHz AudioEnc ASR round-trip**: **0.0% WER** (15/15 words exact, `ttft = 0.138 s`, `6.72 s` speech synthesized). Concurrent stress (`lfm3-omni stress --count 100`): **100/100 bit-exact**.

### LFM3-VL-2B (Vision + Depth-3 `ComputeStream` Decoder)

| Variant | Decoder Size | Total (Vision + Decoder) | Warm Load | Prefill (256) | Decode (Depth-3 GPU) | Vision (`384×384`) | Vision Cos | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpu-int8-all`** *(default)* | 2,253 MB | **2,651 MB** | **1.15 s** | **1,770 tok/s** | **145.1 tok/s** (live `<think>`) | **63.3 ms** | **0.999993** | 3/3 (100%) |
| **`gpu-int4-w13`** *(fast)* | 1,893 MB | **2,291 MB** | **1.04 s** | **1,954 tok/s** | **165.8 tok/s** (`6.03 ms/tok`) | **56.7 ms** | **0.999993** | 3/3 (100%) |

## Package Architecture

```text
Sources/
  LFM3Core/   # Shared Core AI runtime: depth-3 ComputeStream + MTLBuffer + 64-TG Metal argmax
              # stateful decoder (`main` S=1 + `prefill` S=64 --pad-tail + 320 KB conv checkpoint),
              # LFM3VisionRunner, raw-RGB VisionPreprocessor, zero-dep ByteLevel BPE Tokenizer,
              # AsyncMutex, LFM3ModelStore + manifest loader
  LFM3Omni/   # LFM3OmniSession (5-tower actor), AudioFrontend (16 kHz Slaney log-mel via Accelerate),
              # LiquidCodecSynth (24 kHz fp32 ISTFT + streaming Hann overlap-add + WAV writer)
  LFM3VL/     # LFM3VLSession (thin <think> streaming wrapper on LFM3Core)
  lfm3-omni/  # CLI: chat, tokcheck, pixcheck, audiocheck, refcheck, latency, stress, models
  lfm3-vl/    # CLI: chat, refcheck, latency, models
builder/      # Offline Python 3.14 Core AI exporter, stateful MLIR lowerings, and fp32 CPU oracle
```

## Build & Run

```bash
swift build -c release
swift test

# LFM3-Omni-2B: interleaved text + 24 kHz speech WAV
.build/release/lfm3-omni chat --bundle artifacts/omni --variant gpu-int8-all \
  --mode interleaved --prompt "Tell me one fun fact about the ocean." --out-wav reply.wav

# LFM3-Omni-2B: transcribe audio WAV
.build/release/lfm3-omni chat --bundle artifacts/omni --variant gpu-int8-all \
  --mode text --audio reply.wav --prompt "Transcribe the spoken audio verbatim."

# LFM3-VL-2B: image VQA with <think> reasoning
.build/release/lfm3-vl chat --bundle artifacts/vl --variant gpu-int4-w13 \
  --image photo.jpg --prompt "Describe what you see."

# Verification gates
.build/release/lfm3-omni tokcheck
.build/release/lfm3-omni audiocheck
.build/release/lfm3-omni refcheck --variant gpu-int8-all
.build/release/lfm3-omni stress --variant gpu-int8-all --count 100
.build/release/lfm3-vl refcheck --variant gpu-int4-w13
```
