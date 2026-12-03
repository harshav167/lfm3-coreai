---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM3-Omni-2B
base_model_relation: quantized
library_name: coreai
pipeline_tag: any-to-any
tags:
  - multimodal
  - audio
  - vision
  - speech
  - coreai
  - apple-silicon
  - macos
  - lfm3
  - lfm3-omni
---

# LFM3-Omni-2B — Apple Core AI (macOS 27+)

Standalone macOS 27+ Apple Core AI (`.aimodel`) conversion of [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B) (pinned to revision `c01718a568e53ae936e6b5e1ff5ab2de7df7388b`, LFM Open License v1.0).

Built for the unified Swift 6.2 runtime and CLI ([`harshav167/lfm3-coreai`](https://github.com/harshav167/lfm3-coreai)) — **zero Python runtime dependencies**, direct `CoreAI.framework` depth-3 `ComputeStream` + `MTLBuffer` + parallel 64-threadgroup Metal argmax pipelining, native `Accelerate` 16 kHz Slaney log-mel frontend and 24 kHz LiquidCodec ISTFT overlap-add synthesis, and exact raw-RGB vision preprocessing.

## Shipped Pareto Variants (`manifest.json`)

Every `.aimodel` bundle is exported with `coreai-torch 0.4.4`, `coreai-opt 0.5.0`, `coreai-core 1.0.0`, stripped of debug info, and verified with `coreai doctor` (`0` issues across all 5 towers). Shared modality towers (`shared/`: `vision.aimodel` 397 MB, `audio-enc.aimodel` 244 MB, `depth.aimodel` 175 MB, `codec.aimodel` 75 MB, plus `codebook_embed.f16` 95 MB) are downloaded once and reused across decoder variants.

| Variant | Decoder Precision | Decoder Size | Total (All 5 Towers) | Warm Load | Prefill (1024) | Decode (Depth-3 GPU) | Decoder Top-1 | Logits Cos | Hidden Cos | Rewind |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpu-int8-all`** *(default)* | `int8` block-32 all linears (`gate_proj` & `q/k_norm` `fp32`) | 2,253 MB | **3,239 MB** | **1.18 s** | **1,817 tok/s** | **155.1 tok/s** (`6.45 ms/tok`) | **4/4 (100%)** | **0.999976** | **0.999789** | **4/4** |
| **`gpu-int4-w13`** *(fast)* | `int4` block-32 MLP `w1/w3`, `int8` `w2`/conv/attn/head | 1,893 MB | **2,879 MB** | **0.90 s** | **1,924 tok/s** | **167.8 tok/s** (`5.96 ms/tok` @ 256+128) | **4/4 (100%)** | **0.996696** | 0.973931 | **4/4** |

### Shared Modality Tower Performance & Parity (M4 Max, macOS 27.3 Beta 2)

Measured against the frozen upstream PyTorch `float32` CPU oracle (`LiquidAI/LFM3-Omni-2B @ c01718a568e5`):

| Tower | Asset | Size | Latency (M4 Max GPU) | Oracle Parity |
|---|---|---:|---:|---|
| Vision Encoder (`Lfm3VlVisionModel` + projector) | `shared/vision.aimodel` | 397.3 MB | **58.9 ms** (`384×384`) | `min_cos = 0.999987` (4 aspect ratios) |
| Audio Encoder (17-layer LFM2 + stride-2 Conv2d) | `shared/audio-enc.aimodel` | 243.6 MB | **5.8 ms** (`2.0 s` speech, **345× RT**) | `min_cos = 0.999879`, mel `max_abs = 7.57e-5` |
| MaskGIT Depthformer (3-pass `[4, 4, 4]`, 12 codebooks) | `shared/depth.aimodel` | 175.3 MB | **2.46 ms / pass** (`7.4 ms / frame`) | `min_cos = 1.000000` |
| LiquidCodec Decoder (8-layer LFM3 + `fp32` `Accelerate` ISTFT) | `shared/codec.aimodel` | 74.8 MB | **3.9 ms** (`0.96 s` 24 kHz audio, **246× RT**) | **`56.1 dB` SNR** |

### End-to-End Verification Gates (`gpu-int8-all`)

- **Tokenizer (`lfm3-omni tokcheck`):** `8/8` exact token-ID matches (`0` mismatches) across multilingual, ChatML, and special tokens.
- **Audio Frontend (`lfm3-omni audiocheck`):** `3/3` passed (`worst max_abs = 7.57e-5` vs PyTorch `Lfm3OmniFeatureExtractor`).
- **Interleaved TTS -> 24 kHz WAV -> 16 kHz ASR Round-Trip:** Generated `84` speech frames (`6.72 s` @ 24 kHz, `ttft = 0.138 s`, `stop = audioEOS`) and transcribed back via `audio-enc.aimodel` + `decoder.aimodel` with **0.0% WER (15/15 words verbatim)**.
- **Concurrency (`lfm3-omni stress --count 100`):** `100/100` bit-exact concurrent calls (`0` torn buffers under `AsyncMutex`).
- **Static Lint (`coreai doctor`):** `5/5` `.aimodel` assets pass with `0` issues.

## Quick Start (Swift 6.2, macOS 27+)

```swift
import LFM3Core
import LFM3Omni

let bundleURL = try await LFM3ModelStore.default.downloadVariant(
    repoID: "harshav/LFM3-Omni-2B-CoreAI",
    variantID: "gpu-int8-all"
)
let session = try await LFM3OmniSession(bundleURL: bundleURL, variant: "gpu-int8-all")

// Interleaved text + 24 kHz spoken response
let reply = try await session.respond(
    parts: [.text("Explain how tides work in one short sentence.")],
    mode: .interleaved,
    onText: { print($0, terminator: "") }
)
if let pcm24k = reply.audioSamples24k {
    try LiquidCodecSynth.writeWAV(samples: pcm24k, to: URL(fileURLWithPath: "reply.wav"))
}
```

## Architecture Notes

- **4-input stateful decoder (`main` `S=1` + `prefill` `S=64 --pad-tail`):** Shares 100% of weights between `main` and `prefill` inside a single `decoder.aimodel`. Splices vision/audio/speech embeddings via `(input_ids, position_ids, mm_embeds, mm_mask)` while keeping a 320 KB `convState` checkpoint for instant multi-turn prefix rewind.
- **S=1 fused short-conv:** Replaces 13 grouped `conv2d(groups=2048)` launches on decode with direct elementwise multiply-reduce over the 7-tap kernel (`conv2d: 0` on `main`).
- **Depth-3 `ComputeStream` + `MTLBuffer` pipelining:** All KV cache, conv state, position, logits, and hidden buffers are owned `MTLBuffer`s bound via `AsyncMutableValue` (zero `NDArray` COW copies) with a 2-stage 64-threadgroup Metal argmax shader running directly on the shared `MTLCommandQueue`.

## License

Weights are derived from `LiquidAI/LFM3-Omni-2B` under the **LFM Open License v1.0** (see [`LICENSE`](LICENSE)).
