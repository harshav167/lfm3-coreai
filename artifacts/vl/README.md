---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM3-VL-2B
base_model_relation: quantized
library_name: coreai
pipeline_tag: image-text-to-text
tags:
  - vision-language
  - multimodal
  - coreai
  - apple-silicon
  - macos
  - lfm3
  - lfm3-vl
---

# LFM3-VL-2B — Apple Core AI (macOS 27+)

Standalone macOS 27+ Apple Core AI (`.aimodel`) conversion of [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B) (pinned to revision `23387beda43c60310348e83e25f78f33c3140d3a`, LFM Open License v1.0).

Built for the unified Swift 6.2 runtime and CLI ([`harshav167/lfm3-coreai`](https://github.com/harshav167/lfm3-coreai)) — **zero Python runtime dependencies**, direct `CoreAI.framework` depth-3 `ComputeStream` + `MTLBuffer` + parallel 64-threadgroup Metal argmax pipelining, native `<think>...</think>` reasoning stream separation, and raw-RGB native aspect-ratio vision preprocessing.

## Shipped Pareto Variants (`manifest.json`)

Every `.aimodel` bundle is exported with `coreai-torch 0.4.4`, `coreai-opt 0.5.0`, `coreai-core 1.0.0`, stripped of debug info, and verified with `coreai doctor` (`0` issues across Vision and Decoder). The shared `shared/vision.aimodel` (397.3 MB) is reused across both decoder variants.

| Variant | Decoder Precision | Decoder Size | Total (Vision + Decoder) | Warm Load | Prefill (256) | Decode (Depth-3 GPU) | Vision (`384×384`) | Vision Cos | Decoder Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpu-int8-all`** *(default)* | `int8` block-32 all linears (`gate_proj` & `q/k_norm` `fp32`) | 2,253 MB | **2,651 MB** | **1.15 s** | **1,770 tok/s** | **145.1 tok/s** (live `<think>`) / 130.2 tok/s | **63.3 ms** | **0.999993** | **3/3 (100%)** |
| **`gpu-int4-w13`** *(fast)* | `int4` block-32 MLP `w1/w3`, `int8` `w2`/conv/attn/head | 1,893 MB | **2,291 MB** | **1.04 s** | **1,954 tok/s** | **165.8 tok/s** (`6.03 ms/tok`) | **56.7 ms** | **0.999993** | **3/3 (100%)** |

Measured on **Apple M4 Max (64 GB unified memory, macOS 27.3 Beta 2, Xcode 27.3 Beta 2)** against the frozen upstream PyTorch `float32` CPU oracle (`LiquidAI/LFM3-VL-2B @ 23387beda43c`).

## Quick Start (Swift 6.2, macOS 27+)

```swift
import LFM3Core
import LFM3VL

let bundleURL = try await LFM3ModelStore.default.downloadVariant(
    repoID: "harshav/LFM3-VL-2B-CoreAI",
    variantID: "gpu-int4-w13"
)
let session = try await LFM3VLSession(bundleURL: bundleURL, variant: "gpu-int4-w13")

let image = try LFM3VisionPreprocessor.loadCGImage(at: URL(fileURLWithPath: "photo.jpg"))
let answer = try await session.respond(
    inputs: [.image(image), .text("Describe the scene and read any visible text.")],
    thinking: true,
    onReasoning: { FileHandle.standardError.write(Data($0.utf8)) },
    onReply: { print($0, terminator: "") }
)
```

## License

Weights are derived from `LiquidAI/LFM3-VL-2B` under the **LFM Open License v1.0** (see [`LICENSE`](LICENSE)).
