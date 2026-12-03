"""Unified Core AI exporter & Pareto quantizer for LFM3-Omni-2B and LFM3-VL-2B.

Exports stripped `.aimodel` bundles with:
- `vision.aimodel`: dynamic `(1, H_m, W_m, 4, 1536)` + 2D axial `(cos, sin)` -> `(1, H_m*W_m, 2048)`
- `decoder.aimodel`: dual-function `main` (S=1) + `prefill` (S=64 `--pad-tail`), 4-input multimodal
  `(input_ids, position_ids, mm_embeds, mm_mask)`, states `(keyCache, valueCache, convState)`,
  `emit_hidden=True` for Omni (`logits`, `hidden`) and `False` for VL (`logits`).
- Omni-only:
  - `audio-enc.aimodel`: dynamic `(1, 128, T_mel)` -> `(1, T_tok, 2048)`
  - `depth.aimodel`: static single-pass `(hidden_state [1,2048], codes [1,12], masked [1,12]) -> logits [1,12,2017]`
  - `codec.aimodel`: `main` stateful streaming 1-frame decoder (`keyCache, valueCache, convState`)
    + `batch` dynamic multi-frame decoder -> `(log_mag, angle)`
  - `codebook_embed.f16`: `[12, 2017, 2048]` FP16 binary table for instant Swift lookup
  - `istft_window.f32`: `[1280]` FP32 LiquidCodec synthesis Hann window
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import coreai.runtime as rt
import coreai_opt
import coreai_torch
import numpy as np
import torch
from coreai_torch.debugging.debug_info import strip_debug_info
from safetensors import safe_open

from builder.config import (
    ARTIFACTS_OMNI_DIR,
    ARTIFACTS_VL_DIR,
    OMNI_HF_RELEASE_REPO,
    OMNI_UPSTREAM_REPO,
    OMNI_UPSTREAM_REV,
    VL_HF_RELEASE_REPO,
    VL_UPSTREAM_REPO,
    VL_UPSTREAM_REV,
    find_omni_checkpoint,
    find_vl_checkpoint,
    load_json,
)
from builder.modeling_lfm3 import (
    DECODE_STATE_NAMES,
    EXTERNALIZE_SPECS,
    Lfm3Config,
    Lfm3MultimodalStatefulLM,
    Lfm3VisionEncoder,
    compute_vision_axial_rope_2d,
    load_lfm3_decoder_weights,
    load_lfm3_vision_weights,
)
from builder.modeling_omni_audio import (
    Lfm3OmniAudioEncoder,
    Lfm3OmniDepthPass,
    LiquidCodecCoreAIDecoder,
    load_liquid_codec_decoder_weights,
    load_omni_audio_encoder_weights,
    load_omni_depth_weights,
)
from builder.stateful_ops import (
    KVCache,
    register_stateful_lowerings,
    remove_functionalization,
)


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def asset_sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        return h.hexdigest()
    for p in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(str(p.relative_to(path)).encode())
        with p.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
    return h.hexdigest()


def run_coreai_doctor(aimodel_path: Path) -> dict[str, Any]:
    doc_py = Path(
        "/Users/harsha/Developer/apple-ai/coreai-model-zoo/cli/coreai_doctor.py"
    )
    if not doc_py.exists():
        return {"skipped": True}
    proc = subprocess.run(
        ["python3", str(doc_py), str(aimodel_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    ok = proc.returncode == 0 and "FAIL" not in out and "WARN" not in out
    return {"ok": ok, "returncode": proc.returncode, "output": out[-600:]}


def _save_stripped(prog, out_path: Path) -> None:
    if out_path.exists():
        shutil.rmtree(out_path)
    strip_debug_info(prog)
    prog.save_asset(out_path, rt.AIModelAssetMetadata())


def _apply_decoder_quant(
    mod: Lfm3MultimodalStatefulLM,
    quant_mode: str,
    example_inputs: tuple,
) -> Lfm3MultimodalStatefulLM:
    """Apply `coreai-opt` true weight-only eager quantization matching `export_lfm3_decode_pipelined.py`.

    Modes:
      - `fp16`: no quantization
      - `int8hu`: int8 block-32 symmetric on ALL 24 layers MLP/conv + untied int8 block-32 lm_head (attn fp32)
      - `int4hu`: int4 block-32 symmetric on ALL 24 layers MLP + int8 on conv + untied int8 lm_head (attn fp32)
      - `int4all`: int4 block-32 symmetric on ALL 24 layers MLP + conv + untied int8 lm_head (attn fp16)
    """
    if quant_mode == "fp16":
        return mod

    from coreai_opt.common import ExportBackend
    from coreai_opt.quantization import Quantizer, QuantizerConfig

    # Untie lm_head so eager quantizer does not skip shared weight parameter
    mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())

    def wspec(dtype: str, block: int = 32) -> dict:
        return {
            "op_state_spec": {
                "weight": {
                    "dtype": dtype,
                    "qscheme": "symmetric_with_clipping",
                    "granularity": {
                        "type": "per_block",
                        "block_size": block,
                        "axis": 1,
                    },
                }
            },
            "op_input_spec": None,
            "op_output_spec": None,
        }

    int8_b32 = wspec("int8", 32)
    int4_b32 = wspec("int4", 32)

    name_configs: dict[str, Any] = {
        r".*lm_head$": int8_b32,
        r".*self_attn\.gate_proj$": None,
        r".*norm.*": None,
    }
    if quant_mode in ("int8hu", "int8hu-block32"):
        global_spec = int8_b32
        name_configs[r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)$"] = None
    elif quant_mode == "int8-all":
        # int8 block-32 on ALL linears (MLP + conv + attn q/k/v/o + lm_head); only gate_proj & q/k norms stay fp32!
        global_spec = int8_b32
    elif quant_mode == "int4-w13":
        # int4 block-32 on MLP w1/w3; int8 block-32 on MLP w2, conv, attn q/k/v/o, and lm_head (gate & q/k norms fp32)
        global_spec = int8_b32
        name_configs[r".*feed_forward\.(w1|w3)$"] = int4_b32
    elif quant_mode == "int4-mlp-int8":
        # int4 block-32 on ALL MLP (w1/w2/w3) + int8 on conv + attn q/k/v/o + lm_head
        global_spec = int8_b32
        name_configs[r".*feed_forward\.(w1|w2|w3)$"] = int4_b32
    elif quant_mode == "int4hu":
        global_spec = int4_b32
        name_configs[r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)$"] = None
        name_configs[r".*conv\.(in_proj|out_proj)$"] = int8_b32
    elif quant_mode == "int4hu-fast":
        global_spec = int4_b32
        name_configs[r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)$"] = None
    elif quant_mode == "int4all":
        global_spec = int4_b32
    else:
        raise ValueError(f"Unsupported decoder quant_mode: {quant_mode}")

    qcfg = QuantizerConfig.from_dict(
        {
            "quantization_config": {
                "execution_mode": "eager",
                "global_config": global_spec,
                "module_type_configs": {
                    "builder.modeling_lfm3.RMSNorm": None,
                    "coreai_torch.composite_ops._sdpa.SDPA": None,
                    "coreai_torch.composite_ops._rms_norm.RMSNorm": None,
                    "torch.nn.modules.sparse.Embedding": None,
                    "torch.nn.modules.conv.Conv1d": None,
                },
                "module_name_configs": name_configs,
            }
        }
    )
    q = Quantizer(mod, qcfg)
    prepared = q.prepare(example_inputs=example_inputs)
    target = prepared if prepared is not None else mod
    finalized = q.finalize(target, backend=ExportBackend.CoreAI)
    return (finalized if finalized is not None else target).eval()


def export_vision_aimodel(ckpt_dir: Path, out_path: Path) -> float:
    t0 = time.perf_counter()
    cfg = load_json(ckpt_dir / "config.json")
    mod = Lfm3VisionEncoder(
        cfg["vision_config"],
        cfg["projector_hidden_size"],
        cfg["text_config"]["hidden_size"],
        cfg["projector_layer_norm_eps"],
    ).eval()
    load_lfm3_vision_weights(mod, ckpt_dir, target_dtype=torch.float16)

    hm_dim = torch.export.Dim("h_m", min=2, max=128)
    wm_dim = torch.export.Dim("w_m", min=2, max=128)
    ex_p = torch.randn(1, 8, 8, 4, 1536, dtype=torch.float16)
    ex_c, ex_s = compute_vision_axial_rope_2d(8, 8)
    ex_c, ex_s = ex_c.half(), ex_s.half()

    def export_fn(m):
        with torch.no_grad():
            ep = torch.export.export(
                m,
                (ex_p, ex_c, ex_s),
                dynamic_shapes={
                    "patches": {1: hm_dim, 2: wm_dim},
                    "rope_cos": {1: hm_dim, 2: wm_dim},
                    "rope_sin": {1: hm_dim, 2: wm_dim},
                },
            )
        return ep.run_decompositions(coreai_torch.get_decomp_table())

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv.add_pytorch_module(
        mod,
        export_fn=export_fn,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["patches", "rope_cos", "rope_sin"],
        output_names=["vision_embeds"],
        entrypoint_name="main",
    )
    prog = conv.to_coreai()
    _save_stripped(prog, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[EXPORT] {out_path.name} ({dir_size_mb(out_path):.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return dt


def export_decoder_aimodel(
    ckpt_dir: Path,
    out_path: Path,
    *,
    quant_mode: str = "fp16",
    emit_hidden: bool = True,
    max_context_length: int = 128000,
    prefill_chunk: int = 64,
) -> float:
    """Export dual-function `decoder.aimodel` (`main` S=1 + `prefill` S=64 `--pad-tail`).

    Both functions share the exact same weights inside one `.aimodel` bundle!
    """
    t0 = time.perf_counter()
    cfg = load_json(ckpt_dir / "config.json")
    tcfg = Lfm3Config.from_dict(cfg["text_config"])
    trace_kv_len = 256
    trace_past = 64

    # Build ONE SINGLE shared `model` instance across BOTH `main` (S=1) and `prefill` (S=64 --pad-tail)
    # so weights are 100% deduplicated inside the `.aimodel` bundle.
    fp32_attn = quant_mode in (
        "fp16",
        "int8hu",
        "int8hu-block32",
        "int4hu",
        "int4hu-fast",
    )
    model = Lfm3MultimodalStatefulLM(
        tcfg, emit_hidden=emit_hidden, pad_tail=False, last_token_only=True
    ).eval()
    load_lfm3_decoder_weights(
        model, ckpt_dir, target_dtype=torch.float16, fp32_attn_proj=fp32_attn
    )
    # Always keep attention gate_proj and q_norm/k_norm in fp32 even when q/k/v/o are quantized to int8
    if not fp32_attn:
        for name, sub in model.named_modules():
            if name.endswith(
                (".self_attn.gate_proj", ".self_attn.q_norm", ".self_attn.k_norm")
            ):
                sub.to(torch.float32)

    k_ex = torch.zeros(
        tcfg.num_attention_layers,
        1,
        tcfg.num_key_value_heads,
        trace_kv_len,
        tcfg.head_dim,
        dtype=torch.float16,
    )
    v_ex = torch.zeros_like(k_ex)
    c_ex = torch.zeros(
        tcfg.num_conv_layers,
        1,
        tcfg.hidden_size,
        tcfg.conv_state_width,
        dtype=torch.float16,
    )

    ex_main = (
        torch.randint(1, tcfg.vocab_size, (1, 1), dtype=torch.int32),
        torch.arange(trace_past + 1, dtype=torch.int32).unsqueeze(0),
        torch.zeros(1, 1, tcfg.hidden_size, dtype=torch.float16),
        torch.zeros(1, 1, dtype=torch.int32),
        k_ex.clone(),
        v_ex.clone(),
        c_ex.clone(),
    )
    ex_pf = (
        torch.randint(1, tcfg.vocab_size, (1, prefill_chunk), dtype=torch.int32),
        torch.arange(trace_past + prefill_chunk, dtype=torch.int32).unsqueeze(0),
        torch.zeros(1, prefill_chunk, tcfg.hidden_size, dtype=torch.float16),
        torch.zeros(1, prefill_chunk, dtype=torch.int32),
        k_ex.clone(),
        v_ex.clone(),
        c_ex.clone(),
    )

    if quant_mode != "fp16":
        print(
            f"  [QUANT] Applying weight-only {quant_mode} (fp32_attn={fp32_attn}) once to shared LFM3 decoder...",
            flush=True,
        )
        model = _apply_decoder_quant(model, quant_mode, ex_main)

    # Export `main` (S=1) and `prefill` (S=64 --pad-tail) over the EXACT SAME `model` instance!
    seq_pos_m = torch.export.Dim("seq_pos_m", min=2, max=max_context_length - 1)
    k_seq_m = torch.export.Dim("k_seq_m", min=trace_kv_len, max=max_context_length)
    v_seq_m = torch.export.Dim("v_seq_m", min=trace_kv_len, max=max_context_length)

    def export_main(m):
        m.pad_tail = False
        m.model.set_explicit_mask(False)
        with torch.no_grad():
            ep = torch.export.export(
                m,
                ex_main,
                dynamic_shapes={
                    "input_ids": None,
                    "position_ids": {1: seq_pos_m},
                    "mm_embeds": None,
                    "mm_mask": None,
                    "k_cache": {KVCache.SEQ_DIM: k_seq_m},
                    "v_cache": {KVCache.SEQ_DIM: v_seq_m},
                    "conv_state": None,
                },
            )
        ep = ep.run_decompositions(coreai_torch.get_decomp_table())
        remove_functionalization(ep)
        return ep

    seq_pos_p = torch.export.Dim(
        "seq_pos_p", min=prefill_chunk, max=max_context_length - 1
    )
    k_seq_p = torch.export.Dim("k_seq_p", min=trace_kv_len, max=max_context_length)
    v_seq_p = torch.export.Dim("v_seq_p", min=trace_kv_len, max=max_context_length)

    def export_pf(m):
        m.pad_tail = True
        m.model.set_explicit_mask(True)
        with torch.no_grad():
            ep = torch.export.export(
                m,
                ex_pf,
                dynamic_shapes={
                    "input_ids": None,
                    "position_ids": {1: seq_pos_p},
                    "mm_embeds": None,
                    "mm_mask": None,
                    "k_cache": {KVCache.SEQ_DIM: k_seq_p},
                    "v_cache": {KVCache.SEQ_DIM: v_seq_p},
                    "conv_state": None,
                },
            )
        ep = ep.run_decompositions(coreai_torch.get_decomp_table())
        remove_functionalization(ep)
        return ep

    out_names = ["logits", "hidden"] if emit_hidden else ["logits"]
    in_names = ["input_ids", "position_ids", "mm_embeds", "mm_mask"]

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    register_stateful_lowerings(conv)
    conv.add_pytorch_module(
        model,
        export_fn=export_main,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=in_names,
        output_names=out_names,
        state_names=list(DECODE_STATE_NAMES),
        entrypoint_name="main",
    )
    conv.add_pytorch_module(
        model,
        export_fn=export_pf,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=in_names,
        output_names=out_names,
        state_names=list(DECODE_STATE_NAMES),
        entrypoint_name="prefill",
    )
    prog = conv.to_coreai()
    _save_stripped(prog, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[EXPORT] {out_path.name} ({quant_mode}, {dir_size_mb(out_path):.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return dt


def export_omni_audio_enc_aimodel(ckpt_dir: Path, out_path: Path) -> float:
    t0 = time.perf_counter()
    cfg = load_json(ckpt_dir / "config.json")
    mod = Lfm3OmniAudioEncoder(
        cfg["audio_encoder_config"], cfg["text_config"]["hidden_size"]
    ).eval()
    load_omni_audio_encoder_weights(
        mod, ckpt_dir, target_dtype=torch.float16, fp32_attn_proj=True
    )

    t_tok = torch.export.Dim(
        "t_tok", min=2, max=1500
    )  # up to 120s @ 12.5 Hz audio tokens
    ex_feat = torch.randn(1, 128, 320, dtype=torch.float16)

    def export_fn(m):
        with torch.no_grad():
            ep = torch.export.export(
                m,
                (ex_feat,),
                dynamic_shapes={"input_features": {2: 8 * t_tok}},
            )
        return ep.run_decompositions(coreai_torch.get_decomp_table())

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv.add_pytorch_module(
        mod,
        export_fn=export_fn,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["input_features"],
        output_names=["audio_embeds"],
        entrypoint_name="main",
    )
    prog = conv.to_coreai()
    _save_stripped(prog, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[EXPORT] {out_path.name} ({dir_size_mb(out_path):.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return dt


def export_omni_depth_aimodel(ckpt_dir: Path, out_path: Path) -> float:
    t0 = time.perf_counter()
    cfg = load_json(ckpt_dir / "config.json")
    mod = Lfm3OmniDepthPass(cfg).eval()
    load_omni_depth_weights(
        mod, ckpt_dir, target_dtype=torch.float16, fp32_attn_proj=True
    )

    ex_h = torch.randn(1, 2048, dtype=torch.float16)
    ex_c = torch.zeros(1, 12, dtype=torch.int32)
    ex_m = torch.ones(1, 12, dtype=torch.int32)

    def export_fn(m):
        with torch.no_grad():
            ep = torch.export.export(m, (ex_h, ex_c, ex_m))
        return ep.run_decompositions(coreai_torch.get_decomp_table())

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv.add_pytorch_module(
        mod,
        export_fn=export_fn,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["hidden_state", "codes", "masked"],
        output_names=["logits"],
        entrypoint_name="main",
    )
    prog = conv.to_coreai()
    _save_stripped(prog, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[EXPORT] {out_path.name} ({dir_size_mb(out_path):.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return dt


def export_omni_codec_aimodel(ckpt_dir: Path, out_path: Path) -> float:
    """Export LiquidCodec neural decoder with BOTH `main` (stateful 1-frame streaming) and `batch` (dynamic frames)."""
    t0 = time.perf_counter()
    codec_cfg = load_json(ckpt_dir / "audio_tokenizer" / "config.json")

    # 1. Stateful 1-frame streaming decoder (`main`: 1 codec frame = 6 STFT steps = 80ms @ 24kHz)
    st_mod = LiquidCodecCoreAIDecoder(codec_cfg, stateful=True).eval()
    load_liquid_codec_decoder_weights(
        st_mod, ckpt_dir, target_dtype=torch.float16, fp32_attn_proj=True
    )
    st_mod.lfm.set_explicit_mask(True)

    trace_kv = 256
    ex_st = (
        torch.zeros(1, 12, 1, dtype=torch.int32),
        torch.arange(60 + 6, dtype=torch.int32).unsqueeze(0),
        torch.zeros(3, 1, 2, trace_kv, 64, dtype=torch.float16),
        torch.zeros(3, 1, 2, trace_kv, 64, dtype=torch.float16),
        torch.zeros(5, 1, 512, 6, dtype=torch.float16),
    )
    seq_pos_c = torch.export.Dim("seq_pos_c", min=6, max=60000)
    k_seq_c = torch.export.Dim("k_seq_c", min=trace_kv, max=60000)
    v_seq_c = torch.export.Dim("v_seq_c", min=trace_kv, max=60000)

    def export_st(m):
        with torch.no_grad():
            ep = torch.export.export(
                m,
                ex_st,
                dynamic_shapes={
                    "audio_codes": None,
                    "position_ids": {1: seq_pos_c},
                    "k_cache": {KVCache.SEQ_DIM: k_seq_c},
                    "v_cache": {KVCache.SEQ_DIM: v_seq_c},
                    "conv_state": None,
                },
            )
        ep = ep.run_decompositions(coreai_torch.get_decomp_table())
        remove_functionalization(ep)
        return ep

    # 2. Stateless batch decoder (`batch`: dynamic T_frames >= 2)
    bt_mod = LiquidCodecCoreAIDecoder(codec_cfg, stateful=False).eval()
    load_liquid_codec_decoder_weights(
        bt_mod, ckpt_dir, target_dtype=torch.float16, fp32_attn_proj=True
    )
    t_fr = torch.export.Dim("t_frames", min=2, max=4096)
    ex_bt = (torch.zeros(1, 12, 8, dtype=torch.int32),)

    def export_bt(m):
        with torch.no_grad():
            ep = torch.export.export(
                m,
                ex_bt,
                dynamic_shapes={"audio_codes": {2: t_fr}},
            )
        return ep.run_decompositions(coreai_torch.get_decomp_table())

    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    register_stateful_lowerings(conv)
    conv.add_pytorch_module(
        st_mod,
        export_fn=export_st,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["audio_codes", "position_ids"],
        output_names=["log_mag", "angle"],
        state_names=list(DECODE_STATE_NAMES),
        entrypoint_name="main",
    )
    conv.add_pytorch_module(
        bt_mod,
        export_fn=export_bt,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["audio_codes"],
        output_names=["log_mag", "angle"],
        entrypoint_name="batch",
    )
    prog = conv.to_coreai()
    _save_stripped(prog, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[EXPORT] {out_path.name} ({dir_size_mb(out_path):.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return dt


def export_omni_host_tables(ckpt_dir: Path, out_root: Path) -> None:
    """Export lightweight host binary tables (`codebook_embed.f16`, `istft_window.f32`, `tokenizer.json`, `chat_template.jinja`, `LICENSE`)."""
    out_root.mkdir(parents=True, exist_ok=True)
    with safe_open(
        str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        cb = (
            f.get_tensor("model.codebook_embedding.weight")
            .to(torch.float16)
            .contiguous()
            .numpy()
        )
        (out_root / "codebook_embed.f16").write_bytes(cb.tobytes())
    with safe_open(
        str(ckpt_dir / "audio_tokenizer" / "model.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:
        win = (
            f.get_tensor("decoder.istft.window").to(torch.float32).contiguous().numpy()
        )
        (out_root / "istft_window.f32").write_bytes(win.tobytes())
    for fname in ("tokenizer.json", "chat_template.jinja", "LICENSE"):
        src = ckpt_dir / fname
        if src.exists():
            shutil.copy2(src.resolve(), out_root / fname)
    print(
        f"[TABLES] Wrote codebook_embed.f16 ({cb.nbytes / 1e6:.1f} MB), istft_window.f32, tokenizer, template, LICENSE",
        flush=True,
    )
