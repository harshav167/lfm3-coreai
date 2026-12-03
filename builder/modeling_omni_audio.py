"""Core AI PyTorch modules for LFM3-Omni-2B's three audio & speech towers:

1. `Lfm3OmniAudioEncoder`: 3x stride-2 Conv2d downsampler + 17-layer causal sliding-32 `lfm2` + projector -> 2048-d
2. `Lfm3OmniDepthPass`: single-pass static `(1, 12, 1024)` bidirectional 3-layer LFM3 MaskGIT depthformer -> `(1, 12, 2017)`
3. `LiquidCodecCoreAIDecoder`: FSQ dequant (`[8,7,6,6]`) + 6x upsample + 8-layer causal sliding-30 LFM3 -> `(log_mag, angle)`
   (feeds Swift Accelerate fp32 `vDSP` IRFFT(1280) + Hann overlap-add at 24 kHz).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch.composite_ops._sdpa import SDPA as CompositeSDPA
from safetensors import safe_open

from builder.modeling_lfm3 import (
    Lfm3Backbone,
    Lfm3Config,
    Lfm3ShortConv,
    RMSNorm,
    SwiGLUMLP,
    apply_rope_fp32,
)
from builder.stateful_ops import KVCache, mutable_slice_update


# ---------------------------------------------------------------------------
# 1. Audio Encoder (Conv2d stride-8 downsampler + 17-layer causal LFM2 + projector)
# ---------------------------------------------------------------------------


class Lfm2AudioAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 8,
        num_kv_heads: int = 4,
        eps: float = 1e-5,
        sliding_window: int = 32,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads  # 96
        self.sliding_window = sliding_window
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=eps)
        self.sdpa = CompositeSDPA(
            scale=self.head_dim**-0.5, is_causal=False, window_size=0
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        H, HKV, D = self.num_heads, self.num_kv_heads, self.head_dim
        xp = x.to(self.q_proj.weight.dtype)
        q = self.q_layernorm(self.q_proj(xp).view(b, s, H, D)).transpose(1, 2)
        k = self.k_layernorm(self.k_proj(xp).view(b, s, HKV, D)).transpose(1, 2)
        v = self.v_proj(xp).to(x.dtype).view(b, s, HKV, D).transpose(1, 2)
        q, k = apply_rope_fp32(q, k, cos, sin)
        q, k = q.to(x.dtype), k.to(x.dtype)
        out = self.sdpa(q, k, v, attn_mask)
        return self.out_proj(
            out.transpose(1, 2).reshape(b, s, H * D).to(self.out_proj.weight.dtype)
        ).to(x.dtype)


class Lfm2AudioLayer(nn.Module):
    def __init__(
        self,
        is_attn: bool,
        hidden_size: int = 768,
        intermediate_size: int = 1792,
        eps: float = 1e-5,
        sliding_window: int = 32,
    ):
        super().__init__()
        self.is_attn = is_attn
        self.operator_norm = RMSNorm(hidden_size, eps=eps)
        self.ffn_norm = RMSNorm(hidden_size, eps=eps)
        if is_attn:
            self.self_attn = Lfm2AudioAttention(
                hidden_size, 8, 4, eps=eps, sliding_window=sliding_window
            )
        else:
            self.conv = Lfm3ShortConv(hidden_size, kernel_size=3, bias=False)
        self.feed_forward = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.is_attn:
            r = self.self_attn(self.operator_norm(x), cos, sin, attn_mask)
        else:
            r = self.conv(self.operator_norm(x))
        x = x + r
        return x + self.feed_forward(self.ffn_norm(x))


class Lfm3OmniAudioEncoder(nn.Module):
    """Offline dynamic Audio Encoder + Projector (`(1, 128, T_mel)` -> `(1, ceil(T_mel/8), 2048)`).

    Note: Caller zero-pads tail mel frames past valid length before passing to the graph
    (exact match to `mask_padding` when `T_mel` is exact valid mel length for batch size 1!).
    """

    def __init__(self, audio_cfg: dict, text_hidden_size: int = 2048) -> None:
        super().__init__()
        ch = audio_cfg["conv_channels"]  # 256
        mel = audio_cfg["num_mel_bins"]  # 128
        hidden = audio_cfg["hidden_size"]  # 768
        self.sliding_window = audio_cfg["sliding_window"]  # 32
        tcfg = audio_cfg["text_config"]
        # Verified from safetensors: block_auto_adjust_ff_dim=True -> 1792
        inter = 1792
        eps = tcfg["norm_eps"]
        theta = float(tcfg["rope_parameters"]["rope_theta"])
        head_dim = hidden // tcfg["num_attention_heads"]  # 96

        # Stride-8 downsampler
        conv = dict(kernel_size=3, stride=2, padding=1)
        self.conv_in = nn.Conv2d(1, ch, **conv)
        self.conv_mid = nn.Conv2d(ch, ch, groups=ch, **conv)
        self.lin_mid = nn.Conv2d(ch, ch, kernel_size=1)
        self.conv_end = nn.Conv2d(ch, ch, groups=ch, **conv)
        self.lin_end = nn.Conv2d(ch, ch, kernel_size=1)
        self.lin_out = nn.Conv1d(mel * ch // 8, hidden, kernel_size=1)

        # 17-layer LFM2 stack
        self.layers = nn.ModuleList(
            [
                Lfm2AudioLayer(
                    t == "full_attention", hidden, inter, eps, self.sliding_window
                )
                for t in tcfg["layer_types"]
            ]
        )
        self.embedding_norm = RMSNorm(hidden, eps=eps)
        # Plain fp32 CPU attribute
        self.inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

        # Audio projector
        self.proj_layer_norm = nn.LayerNorm(hidden)
        self.proj_linear_1 = nn.Linear(hidden, text_hidden_size)
        self.proj_linear_2 = nn.Linear(text_hidden_size, text_hidden_size)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        # input_features: [1, 128, T_mel] (exact unpadded mel frames for B=1)
        h = F.silu(self.conv_in(input_features.unsqueeze(1)))
        h = F.silu(self.lin_mid(self.conv_mid(h)))
        h = F.silu(self.lin_end(self.conv_end(h)))
        x = self.lin_out(h.flatten(1, 2)).transpose(1, 2)  # [1, T_tok, 768]

        s = x.shape[1]
        torch._check(s >= 2)
        pos = torch.arange(s, dtype=torch.float32, device=x.device)[None, :, None]
        freqs = pos * self.inv_freq.to(x.device)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos(), emb.sin()

        idx = torch.arange(s, device=x.device)
        diff = idx[:, None] - idx[None, :]
        mask = (diff >= 0) & (diff < self.sliding_window)

        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        x = self.embedding_norm(x)

        p = self.proj_linear_1(self.proj_layer_norm(x))
        p = 0.5 * p * (1.0 + torch.erf(p * math.sqrt(0.5)))
        return self.proj_linear_2(p)


_AUDIO_ATTN_FP32_RE = re.compile(
    r"\.self_attn\.(q_proj|k_proj|v_proj|out_proj|q_layernorm|k_layernorm)\.weight$"
)


def load_omni_audio_encoder_weights(
    mod: Lfm3OmniAudioEncoder,
    ckpt_dir: Path,
    target_dtype: torch.dtype = torch.float16,
    fp32_attn_proj: bool = True,
) -> None:
    mod.to(target_dtype)
    if fp32_attn_proj:
        for name, submod in mod.named_modules():
            if name.endswith(
                (
                    ".self_attn.q_proj",
                    ".self_attn.k_proj",
                    ".self_attn.v_proj",
                    ".self_attn.out_proj",
                    ".self_attn.q_layernorm",
                    ".self_attn.k_layernorm",
                )
            ):
                submod.to(torch.float32)
    sd: dict[str, torch.Tensor] = {}
    with safe_open(
        str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        for k in f.keys():
            if k.startswith("model.audio_encoder.downsample."):
                sub = k[len("model.audio_encoder.downsample.") :]
                sd[sub] = f.get_tensor(k).to(target_dtype)
            elif k.startswith("model.audio_encoder.lfm."):
                sub = k[len("model.audio_encoder.lfm.") :]
                dt = (
                    torch.float32
                    if (fp32_attn_proj and _AUDIO_ATTN_FP32_RE.search(sub))
                    else target_dtype
                )
                sd[sub] = f.get_tensor(k).to(dt)
            elif k.startswith("model.audio_projector."):
                sub = "proj_" + k[len("model.audio_projector.") :]
                sd[sub] = f.get_tensor(k).to(target_dtype)
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (
        f"AudioEnc weight mismatch: missing={missing}, unexpected={unexpected}"
    )


# ---------------------------------------------------------------------------
# 2. Single-pass MaskGIT Speech Depth Decoder (`depth.aimodel`)
# ---------------------------------------------------------------------------


class OmniFP32RMSNorm(nn.Module):
    """Exact `Lfm3OmniRMSNorm`: scales in fp32 and rounds once (upstream comment line 207)."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        v = xf.pow(2).mean(-1, keepdim=True)
        return ((xf * torch.rsqrt(v + self.eps)) * self.weight.float()).to(x.dtype)


class Lfm3OmniDepthPass(nn.Module):
    """Single static pass of the 3-layer bidirectional LFM3 MaskGIT depth decoder.

    Inputs:
      - `hidden_state`: `[1, 2048]` (main LM last hidden state)
      - `codes`: int32 `[1, 12]` (known codes; ignored where `masked == 1`)
      - `masked`: int32 `[1, 12]` (`1` = masked slot, `0` = revealed codebook)
    Output:
      - `logits`: `[1, 12, 2017]`
    """

    def __init__(self, full_cfg: dict) -> None:
        super().__init__()
        dcfg = Lfm3Config.from_dict(full_cfg["depth_config"])
        self.num_codebooks = full_cfg["num_codebooks"]  # 12
        self.codebook_size = full_cfg["codebook_size"]  # 2017
        self.hidden_size = dcfg.hidden_size  # 1024
        self.depth_linear = nn.Linear(
            full_cfg["text_config"]["hidden_size"],
            self.num_codebooks * self.hidden_size,
        )
        self.mask_embedding = nn.Parameter(torch.zeros(self.hidden_size))
        self.model = Lfm3Backbone(dcfg, with_embed=False, is_causal=False)
        self.codebook_tables = nn.ParameterList(
            [
                nn.Parameter(torch.empty(self.codebook_size, self.hidden_size))
                for _ in range(self.num_codebooks)
            ]
        )
        self.codebook_norms = nn.ModuleList(
            [
                OmniFP32RMSNorm(self.hidden_size, eps=dcfg.norm_eps)
                for _ in range(self.num_codebooks)
            ]
        )

    def forward(
        self, hidden_state: torch.Tensor, codes: torch.Tensor, masked: torch.Tensor
    ) -> torch.Tensor:
        # hidden_state: [1, 2048], codes: [1, 12], masked: [1, 12]
        depth_in = self.depth_linear(hidden_state).view(
            1, self.num_codebooks, self.hidden_size
        )
        embs = [
            F.embedding(codes[:, i], self.codebook_tables[i])
            for i in range(self.num_codebooks)
        ]
        code_embeds = torch.stack(embs, dim=1)  # [1, 12, 1024]
        is_masked = (masked != 0).unsqueeze(-1)
        x = depth_in + torch.where(
            is_masked, self.mask_embedding.to(code_embeds.dtype), code_embeds
        )

        pos = torch.arange(
            self.num_codebooks, dtype=torch.int32, device=x.device
        ).unsqueeze(0)
        rope = self.model.rope_cos_sin(pos)
        cos, sin = rope["full_attention"]
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        out = self.model.embedding_norm(x)  # [1, 12, 1024]

        logits_list = [
            F.linear(self.codebook_norms[i](out[:, i, :]), self.codebook_tables[i])
            for i in range(self.num_codebooks)
        ]
        return torch.stack(logits_list, dim=1)  # [1, 12, 2017]


_DEPTH_ATTN_FP32_RE = re.compile(
    r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj|q_norm|k_norm)\.weight$"
)


def load_omni_depth_weights(
    mod: Lfm3OmniDepthPass,
    ckpt_dir: Path,
    target_dtype: torch.dtype = torch.float16,
    fp32_attn_proj: bool = True,
) -> None:
    mod.to(target_dtype)
    for norm in mod.codebook_norms:
        norm.to(torch.float32)
    if fp32_attn_proj:
        for name, submod in mod.named_modules():
            if name.endswith(
                (
                    ".self_attn.q_proj",
                    ".self_attn.k_proj",
                    ".self_attn.v_proj",
                    ".self_attn.o_proj",
                    ".self_attn.gate_proj",
                    ".self_attn.q_norm",
                    ".self_attn.k_norm",
                )
            ):
                submod.to(torch.float32)
    sd: dict[str, torch.Tensor] = {}
    prefix = "model.depth_decoder."
    with safe_open(
        str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        for k in f.keys():
            if not k.startswith(prefix):
                continue
            sub = k[len(prefix) :]
            t = f.get_tensor(k)
            if sub.startswith("depth_embeddings."):
                parts = sub.split(".")
                idx = parts[1]
                kind = parts[2]
                if kind == "embedding":
                    sd[f"codebook_tables.{idx}"] = t.to(target_dtype)
                elif kind == "embedding_norm":
                    sd[f"codebook_norms.{idx}.weight"] = t.to(torch.float32)
            elif sub.startswith("model."):
                dt = (
                    torch.float32
                    if (fp32_attn_proj and _DEPTH_ATTN_FP32_RE.search(sub))
                    else target_dtype
                )
                sd[sub] = t.to(dt)
            else:
                sd[sub] = t.to(target_dtype)
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (
        f"Depth weight mismatch: missing={missing}, unexpected={unexpected}"
    )


# ---------------------------------------------------------------------------
# 3. 24 kHz LiquidCodec Core AI Decoder (`codec.aimodel`) -> (log_mag, angle)
# ---------------------------------------------------------------------------


def make_liquid_codec_lfm_config(codec_cfg: dict) -> Lfm3Config:
    sliding_window = int(codec_cfg.get("decoder_window", 30))
    return Lfm3Config(
        hidden_size=int(codec_cfg.get("encoder_dim", 512)),
        num_hidden_layers=8,
        vocab_size=1,
        intermediate_size=2304,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        norm_eps=1e-5,
        conv_L_cache=7,
        conv_bias=False,
        sliding_window=sliding_window,
        use_sandwich_norm=True,
        tie_word_embeddings=False,
        max_position_embeddings=131072,
        layer_types=[
            "sliding_attention" if i in (2, 4, 6) else "conv" for i in range(8)
        ],
        rope_parameters={
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 1_000_000.0,
                "partial_rotary_factor": 1.0,
            }
        },
    )


class LiquidCodecCoreAIDecoder(nn.Module):
    """Stateful & batchable LiquidCodec neural decoder (codes -> STFT `log_mag, angle`).

    Batch mode (`stateful=False`): `audio_codes [1, 12, T_frames]` -> `log_mag [1, 641, T_frames*6]`, `angle [1, 641, T_frames*6]`
    Stateful streaming mode (`stateful=True`): decodes `T_frames` (e.g. 1 or 4 frames = 6 or 24 STFT steps)
    carrying `keyCache [3, 1, 2, L, 64]`, `valueCache [3, 1, 2, L, 64]`, `convState [5, 1, 512, 6]` so
    real-time streaming audio matches batch decode bit-for-bit!
    """

    def __init__(self, codec_cfg: dict, stateful: bool = False) -> None:
        super().__init__()
        self.stateful = stateful
        self.frame_stack = int(codec_cfg.get("stft_frame_stack", 6))
        self.n_q = int(codec_cfg.get("n_q", 12))
        levels = list(codec_cfg.get("fsq_levels", [8, 7, 6, 6]))
        self.levels = torch.tensor(levels, dtype=torch.int32)
        self.basis = torch.tensor(
            [math.prod(levels[:i]) for i in range(len(levels))], dtype=torch.int32
        )
        self.half_width = self.levels // 2

        eff_dim = len(levels) * self.n_q  # 48
        q_dim = int(codec_cfg.get("quantizer_dim", 256))
        enc_dim = int(codec_cfg.get("encoder_dim", 512))
        n_fft = int(codec_cfg.get("stft_n_fft", 1280))

        self.project_out = nn.Linear(eff_dim, q_dim)
        self.from_quantizer = nn.Linear(q_dim, enc_dim)
        self.lfm_cfg = make_liquid_codec_lfm_config(codec_cfg)
        self.lfm = Lfm3Backbone(self.lfm_cfg, with_embed=False, is_causal=True)
        self.lin = nn.Linear(enc_dim, 2 * (n_fft // 2 + 1))  # 1282 = 2 * 641

    def _fsq_embed(self, audio_codes: torch.Tensor) -> torch.Tensor:
        # audio_codes: int32 [1, 12, T]
        idx = audio_codes.transpose(1, 2).unsqueeze(-1)  # [1, T, 12, 1]
        basis = self.basis.to(idx.device)
        levels = self.levels.to(idx.device)
        hw = self.half_width.to(idx.device)
        # Integer floor-div & mod without torch.remainder (Core AI safe)
        q = idx // basis
        mod = q - (q // levels) * levels
        latents = (mod.float() - hw.float()) / hw.float()  # [1, T, 12, 4]
        latents = latents.reshape(idx.shape[0], idx.shape[1], -1).to(
            self.project_out.weight.dtype
        )
        embeds = self.from_quantizer(self.project_out(latents)).to(
            self.lfm.embedding_norm.weight.dtype
        )  # [1, T, 512]
        # Nearest-exact 6x temporal upsample: repeat each frame 6 times cleanly
        return (
            embeds.unsqueeze(2)
            .expand(-1, -1, self.frame_stack, -1)
            .reshape(
                embeds.shape[0], embeds.shape[1] * self.frame_stack, embeds.shape[2]
            )
        )

    def forward(
        self,
        audio_codes: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._fsq_embed(audio_codes)  # [1, T*6, 512]
        if self.stateful:
            assert (
                position_ids is not None
                and k_cache is not None
                and v_cache is not None
                and conv_state is not None
            )
            kv = KVCache(k_cache, v_cache)
            h = self.lfm.forward_stateful_embeds(
                x, position_ids, kv, conv_state, pad_tail=False
            )
        else:
            s = x.shape[1]
            pos = torch.arange(s, dtype=torch.int32, device=x.device).unsqueeze(0)
            rope = self.lfm.rope_cos_sin(pos)
            cos, sin = rope["sliding_attention"]
            idx = torch.arange(s, device=x.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < self.lfm_cfg.sliding_window)
            h = x
            for layer in self.lfm.layers:
                h = layer(
                    h,
                    cos if layer.is_attention else None,
                    sin if layer.is_attention else None,
                    attn_mask=mask if layer.is_attention else None,
                )
            h = self.lfm.embedding_norm(h)
        spec = self.lin(h.to(self.lin.weight.dtype)).transpose(1, 2)  # [1, 1282, T*6]
        log_mag, angle = torch.chunk(spec, 2, dim=1)
        return log_mag.float(), angle.float()


def load_liquid_codec_decoder_weights(
    mod: LiquidCodecCoreAIDecoder,
    ckpt_dir: Path,
    target_dtype: torch.dtype = torch.float16,
    fp32_attn_proj: bool = True,
) -> None:
    mod.to(target_dtype)
    if fp32_attn_proj:
        mod.project_out.to(torch.float32)
        mod.from_quantizer.to(torch.float32)
        mod.lin.to(torch.float32)
        for name, submod in mod.named_modules():
            if name.endswith(
                (
                    ".self_attn.q_proj",
                    ".self_attn.k_proj",
                    ".self_attn.v_proj",
                    ".self_attn.o_proj",
                    ".self_attn.gate_proj",
                    ".self_attn.q_norm",
                    ".self_attn.k_norm",
                )
            ):
                submod.to(torch.float32)
    sd: dict[str, torch.Tensor] = {}
    with safe_open(
        str(ckpt_dir / "audio_tokenizer" / "model.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:
        for k in f.keys():
            if k.startswith("quantizer.project_out."):
                sd[k[len("quantizer.") :]] = f.get_tensor(k).to(
                    torch.float32 if fp32_attn_proj else target_dtype
                )
            elif k.startswith("from_quantizer."):
                sd[k] = f.get_tensor(k).to(
                    torch.float32 if fp32_attn_proj else target_dtype
                )
            elif k.startswith("decoder.lin."):
                sd[k[len("decoder.") :]] = f.get_tensor(k).to(
                    torch.float32 if fp32_attn_proj else target_dtype
                )
            elif k.startswith("decoder.lfm."):
                sub = k[len("decoder.") :]
                dt = (
                    torch.float32
                    if (fp32_attn_proj and _DEPTH_ATTN_FP32_RE.search(sub))
                    else target_dtype
                )
                sd[sub] = f.get_tensor(k).to(dt)
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (
        f"Codec weight mismatch: missing={missing}, unexpected={unexpected}"
    )
