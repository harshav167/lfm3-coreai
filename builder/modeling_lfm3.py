"""Shared Core AI GPU PyTorch modules for LFM3-Omni-2B and LFM3-VL-2B:

1. 24-layer LFM3 hybrid stateful multimodal decoder (`Lfm3MultimodalStatefulLM`)
   - 13 kernel-7 causal short-conv layers (single fused `mutable_slice_update`, `--pad-tail` aware)
   - 6 full-attention layers (zero-tail 0.5 partial RoPE, theta=1e6)
   - 5 sliding-attention layers (window=256, full RoPE, theta=1e4)
   - fp32 Q/K/V/O/gate_proj + fp32 q_norm/k_norm + fp32 RoPE + sandwich RMSNorm
   - 4-input multimodal splice (`input_ids`, `position_ids`, `mm_embeds`, `mm_mask`)
   - Supports `main` (S=1) and `prefill` (S=64 with `--pad-tail`), plus `emit_hidden=True` for Omni.
2. 14-layer hybrid LFM3 Vision Encoder + 2x2 Merge GELU Projector (`Lfm3VisionEncoder`)
   - Structured dynamic grid input `(1, H_m, W_m, 4, 1536)` + 2D axial `(cos, sin)`
   - Zero square-stretch, zero padding, exact `Lfm3VlVisionConv2d` depthwise 3x3 Conv2d.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch.composite_ops._rms_norm import RMSNormImpl
from coreai_torch.composite_ops._sdpa import SDPA as CompositeSDPA
from coreai_torch.externalize import ExternalizeSpec
from safetensors import safe_open

from builder.stateful_ops import KVCache, mutable_slice_update

CONV = "conv"
FULL = "full_attention"
SLIDING = "sliding_attention"
ATTENTION_TYPES = (FULL, SLIDING)

DECODE_STATE_NAMES = ("keyCache", "valueCache", "convState")

EXTERNALIZE_SPECS: list[ExternalizeSpec] = [
    ExternalizeSpec(
        target_class=RMSNormImpl,
        composite_op_name="rms_norm",
        composite_attrs=["axes", "eps"],
    ),
    ExternalizeSpec(
        target_class=CompositeSDPA,
        composite_op_name="scaled_dot_product_attention",
        composite_attrs=["scale", "is_causal", "window_size"],
    ),
]


class RMSNorm(nn.Module):
    """Core AI composite RMSNorm (`rms_norm`), matching `weight * fp16(x * rsqrt(mean(x^2)+eps))`."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.rms_norm_impl = RMSNormImpl(eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rms_norm_impl(x, self.weight)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_fp32(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    qf = q.float()
    kf = k.float()
    return qf * c + rotate_half(qf) * s, kf * c + rotate_half(kf) * s


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


@dataclass
class Lfm3Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 24
    vocab_size: int = 128000
    intermediate_size: int = 7680
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    norm_eps: float = 1e-5
    conv_L_cache: int = 7
    conv_bias: bool = False
    sliding_window: int = 256
    use_sandwich_norm: bool = True
    tie_word_embeddings: bool = True
    max_position_embeddings: int = 128000
    layer_types: list[str] = field(default_factory=list)
    rope_parameters: dict = field(default_factory=dict)

    def is_attention(self, idx: int) -> bool:
        return self.layer_types[idx] in ATTENTION_TYPES

    @property
    def num_attention_layers(self) -> int:
        return sum(1 for t in self.layer_types if t in ATTENTION_TYPES)

    @property
    def num_conv_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == CONV)

    @property
    def conv_state_width(self) -> int:
        return self.conv_L_cache - 1

    @classmethod
    def from_dict(cls, raw: dict) -> Lfm3Config:
        n_layers = raw.get("num_hidden_layers", 24)
        n_heads = raw.get("num_attention_heads", 16)
        hidden = raw.get("hidden_size", 2048)
        layer_types = list(raw["layer_types"])
        rope = {
            k: dict(v) for k, v in raw["rope_parameters"].items() if isinstance(v, dict)
        }
        return cls(
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            vocab_size=raw.get("vocab_size", 128000),
            intermediate_size=raw.get("intermediate_size", 7680),
            num_attention_heads=n_heads,
            num_key_value_heads=raw.get("num_key_value_heads", 4),
            head_dim=raw.get("head_dim") or hidden // n_heads,
            norm_eps=raw.get("norm_eps", 1e-5),
            conv_L_cache=raw.get("conv_L_cache", 7),
            conv_bias=raw.get("conv_bias", False),
            sliding_window=raw.get("sliding_window", 256),
            use_sandwich_norm=raw.get("use_sandwich_norm", True),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            max_position_embeddings=raw.get("max_position_embeddings", 128000),
            layer_types=layer_types,
            rope_parameters=rope,
        )


def rope_inv_freq(config: Lfm3Config, layer_type: str) -> torch.Tensor:
    """Zero-tail partial RoPE inverse frequencies (plain fp32 CPU attribute, never rounded by .half())."""
    p = config.rope_parameters[layer_type]
    base = float(p["rope_theta"])
    dim = config.head_dim
    angles = int(float(p.get("partial_rotary_factor", 1.0)) * dim) // 2
    inv = 1.0 / (
        base
        ** (torch.arange(0, 2 * angles, 2, dtype=torch.float32, device="cpu") / dim)
    )
    return torch.cat(
        (inv, torch.zeros(dim // 2 - angles, dtype=torch.float32, device="cpu"))
    )


class Lfm3ShortConv(nn.Module):
    """Gated depthwise causal short convolution (`conv_L_cache = 7`, state width = 6).

    Supports `--pad-tail`: when `valid_len` is provided (tensor scalar in `1..S`),
    slices the updated 6-column conv state at `[valid_len, valid_len + 6)` instead of
    the last 6 columns so padded tail tokens (`position_ids == -1`) never corrupt state.
    """

    def __init__(
        self, hidden_size: int, kernel_size: int = 7, bias: bool = False
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.state_width = kernel_size - 1
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            padding=0,
            bias=bias,
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        conv_in: torch.Tensor | None = None,
        valid_len: torch.Tensor | None = None,
    ):
        # x: [B, S, D]
        bcx = self.in_proj(x).transpose(1, 2)  # [B, 3D, S]
        B_gate, C_gate, x_val = bcx.chunk(3, dim=1)
        Bx = B_gate * x_val  # [B, D, S]

        if conv_in is None:
            padded = F.pad(Bx, (self.state_width, 0))
            y = self.conv(padded)
            y = C_gate * y
            return self.out_proj(y.transpose(1, 2))

        cat = torch.cat([conv_in, Bx], dim=-1)  # [B, D, state_width + S]
        if x.shape[1] == 1:
            # S=1 decode fast path: direct elementwise multiply-sum avoids 13 grouped Conv2d launches!
            w = self.conv.weight.squeeze(1).unsqueeze(0)  # [1, D, K]
            y = (cat * w).sum(dim=-1, keepdim=True)
            if self.conv.bias is not None:
                y = y + self.conv.bias.view(1, -1, 1)
        else:
            y = self.conv(cat)  # [B, D, S]
        y = C_gate * y
        out = self.out_proj(y.transpose(1, 2))

        if valid_len is None:
            new_conv = cat[:, :, -self.state_width :]
        else:
            cols = torch.arange(
                self.state_width, dtype=torch.int64, device=x.device
            ) + valid_len.to(torch.int64)
            new_conv = cat.index_select(-1, cols)
        return out, new_conv


class Lfm3Attention(nn.Module):
    """LFM3 GQA attention with fp32 Q/K/V/O/gate/q_norm/k_norm, fp32 RoPE, and composite SDPA."""

    def __init__(
        self, config: Lfm3Config, layer_type: str, is_causal: bool = True
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.sliding_window = config.sliding_window if layer_type == SLIDING else 0
        d = config.hidden_size
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.gate_proj = nn.Linear(d, self.n_heads, bias=False)
        self.sdpa = CompositeSDPA(
            scale=self.head_dim**-0.5,
            is_causal=is_causal,
            window_size=self.sliding_window if is_causal else 0,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        offset: int = 0,
        seq_len: int | None = None,
        attn_idx: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        H, HKV, D = self.n_heads, self.n_kv_heads, self.head_dim

        xp = x.to(self.q_proj.weight.dtype)
        q = self.q_norm(
            self.q_proj(xp).view(b, s, H, D).to(self.q_norm.weight.dtype)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(xp).view(b, s, HKV, D).to(self.k_norm.weight.dtype)
        ).transpose(1, 2)
        v = self.v_proj(xp).to(x.dtype).view(b, s, HKV, D).transpose(1, 2)

        q, k = apply_rope_fp32(q, k, cos, sin)
        q, k = q.to(x.dtype), k.to(x.dtype)
        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(
                attn_idx, offset, k, v, seq_len=seq_len, query_len=s
            )
        out = self.sdpa(q, k, v, attn_mask)

        g = torch.sigmoid(
            self.gate_proj(x.to(self.gate_proj.weight.dtype))
        )  # [b, s, H] in gate_proj dtype (fp32)
        out = out.transpose(1, 2).to(g.dtype) * g.unsqueeze(-1)
        out = out.reshape(b, s, H * D)
        return self.o_proj(out.to(self.o_proj.weight.dtype)).to(x.dtype)


class Lfm3DecoderLayer(nn.Module):
    def __init__(
        self, config: Lfm3Config, layer_idx: int, is_causal: bool = True
    ) -> None:
        super().__init__()
        d = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        self.is_attention = self.layer_type in ATTENTION_TYPES
        self.use_sandwich_norm = config.use_sandwich_norm
        self.operator_norm = RMSNorm(d, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(d, eps=config.norm_eps)
        if self.is_attention:
            self.self_attn = Lfm3Attention(config, self.layer_type, is_causal=is_causal)
        else:
            self.conv = Lfm3ShortConv(
                d, kernel_size=config.conv_L_cache, bias=config.conv_bias
            )
        self.feed_forward = SwiGLUMLP(d, config.intermediate_size)
        if self.use_sandwich_norm:
            self.post_operator_norm = RMSNorm(d, eps=config.norm_eps)
            self.post_ffn_norm = RMSNorm(d, eps=config.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        kv_cache: KVCache | None = None,
        conv_in: torch.Tensor | None = None,
        offset: int = 0,
        seq_len: int | None = None,
        attn_idx: int = 0,
        attn_mask: torch.Tensor | None = None,
        valid_len: torch.Tensor | None = None,
    ):
        normed = self.operator_norm(x)
        new_conv = None
        if self.is_attention:
            r = self.self_attn(
                normed, cos, sin, kv_cache, offset, seq_len, attn_idx, attn_mask
            )
        elif conv_in is None:
            r = self.conv(normed)
        else:
            r, new_conv = self.conv(normed, conv_in, valid_len=valid_len)
        if self.use_sandwich_norm:
            r = self.post_operator_norm(r)
        h = x + r
        f = self.feed_forward(self.ffn_norm(h))
        if self.use_sandwich_norm:
            f = self.post_ffn_norm(f)
        h = h + f
        if conv_in is not None:
            return h, new_conv
        return h


class Lfm3Backbone(nn.Module):
    def __init__(
        self, config: Lfm3Config, with_embed: bool = True, is_causal: bool = True
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = (
            nn.Embedding(config.vocab_size, config.hidden_size) if with_embed else None
        )
        self.layers = nn.ModuleList(
            [
                Lfm3DecoderLayer(config, i, is_causal=is_causal)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.embedding_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.inv_freq = {
            t: rope_inv_freq(config, t)
            for t in ATTENTION_TYPES
            if t in config.layer_types
        }
        self.explicit_mask = False

    def set_explicit_mask(self, on: bool = True) -> None:
        self.explicit_mask = on
        for layer in self.layers:
            if layer.is_attention:
                a = layer.self_attn
                a.sdpa.is_causal = not on
                a.sdpa.window_size = (
                    0 if on or a.layer_type != SLIDING else self.config.sliding_window
                )

    def rope_cos_sin(
        self, position_ids: torch.Tensor
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        # Clamp negative pad positions (-1) to 0 so RoPE stays finite on padded rows (never attended to)
        pos = torch.clamp(position_ids, min=0)[..., None].float()
        tables: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for t, inv_freq in self.inv_freq.items():
            freqs = pos * inv_freq.to(pos.device)
            emb = torch.cat([freqs, freqs], dim=-1)
            tables[t] = (emb.cos(), emb.sin())
        return tables

    def attention_masks(
        self, query_len: int, seq_len: int, offset: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        if not self.explicit_mask:
            return {}
        q_idx = torch.arange(query_len, device=device) + offset
        k_idx = torch.arange(seq_len, device=device)
        diff = q_idx[:, None] - k_idx[None, :]
        causal = diff >= 0
        return {FULL: causal, SLIDING: causal & (diff < self.config.sliding_window)}

    def forward_stateful_embeds(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: KVCache,
        conv_state: torch.Tensor,
        pad_tail: bool = False,
    ) -> torch.Tensor:
        query_len = inputs_embeds.shape[1]
        seq_len = position_ids.shape[1]
        offset = seq_len - query_len
        q_pos = position_ids.narrow(1, offset, query_len)
        rope = self.rope_cos_sin(q_pos)
        masks = self.attention_masks(query_len, seq_len, offset, inputs_embeds.device)
        valid_len = (q_pos >= 0).to(torch.int64).sum() if pad_tail else None

        h = inputs_embeds
        attn_idx = 0
        conv_idx = 0
        new_convs: list[torch.Tensor] = []
        for layer in self.layers:
            if layer.is_attention:
                cos, sin = rope[layer.layer_type]
                h = layer(
                    h,
                    cos,
                    sin,
                    kv_cache=kv_cache,
                    offset=offset,
                    seq_len=seq_len,
                    attn_idx=attn_idx,
                    attn_mask=masks.get(layer.layer_type),
                )
                attn_idx += 1
            else:
                conv_in = conv_state.narrow(0, conv_idx, 1).squeeze(0)
                h, new_conv = layer(h, None, None, conv_in=conv_in, valid_len=valid_len)
                new_convs.append(new_conv)
                conv_idx += 1

        new_full = torch.cat([n.unsqueeze(0) for n in new_convs], dim=0)
        zero = torch.tensor((0,), dtype=torch.int32, device=h.device)
        mutable_slice_update(
            x=conv_state,
            update=new_full,
            begin=torch.cat([zero, zero, zero, zero]),
            end=torch.tensor(
                tuple(conv_state.shape), dtype=torch.int32, device=h.device
            ),
        )
        return self.embedding_norm(h)


class Lfm3MultimodalStatefulLM(nn.Module):
    """4-input multimodal stateful LFM3 decoder (`main` S=1 and `prefill` S=64 `--pad-tail`).

    Inputs:
      - `input_ids`: int32 `[1, q]`
      - `position_ids`: int32 `[1, past + q]` (padded tail slots carry `-1`)
      - `mm_embeds`: fp16 `[1, q, 2048]`
      - `mm_mask`: int32 `[1, q]` (`1` selects `mm_embeds`, `0` selects `embed_tokens(input_ids)`)
    States: `keyCache`, `valueCache`, `convState`
    Outputs:
      - VL (`emit_hidden=False`): `logits [1, 1, 128000]`
      - Omni (`emit_hidden=True`): `(logits [1, 1, 128000], hidden [1, 1, 2048])`
    """

    def __init__(
        self,
        config: Lfm3Config,
        emit_hidden: bool = False,
        pad_tail: bool = False,
        last_token_only: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Lfm3Backbone(config, with_embed=True, is_causal=True)
        # Always untied Linear so lm_head can be int8-quantized independently while embed_tokens stays fp16
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.emit_hidden = emit_hidden
        self.pad_tail = pad_tail
        self.last_token_only = last_token_only

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        mm_embeds: torch.Tensor,
        mm_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        conv_state: torch.Tensor,
    ):
        safe_ids = torch.clamp(input_ids, min=0)
        tok_embeds = self.model.embed_tokens(safe_ids)
        use_mm = (mm_mask != 0).unsqueeze(-1)
        inputs_embeds = torch.where(use_mm, mm_embeds.to(tok_embeds.dtype), tok_embeds)

        kv = KVCache(k_cache, v_cache)
        h = self.model.forward_stateful_embeds(
            inputs_embeds, position_ids, kv, conv_state, pad_tail=self.pad_tail
        )

        if self.last_token_only:
            if self.pad_tail:
                q_len = inputs_embeds.shape[1]
                q_pos = position_ids.narrow(1, position_ids.shape[1] - q_len, q_len)
                last_idx = torch.clamp((q_pos >= 0).to(torch.int64).sum() - 1, min=0)
                idx = last_idx.view(1, 1, 1).expand(h.shape[0], 1, h.shape[2])
                h = torch.gather(h, 1, idx)
            else:
                h = h[:, -1:, :]

        logits = self.lm_head(h)
        if self.emit_hidden:
            return logits, h
        return logits


_ATTN_FP32_RE = re.compile(
    r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj|q_norm|k_norm)\.weight$"
)


def load_lfm3_decoder_weights(
    mod: Lfm3MultimodalStatefulLM,
    ckpt_dir: Path,
    key_prefix: str = "model.language_model.",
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
                    ".self_attn.o_proj",
                    ".self_attn.gate_proj",
                    ".self_attn.q_norm",
                    ".self_attn.k_norm",
                )
            ):
                submod.to(torch.float32)
    sd: dict[str, torch.Tensor] = {}
    with safe_open(
        str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        for k in f.keys():
            if not k.startswith(key_prefix):
                continue
            sub = "model." + k[len(key_prefix) :]
            t = f.get_tensor(k)
            dt = (
                torch.float32
                if (fp32_attn_proj and _ATTN_FP32_RE.search(sub))
                else target_dtype
            )
            sd[sub] = t.to(dt)
    # Clone embed_tokens into untied lm_head (target_dtype)
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"].to(target_dtype).clone()
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (
        f"LM weight mismatch: missing={missing}, unexpected={unexpected}"
    )


# ---------------------------------------------------------------------------
# Shared 14-layer Hybrid Vision Encoder + 2x2 Spatial Merge GELU Projector
# ---------------------------------------------------------------------------


class Lfm3VisionAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads  # 64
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
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, S, 1024], cos/sin: [B, S, 64]
        b, s, _ = x.shape
        H, HKV, D = self.num_heads, self.num_kv_heads, self.head_dim
        xp = x.to(self.q_proj.weight.dtype)
        q = self.q_layernorm(self.q_proj(xp).view(b, s, H, D)).transpose(1, 2)
        k = self.k_layernorm(self.k_proj(xp).view(b, s, HKV, D)).transpose(1, 2)
        v = self.v_proj(xp).to(x.dtype).view(b, s, HKV, D).transpose(1, 2)
        q, k = apply_rope_fp32(q, k, cos, sin)
        q, k = q.to(x.dtype), k.to(x.dtype)
        out = self.sdpa(q, k, v)  # [B, H, S, D]
        return self.out_proj(
            out.transpose(1, 2).reshape(b, s, H * D).to(self.out_proj.weight.dtype)
        ).to(x.dtype)


class Lfm3VisionConv2d(nn.Module):
    """Exact `Lfm3VlVisionConv2d` operating on merge-block grid `(B, H_m, W_m, 2, 2, C)`."""

    def __init__(self, hidden_size: int = 1024, kernel_size: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.spatial_conv = nn.Conv2d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_size,
            bias=False,
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, h_m: int, w_m: int) -> torch.Tensor:
        # x: [B, H_m * W_m * 4, C]
        b, _, c = x.shape
        B_g, C_g, val = self.in_proj(x).chunk(3, dim=-1)
        gated = B_g * val
        # Merge-block order (B, H_m, W_m, 2, 2, C) -> raster (B, C, 2*H_m, 2*W_m)
        grid = (
            gated.view(b, h_m, w_m, 2, 2, c)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(b, c, h_m * 2, w_m * 2)
        )
        conv_out = self.spatial_conv(grid)
        # Back to merge-block order
        conv_flat = (
            conv_out.view(b, c, h_m, 2, w_m, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b, h_m * w_m * 4, c)
        )
        return self.out_proj(C_g * conv_flat)


class Lfm3VisionLayer(nn.Module):
    def __init__(
        self,
        is_attn: bool,
        hidden_size: int = 1024,
        intermediate_size: int = 2560,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.is_attn = is_attn
        self.operator_norm = RMSNorm(hidden_size, eps=eps)
        self.ffn_norm = RMSNorm(hidden_size, eps=eps)
        if is_attn:
            self.self_attn = Lfm3VisionAttention(hidden_size, 16, 8, eps=eps)
        else:
            self.conv = Lfm3VisionConv2d(hidden_size, kernel_size=3)
        self.feed_forward = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self, x: torch.Tensor, h_m: int, w_m: int, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        if self.is_attn:
            r = self.self_attn(self.operator_norm(x), cos, sin)
        else:
            r = self.conv(self.operator_norm(x), h_m, w_m)
        x = x + r
        return x + self.feed_forward(self.ffn_norm(x))


class Lfm3VisionEncoder(nn.Module):
    """Unified 14-layer Vision Encoder + 2x2 Merge GELU Projector for LFM3-Omni and LFM3-VL.

    Inputs:
      - `patches`: `(1, H_m, W_m, 4, 1536)` — merge-block-ordered 3D `(2, 16, 16, 3)` patches
      - `rope_cos`: `(1, H_m, W_m, 4, 64)` — precomputed 2D axial cosine frequencies
      - `rope_sin`: `(1, H_m, W_m, 4, 64)` — precomputed 2D axial sine frequencies
    Output:
      - `vision_embeds`: `(1, H_m * W_m, 2048)` — ready to splice into LFM3 decoder!
    """

    def __init__(
        self,
        vision_cfg: dict,
        projector_hidden_size: int = 4096,
        text_hidden_size: int = 2048,
        proj_eps: float = 1e-6,
    ):
        super().__init__()
        hidden = vision_cfg["hidden_size"]
        inter = vision_cfg["intermediate_size"]
        eps = vision_cfg["norm_eps"]
        patch_dim = (
            vision_cfg["in_channels"]
            * vision_cfg["temporal_patch_size"]
            * (vision_cfg["patch_size"] ** 2)
        )
        self.patchifier = nn.Linear(patch_dim, hidden, bias=False)
        self.embedding_norm = RMSNorm(hidden, eps=eps)
        self.layers = nn.ModuleList(
            [
                Lfm3VisionLayer(t == "full_attention", hidden, inter, eps)
                for t in vision_cfg["layer_types"]
            ]
        )
        # Projector
        self.proj_layer_norm = nn.LayerNorm(hidden, eps=proj_eps)
        self.proj_linear_1 = nn.Linear(hidden * 4, projector_hidden_size, bias=True)
        self.proj_linear_2 = nn.Linear(
            projector_hidden_size, text_hidden_size, bias=True
        )

    def forward(
        self, patches: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        b, h_m, w_m, four, pdim = patches.shape
        n_tok = h_m * w_m * four
        x = self.embedding_norm(self.patchifier(patches.reshape(b, n_tok, pdim)))
        cos = rope_cos.reshape(b, n_tok, -1)
        sin = rope_sin.reshape(b, n_tok, -1)
        for layer in self.layers:
            x = layer(x, h_m, w_m, cos, sin)
        # 2x2 merge + exact erf GELU projector (Core AI ANE/GPU safe)
        x = self.proj_layer_norm(x).reshape(b, h_m * w_m, -1)
        h = self.proj_linear_1(x)
        h = 0.5 * h * (1.0 + torch.erf(h * math.sqrt(0.5)))
        return self.proj_linear_2(h)


def compute_vision_axial_rope_2d(
    h_m: int, w_m: int, theta: float = 1_000_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D axial RoPE matching `Lfm3VlVisionRotaryEmbedding` in merge-block order `(1, H_m, W_m, 4, 64)`."""
    spatial_dim = 32  # head_dim(64) // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
    )
    # Build merge-block coordinates matching transformers `get_vision_position_ids`
    h_coords = []
    w_coords = []
    for hm in range(h_m):
        for wm in range(w_m):
            for dh in range(2):
                for dw in range(2):
                    h_coords.append(hm * 2 + dh)
                    w_coords.append(wm * 2 + dw)
    pos_h = torch.tensor(h_coords, dtype=torch.float32)[:, None] * inv_freq[None, :]
    pos_w = torch.tensor(w_coords, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos_hw = torch.cat([pos_h.cos(), pos_w.cos()], dim=-1)
    sin_hw = torch.cat([pos_h.sin(), pos_w.sin()], dim=-1)
    cos = torch.cat([cos_hw, cos_hw], dim=-1).view(1, h_m, w_m, 4, 64)
    sin = torch.cat([sin_hw, sin_hw], dim=-1).view(1, h_m, w_m, 4, 64)
    return cos, sin


_VISION_ATTN_FP32_RE = re.compile(
    r"\.self_attn\.(q_proj|k_proj|v_proj|out_proj|q_layernorm|k_layernorm)\.weight$"
)


def load_lfm3_vision_weights(
    mod: Lfm3VisionEncoder,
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
            if k.startswith("model.vision_tower."):
                sub = k[len("model.vision_tower.") :]
                dt = (
                    torch.float32
                    if (fp32_attn_proj and _VISION_ATTN_FP32_RE.search(sub))
                    else target_dtype
                )
                sd[sub] = f.get_tensor(k).to(dt)
            elif k.startswith("model.multi_modal_projector."):
                sub = k[len("model.multi_modal_projector.") :]
                sd["proj_" + sub] = f.get_tensor(k).to(target_dtype)
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (
        f"Vision weight mismatch: missing={missing}, unexpected={unexpected}"
    )
