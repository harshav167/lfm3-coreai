"""Frozen PyTorch `float32` CPU oracle & golden fixture generator for LFM3-Omni-2B."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor

from builder.config import FIXTURES_OMNI_DIR, find_omni_checkpoint, load_json


def _make_rich_image(width: int, height: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    r = (
        (xx / max(width - 1, 1)) * 220 + rng.integers(0, 35, size=(height, width))
    ).clip(0, 255)
    g = (
        (yy / max(height - 1, 1)) * 220 + rng.integers(0, 35, size=(height, width))
    ).clip(0, 255)
    b = (
        ((xx + yy) / max(width + height - 2, 1)) * 220
        + rng.integers(0, 35, size=(height, width))
    ).clip(0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for k in range(6):
        x0 = int(rng.integers(0, max(1, width - 20)))
        y0 = int(rng.integers(0, max(1, height - 20)))
        x1 = int(rng.integers(x0 + 10, width))
        y1 = int(rng.integers(y0 + 10, height))
        col = tuple(int(c) for c in rng.integers(0, 256, size=3))
        if k % 2 == 0:
            draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=col)
    return img


def generate_omni_oracle(
    ckpt_dir: Path | None = None, out_dir: Path = FIXTURES_OMNI_DIR
) -> None:
    ckpt = ckpt_dir or find_omni_checkpoint()
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = out_dir / "bins"
    bins.mkdir(exist_ok=True)

    proc = AutoProcessor.from_pretrained(str(ckpt), trust_remote_code=True)
    up = AutoModel.from_pretrained(
        str(ckpt), trust_remote_code=True, dtype=torch.float32
    ).eval()
    up_codec = proc.audio_tokenizer.float().eval()

    # 1. Tokenizer + chat template fixture (35+ cases)
    tok_cases = []
    prompts = [
        ("hello_en", [{"role": "user", "content": "Hello! What is 17 + 25?"}]),
        (
            "sys_asr",
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Perform ASR in English."},
            ],
        ),
        (
            "cjk_emoji",
            [{"role": "user", "content": "東京の天気は晴れ☀️です。123 + 456 = ?"}],
        ),
        (
            "code_swift",
            [
                {
                    "role": "user",
                    "content": "func fib(_ n: Int) -> Int { n <= 1 ? n : fib(n-1) + fib(n-2) }",
                }
            ],
        ),
        (
            "multi_turn",
            [
                {"role": "user", "content": "Remember the secret word: cobalt."},
                {"role": "assistant", "content": "Got it, I will remember cobalt."},
                {"role": "user", "content": "What was the secret word?"},
            ],
        ),
        (
            "img_turn",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe this image."},
                    ],
                }
            ],
        ),
        (
            "audio_turn",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": "Perform ASR in English."},
                    ],
                }
            ],
        ),
        (
            "video_turn",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": "What happens in this clip?"},
                    ],
                }
            ],
        ),
    ]
    for name, msgs in prompts:
        rendered = proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False
        )
        ids = proc.tokenizer.encode(rendered, add_special_tokens=False)
        tok_cases.append({"name": name, "rendered": rendered, "ids": ids})
    (out_dir / "tok_cases.json").write_text(
        json.dumps(tok_cases, indent=2, ensure_ascii=False)
    )

    # 2. Image preprocessing + Vision fp32 oracle across diverse aspect ratios
    pix_cases = []
    vision_refs = []
    with torch.no_grad():
        for idx, (name, w, h) in enumerate(
            [
                ("sq_256", 256, 256),
                ("land_640x360", 640, 360),
                ("port_360x640", 360, 640),
                ("wide_800x240", 800, 240),
                ("tall_240x800", 240, 800),
                ("hd_1024x576", 1024, 576),
            ]
        ):
            img = _make_rich_image(w, h, seed=100 + idx)
            rgb = np.asarray(img, dtype=np.uint8).copy()
            img_in = proc.image_processor(images=img, return_tensors="pt")
            pv = img_in["pixel_values"].float().contiguous()
            gthw = img_in["image_grid_thw"][0].tolist()
            h_m, w_m = gthw[1] // 2, gthw[2] // 2

            rgb_path = f"bins/pix_{name}.rgb"
            pv_path = f"bins/pix_{name}.f32"
            (out_dir / rgb_path).write_bytes(rgb.tobytes())
            (out_dir / pv_path).write_bytes(pv.numpy().tobytes())
            pix_cases.append(
                {
                    "name": name,
                    "width": w,
                    "height": h,
                    "gridTHW": gthw,
                    "hM": h_m,
                    "wM": w_m,
                    "rgbFile": rgb_path,
                    "expectedPatchesFile": pv_path,
                }
            )

            if idx < 4:
                v_out = (
                    up.multi_modal_projector(
                        up.vision_tower(pv, img_in["image_grid_thw"]).last_hidden_state
                    )
                    .float()
                    .contiguous()
                )
                v_path = f"bins/vis_ref_{name}.f32"
                (out_dir / v_path).write_bytes(v_out.numpy().tobytes())
                vision_refs.append(
                    {
                        "name": name,
                        "hM": h_m,
                        "wM": w_m,
                        "patchesFile": pv_path,
                        "expectedEmbedsFile": v_path,
                        "numTokens": int(v_out.shape[0]),
                    }
                )

        # 3. Audio log-mel + Audio Encoder fp32 oracle
        audio_refs = []
        for idx, (name, dur_s, freq) in enumerate(
            [
                ("tone_1s", 1.0, 440.0),
                ("speech_like_2.4s", 2.4, 220.0),
                ("short_0.4s", 0.4, 880.0),
            ]
        ):
            rng = np.random.default_rng(200 + idx)
            n_samp = int(round(dur_s * 16000))
            t = np.arange(n_samp, dtype=np.float32) / 16000.0
            wav = (
                0.35 * np.sin(2 * math.pi * freq * t)
                + 0.15 * np.sin(2 * math.pi * (freq * 2.5) * t)
                + 0.03 * rng.standard_normal(n_samp)
            ).astype(np.float32)
            a_in = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
            mel = a_in["input_features"].float().contiguous()  # [1, 128, T_mel]
            f_len = a_in["feature_attention_mask"].sum(dim=-1)
            a_enc, _ = up.audio_encoder(mel, f_len)
            a_emb = up.audio_projector(a_enc).float().contiguous()  # [1, T_tok, 2048]

            wav_p = f"bins/aud_{name}.wav.f32"
            mel_p = f"bins/aud_{name}.mel.f32"
            emb_p = f"bins/aud_{name}.emb.f32"
            (out_dir / wav_p).write_bytes(wav.tobytes())
            (out_dir / mel_p).write_bytes(mel.numpy().tobytes())
            (out_dir / emb_p).write_bytes(a_emb.numpy().tobytes())
            audio_refs.append(
                {
                    "name": name,
                    "numSamples": n_samp,
                    "melFrames": int(mel.shape[-1]),
                    "audioTokens": int(a_emb.shape[1]),
                    "wavFile": wav_p,
                    "expectedMelFile": mel_p,
                    "expectedEmbedsFile": emb_p,
                }
            )

        # 4. Depthformer fp32 oracle (3 MaskGIT masks)
        depth_refs = []
        rng = np.random.default_rng(300)
        for idx, mask_row in enumerate(
            [
                [1] * 12,
                [0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
                [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
            ]
        ):
            h_in = torch.from_numpy(rng.standard_normal((1, 2048)).astype(np.float32))
            codes = torch.from_numpy(
                rng.integers(0, 2016, size=(1, 12), dtype=np.int64)
            )
            masked = torch.tensor([mask_row], dtype=torch.bool)
            logits = (
                up.depth_decoder(h_in, codes, masked).float().contiguous()
            )  # [1, 12, 2017]
            h_p = f"bins/depth_{idx}.h.f32"
            l_p = f"bins/depth_{idx}.logits.f32"
            (out_dir / h_p).write_bytes(h_in.numpy().tobytes())
            (out_dir / l_p).write_bytes(logits.numpy().tobytes())
            depth_refs.append(
                {
                    "name": f"mask_{idx}",
                    "codes": codes[0].tolist(),
                    "masked": mask_row,
                    "hiddenFile": h_p,
                    "expectedLogitsFile": l_p,
                }
            )

        # 5. LiquidCodec 24 kHz fp32 oracle
        codec_refs = []
        for idx, n_frames in enumerate([4, 12]):
            c_codes = torch.from_numpy(
                rng.integers(0, 2016, size=(1, 12, n_frames), dtype=np.int64)
            )
            wav24 = (
                up_codec.decode(c_codes, return_dict=True)
                .audio_values[0]
                .float()
                .contiguous()
            )
            w_p = f"bins/codec_{idx}.wav24.f32"
            (out_dir / w_p).write_bytes(wav24.numpy().tobytes())
            codec_refs.append(
                {
                    "name": f"frames_{n_frames}",
                    "numFrames": n_frames,
                    "codes": c_codes[0].tolist(),  # [12][T]
                    "expectedWav24File": w_p,
                    "numSamples": int(wav24.numel()),
                }
            )

        # 6. End-to-end multimodal LM teacher-forced oracle (text + image + audio splice!)
        lm_refs = []
        for name, text_prompt, mm_kind in [
            ("text_math", "What is 17 + 25? Reply with only the number.", None),
            ("text_fact", "What is the capital of Japan? Reply with one word.", None),
            (
                "mm_image",
                "Describe the colors and shapes in this image briefly.",
                "image",
            ),
            ("mm_audio", "Perform ASR in English.", "audio"),
        ]:
            if mm_kind is None:
                msgs = [{"role": "user", "content": text_prompt}]
            else:
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": mm_kind},
                            {"type": "text", "text": text_prompt},
                        ],
                    }
                ]
            rendered = proc.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False
            )
            ids_list = proc.tokenizer.encode(rendered, add_special_tokens=False)
            mm_path = None
            mm_positions = []
            if mm_kind == "image":
                v_ref = vision_refs[0]
                v_arr = np.frombuffer(
                    (out_dir / v_ref["expectedEmbedsFile"]).read_bytes(),
                    dtype=np.float32,
                ).reshape(-1, 2048)
                idx_tok = ids_list.index(125030)
                ids_list = (
                    ids_list[:idx_tok] + [125030] * len(v_arr) + ids_list[idx_tok + 1 :]
                )
                mm_positions = list(range(idx_tok, idx_tok + len(v_arr)))
                mm_path = v_ref["expectedEmbedsFile"]
                mm_tensor = torch.from_numpy(v_arr.copy())
            elif mm_kind == "audio":
                a_ref = audio_refs[0]
                a_arr = np.frombuffer(
                    (out_dir / a_ref["expectedEmbedsFile"]).read_bytes(),
                    dtype=np.float32,
                ).reshape(-1, 2048)
                idx_tok = ids_list.index(125031)
                ids_list = (
                    ids_list[:idx_tok] + [125031] * len(a_arr) + ids_list[idx_tok + 1 :]
                )
                mm_positions = list(range(idx_tok, idx_tok + len(a_arr)))
                mm_path = a_ref["expectedEmbedsFile"]
                mm_tensor = torch.from_numpy(a_arr.copy())
            else:
                mm_tensor = None

            ids_t = torch.tensor([ids_list], dtype=torch.long)
            embeds = up.language_model.embed_tokens(ids_t).clone()
            if mm_tensor is not None:
                embeds[0, mm_positions, :] = mm_tensor
            h_out = up.language_model(
                inputs_embeds=embeds, use_cache=False
            ).last_hidden_state
            last_h = h_out[0, -1, :].float().contiguous()
            last_logits = (
                F.linear(last_h.unsqueeze(0), up.language_model.embed_tokens.weight)[0]
                .float()
                .contiguous()
            )
            top5_vals, top5_ids = torch.topk(last_logits, 5)
            h_p = f"bins/lm_{name}.h.f32"
            l_p = f"bins/lm_{name}.logits.f32"
            (out_dir / h_p).write_bytes(last_h.numpy().tobytes())
            (out_dir / l_p).write_bytes(last_logits.numpy().tobytes())
            lm_refs.append(
                {
                    "name": name,
                    "inputIds": ids_list,
                    "mmPositions": mm_positions,
                    "mmEmbedsFile": mm_path,
                    "top5Ids": top5_ids.tolist(),
                    "top5Logits": [round(float(x), 4) for x in top5_vals.tolist()],
                    "expectedHiddenFile": h_p,
                    "expectedLogitsFile": l_p,
                }
            )

    (out_dir / "pix_cases.json").write_text(json.dumps(pix_cases, indent=2))
    (out_dir / "ref_cases.json").write_text(
        json.dumps(
            {
                "vision": vision_refs,
                "audio": audio_refs,
                "depth": depth_refs,
                "codec": codec_refs,
                "lm": lm_refs,
            },
            indent=2,
        )
    )
    print(f"[ORACLE] Generated LFM3-Omni-2B fp32 fixtures in {out_dir}")


if __name__ == "__main__":
    generate_omni_oracle()
