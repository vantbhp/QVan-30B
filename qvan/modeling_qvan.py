#!/usr/bin/env python3
"""QVăn-30B Unified Bidirectional Speech-Vision-Nôm Architecture.

Combines into a single cohesive PyTorch / HuggingFace model (`QVanForConditionalGeneration`):
  1. Audio Encoder: `vinai/PhoWhisper-large` Encoder (32L, d=1280, BSD-3-Clause)
  2. Audio Projector: Conv1D 2x temporal downsampler (50Hz -> 25Hz) + 2-layer SwiGLU MLP (1280 -> 5120)
  3. Core Backbone + Native Vision: `Qwen/Qwen3.8-27B` (64L: 48 Linear + 16 Full Attn, 27L ViT, Apache-2.0)
     with expanded Chữ Nôm CJK Ext A-F vocabulary (`248,320 -> 260,096`)
  4. Unified Speech Decoder Bridge: `ProsodyHiddenProjector` (5120 -> 768) + cross-conditioning adapter
     grafted onto `pnnbao-ump/VieNeu-TTS-v3-Turbo` (Apache-2.0, 48 kHz, 3 Vietnamese regions, 6 tones)
     + `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` (Apache-2.0).
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("qvan.modeling")


@dataclass
class QVanConfig:
    llm_hidden_size: int = 5120
    audio_encoder_dim: int = 1280
    audio_downsample_stride: int = 2
    tts_hidden_size: int = 768
    num_regions: int = 3          # 0=north, 1=central, 2=south
    num_styles: int = 4           # 0=normal, 1=recite_lucbat, 2=recite_stlb, 3=lecture
    audio_start_token_id: int = 248320
    audio_end_token_id: int = 248321
    tts_sample_rate: int = 48000


class SwiGLUAudioProjector(nn.Module):
    """Maps PhoWhisper-large encoder frames (B, T, 1280) -> LLM embeddings (B, T//stride, out_dim).

    Supports stride=2 (single Conv1d), stride=4 (2x Conv1d stride-2: 50Hz -> 12.5Hz),
    and stride=8 (3x Conv1d stride-2: 50Hz -> 6.25Hz), plus exact `audio_attention_mask`
    downsampling to eliminate Whisper 30s zero-padding tail hallucination.
    """

    def __init__(self, in_dim: int = 1280, out_dim: int = 5120, stride: int = 2) -> None:
        super().__init__()
        if stride not in (2, 4, 8):
            raise ValueError(f"SwiGLUAudioProjector stride must be 2, 4, or 8; got {stride}")
        self.stride = stride
        self.conv_down = nn.Conv1d(
            in_channels=in_dim,
            out_channels=in_dim,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=True,
        )
        extra_stages = {2: 0, 4: 1, 8: 2}[stride]
        self.extra_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=in_dim,
                    out_channels=in_dim,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=True,
                )
                for _ in range(extra_stages)
            ]
        )
        self.norm = nn.RMSNorm(in_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(in_dim)
        mid_dim = out_dim
        self.w_gate = nn.Linear(in_dim, mid_dim, bias=False)
        self.w_up = nn.Linear(in_dim, mid_dim, bias=False)
        self.w_down = nn.Linear(mid_dim, out_dim, bias=False)

    @staticmethod
    def downsample_mask(mask: torch.Tensor, stride: int) -> torch.Tensor:
        """Exact downsampled boolean/long mask matching stacked kernel=3, stride=2, padding=1 Conv1d."""
        cur = mask.long()
        stages = {2: 1, 4: 2, 8: 3}[stride]
        for _ in range(stages):
            t = cur.shape[1]
            # Conv1d(k=3, s=2, p=1) output length = (t + 1) // 2
            out_t = (t + 1) // 2
            pad_len = out_t * 2 - t
            if pad_len > 0:
                cur = F.pad(cur, (0, pad_len), value=0)
            cur = cur.view(cur.shape[0], out_t, 2).max(dim=-1).values
        return cur

    def forward(
        self,
        audio_hidden: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        # audio_hidden: (B, T, in_dim)
        x = audio_hidden
        if audio_attention_mask is not None:
            x = x * audio_attention_mask.unsqueeze(-1).to(dtype=x.dtype, device=x.device)
        x = x.transpose(1, 2)
        x = F.gelu(self.conv_down(x))
        for conv in self.extra_convs:
            x = F.gelu(conv(x))
        x = x.transpose(1, 2)
        x = self.norm(x)
        out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        out_mask = self.downsample_mask(audio_attention_mask, self.stride) if audio_attention_mask is not None else None
        if out_mask is not None:
            out = out * out_mask.unsqueeze(-1).to(dtype=out.dtype, device=out.device)
        if return_mask:
            return out, out_mask
        return out


class ProsodyHiddenProjector(nn.Module):
    """Projects Qwen3.8 last-layer hidden states (5120) + region/style cues -> VieNeu-TTS-v3 (768).

    Includes an auxiliary 6-tone F0 pitch predictor head (`f0_head`) used during Stage 3 training
    to enforce accurate Vietnamese 6-tone contours (especially hỏi/ngã and sắc/nặng).
    """

    def __init__(
        self,
        llm_hidden_size: int = 5120,
        tts_hidden_size: int = 768,
        num_regions: int = 3,
        num_styles: int = 4,
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(llm_hidden_size) if hasattr(nn, "RMSNorm") else nn.LayerNorm(llm_hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(llm_hidden_size, tts_hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(tts_hidden_size * 2, tts_hidden_size, bias=False),
        )
        self.region_emb = nn.Embedding(num_regions, tts_hidden_size)
        self.style_emb = nn.Embedding(num_styles, tts_hidden_size)
        self.out_norm = nn.RMSNorm(tts_hidden_size) if hasattr(nn, "RMSNorm") else nn.LayerNorm(tts_hidden_size)
        # Auxiliary 6-tone F0 / prosody regression head (log-F0, voiced probability, energy)
        self.prosody_head = nn.Linear(tts_hidden_size, 3)

    def forward(
        self,
        llm_hidden: torch.Tensor,
        region_ids: torch.Tensor | None = None,
        style_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # llm_hidden: (B, L, 5120)
        h = self.proj(self.norm(llm_hidden))
        if region_ids is not None:
            h = h + self.region_emb(region_ids).unsqueeze(1)
        if style_ids is not None:
            h = h + self.style_emb(style_ids).unsqueeze(1)
        h = self.out_norm(h)
        prosody_pred = self.prosody_head(h)  # (B, L, 3): [log_f0, voiced_logit, energy]
        return h, prosody_pred


def compute_six_tone_f0_loss(
    prosody_pred: torch.Tensor,
    target_log_f0: torch.Tensor,
    voiced_mask: torch.Tensor,
) -> torch.Tensor:
    """Tone-aware F0 consistency loss (value + first-order contour derivative for hỏi/ngã/sắc/nặng)."""
    pred_f0 = prosody_pred[..., 0]
    mask = voiced_mask.float()
    denom = mask.sum().clamp_min(1.0)
    # Level L1 loss on voiced frames
    l1_level = (torch.abs(pred_f0 - target_log_f0) * mask).sum() / denom
    # First-order slope loss (captures rising sắc, dipping hỏi, glottalized rising ngã, falling huyền/nặng)
    if pred_f0.shape[1] > 1:
        pred_delta = pred_f0[:, 1:] - pred_f0[:, :-1]
        tgt_delta = target_log_f0[:, 1:] - target_log_f0[:, :-1]
        pair_mask = mask[:, 1:] * mask[:, :-1]
        l1_slope = (torch.abs(pred_delta - tgt_delta) * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
    else:
        l1_slope = torch.zeros((), device=pred_f0.device, dtype=pred_f0.dtype)
    return l1_level + 0.5 * l1_slope


class QVanForConditionalGeneration(nn.Module):
    """Unified QVăn-30B wrapper connecting Audio Encoder + Qwen3.8-27B (+Vision) + VieNeu-TTS-v3."""

    def __init__(
        self,
        config: QVanConfig,
        llm: nn.Module,
        audio_encoder: nn.Module | None = None,
        tts_decoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.llm = llm
        self.audio_encoder = audio_encoder
        self.audio_projector = SwiGLUAudioProjector(
            in_dim=config.audio_encoder_dim,
            out_dim=config.llm_hidden_size,
            stride=config.audio_downsample_stride,
        )
        self.prosody_projector = ProsodyHiddenProjector(
            llm_hidden_size=config.llm_hidden_size,
            tts_hidden_size=config.tts_hidden_size,
            num_regions=config.num_regions,
            num_styles=config.num_styles,
        )
        self.tts_decoder = tts_decoder

    def encode_audio(
        self,
        input_features: torch.Tensor,
        audio_valid_mel_frames: torch.Tensor | None = None,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Encode 16 kHz log-mel spectrogram via PhoWhisper-large encoder with dynamic VAD trimming.

        When `audio_valid_mel_frames` (shape `(B,)`, real non-padded mel frames <= 3000) is provided,
        slices out Whisper's 30s zero-padding tail BEFORE projection and returns exact downsampled
        `audio_attention_mask` so zero padding frames ever leak into the LLM.
        """
        if self.audio_encoder is None:
            raise RuntimeError("audio_encoder is not attached to QVanForConditionalGeneration.")
        enc_out = self.audio_encoder(input_features)
        hidden = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]

        enc_mask: torch.Tensor | None = None
        if audio_valid_mel_frames is not None:
            # Whisper encoder conv2 has stride 2 (3000 mel frames -> 1500 encoder frames).
            # Guard for lightweight mock encoders that keep T unchanged (e.g. unit tests).
            mel_t = int(input_features.shape[-1])
            enc_t = int(hidden.shape[1])
            ratio = max(1, round(mel_t / max(1, enc_t)))
            valid_enc = torch.clamp((audio_valid_mel_frames.long() + ratio - 1) // ratio, min=1, max=enc_t)
            max_valid = int(valid_enc.max().item())
            hidden = hidden[:, :max_valid, :]
            arange = torch.arange(max_valid, device=hidden.device).unsqueeze(0)
            enc_mask = (arange < valid_enc.to(hidden.device).unsqueeze(1)).long()

        return self.audio_projector(hidden, audio_attention_mask=enc_mask, return_mask=return_mask)

    def splice_audio_into_embeddings(
        self,
        input_ids: torch.Tensor,
        audio_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        audio_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Prepend projected audio frame embeddings before text embeddings with exact dynamic audio mask."""
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        audio_embeds = audio_embeds.to(dtype=text_embeds.dtype, device=text_embeds.device)
        combined_embeds = torch.cat([audio_embeds, text_embeds], dim=1)

        bsz, n_audio, _ = audio_embeds.shape
        new_mask = attention_mask
        if attention_mask is not None:
            if audio_attention_mask is not None:
                audio_mask = audio_attention_mask.to(dtype=attention_mask.dtype, device=attention_mask.device)
            else:
                audio_mask = torch.ones((bsz, n_audio), dtype=attention_mask.dtype, device=attention_mask.device)
            new_mask = torch.cat([audio_mask, attention_mask], dim=1)

        new_labels = labels
        if labels is not None:
            audio_labels = torch.full((bsz, n_audio), -100, dtype=labels.dtype, device=labels.device)
            new_labels = torch.cat([audio_labels, labels], dim=1)

        return combined_embeds, new_mask, new_labels

    def _build_qwen4_ple_ids(
        self,
        text_input_ids: torch.Tensor,
        n_audio: int,
    ) -> torch.Tensor | None:
        """Build exact `ple_input_ids` for Qwen4-35B-A3B (`eos_id` for audio frames + real `text_input_ids`)."""
        cfg = getattr(self.llm, "config", None)
        tcfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
        ple_ids = getattr(tcfg, "ple_layer_ids", None) if tcfg is not None else None
        if not ple_ids:
            return None
        eos_id = getattr(tcfg, "eos_token_id", 0)
        if isinstance(eos_id, list):
            eos_id = eos_id[0] if eos_id else 0
        eos_id = int(eos_id or 0)
        audio_ple = torch.full(
            (text_input_ids.shape[0], n_audio),
            eos_id,
            dtype=text_input_ids.dtype,
            device=text_input_ids.device,
        )
        return torch.cat([audio_ple, text_input_ids], dim=1)

    @contextlib.contextmanager
    def qwen4_ple_context(self, text_input_ids: torch.Tensor, n_audio: int):
        """Override Qwen4's O(seq*vocab*dim) `reverse_embedding()` with exact spliced `ple_input_ids`."""
        ple_ids = self._build_qwen4_ple_ids(text_input_ids, n_audio)
        if ple_ids is None:
            yield
            return
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        lm = getattr(getattr(base, "model", None), "language_model", None)
        if lm is None or not hasattr(lm, "reverse_embedding"):
            yield
            return
        orig_fn = lm.reverse_embedding
        tcfg = getattr(lm, "config", None)
        eos_val = getattr(tcfg, "eos_token_id", 0)
        if isinstance(eos_val, list):
            eos_val = eos_val[0] if eos_val else 0
        eos_val = int(eos_val or 0)

        def _fast_reverse(inputs_embeds: torch.Tensor) -> torch.Tensor:
            if inputs_embeds.shape[:2] == ple_ids.shape[:2]:
                return ple_ids.to(device=inputs_embeds.device)
            return torch.full(inputs_embeds.shape[:2], eos_val, dtype=torch.long, device=inputs_embeds.device)

        lm.reverse_embedding = _fast_reverse
        try:
            yield
        finally:
            lm.reverse_embedding = orig_fn

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        audio_input_features: torch.Tensor | None = None,
        audio_valid_mel_frames: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        region_ids: torch.Tensor | None = None,
        style_ids: torch.Tensor | None = None,
        return_prosody_cond: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        llm_kwargs: dict[str, Any] = dict(kwargs)
        if return_prosody_cond:
            llm_kwargs["output_hidden_states"] = True

        if audio_input_features is not None and input_ids is not None:
            audio_embeds, audio_mask = self.encode_audio(
                audio_input_features,
                audio_valid_mel_frames=audio_valid_mel_frames,
                return_mask=True,
            )
            inputs_embeds, merged_mask, merged_labels = self.splice_audio_into_embeddings(
                input_ids=input_ids,
                audio_embeds=audio_embeds,
                attention_mask=attention_mask,
                labels=labels,
                audio_attention_mask=audio_mask,
            )
            with self.qwen4_ple_context(input_ids, audio_embeds.shape[1]):
                outputs = self.llm(
                    inputs_embeds=inputs_embeds,
                    attention_mask=merged_mask,
                    labels=merged_labels,
                    **llm_kwargs,
                )
        else:
            if pixel_values is not None:
                llm_kwargs["pixel_values"] = pixel_values
            if image_grid_thw is not None:
                llm_kwargs["image_grid_thw"] = image_grid_thw
            outputs = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **llm_kwargs,
            )

        res: dict[str, Any] = {
            "loss": getattr(outputs, "loss", None),
            "logits": getattr(outputs, "logits", None),
        }
        if return_prosody_cond and getattr(outputs, "hidden_states", None):
            last_h = outputs.hidden_states[-1]
            tts_cond, prosody_pred = self.prosody_projector(last_h, region_ids=region_ids, style_ids=style_ids)
            res["tts_cond"] = tts_cond
            res["prosody_pred"] = prosody_pred
        return res
