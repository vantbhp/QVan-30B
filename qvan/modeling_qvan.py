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
    """Maps PhoWhisper-large encoder frames (B, T, 1280) -> Qwen3.8 embeddings (B, T//2, 5120)."""

    def __init__(self, in_dim: int = 1280, out_dim: int = 5120, stride: int = 2) -> None:
        super().__init__()
        self.conv_down = nn.Conv1d(
            in_channels=in_dim,
            out_channels=in_dim,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=True,
        )
        self.norm = nn.RMSNorm(in_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(in_dim)
        mid_dim = out_dim
        self.w_gate = nn.Linear(in_dim, mid_dim, bias=False)
        self.w_up = nn.Linear(in_dim, mid_dim, bias=False)
        self.w_down = nn.Linear(mid_dim, out_dim, bias=False)

    def forward(self, audio_hidden: torch.Tensor) -> torch.Tensor:
        # audio_hidden: (B, T, in_dim)
        x = audio_hidden.transpose(1, 2)
        x = F.gelu(self.conv_down(x)).transpose(1, 2)
        x = self.norm(x)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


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

    def encode_audio(self, input_features: torch.Tensor) -> torch.Tensor:
        """Encode 16 kHz log-mel spectrogram (B, 80, 3000) via PhoWhisper-large encoder -> (B, T', 5120)."""
        if self.audio_encoder is None:
            raise RuntimeError("audio_encoder is not attached to QVanForConditionalGeneration.")
        enc_out = self.audio_encoder(input_features)
        hidden = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]
        return self.audio_projector(hidden)

    def splice_audio_into_embeddings(
        self,
        input_ids: torch.Tensor,
        audio_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Prepend projected audio frame embeddings before text embeddings with aligned mask & labels."""
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        audio_embeds = audio_embeds.to(dtype=text_embeds.dtype, device=text_embeds.device)
        combined_embeds = torch.cat([audio_embeds, text_embeds], dim=1)

        bsz, n_audio, _ = audio_embeds.shape
        new_mask = attention_mask
        if attention_mask is not None:
            audio_mask = torch.ones((bsz, n_audio), dtype=attention_mask.dtype, device=attention_mask.device)
            new_mask = torch.cat([audio_mask, attention_mask], dim=1)

        new_labels = labels
        if labels is not None:
            audio_labels = torch.full((bsz, n_audio), -100, dtype=labels.dtype, device=labels.device)
            new_labels = torch.cat([audio_labels, labels], dim=1)

        return combined_embeds, new_mask, new_labels

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        audio_input_features: torch.Tensor | None = None,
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
            audio_embeds = self.encode_audio(audio_input_features)
            inputs_embeds, merged_mask, merged_labels = self.splice_audio_into_embeddings(
                input_ids=input_ids,
                audio_embeds=audio_embeds,
                attention_mask=attention_mask,
                labels=labels,
            )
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
