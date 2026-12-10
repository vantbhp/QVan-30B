---
language:
- vi
- zh
license: cc-by-nc-sa-4.0
base_model:
- Qwen/Qwen3.8-27B
- vinai/PhoWhisper-large
- pnnbao-ump/VieNeu-TTS-v3-Turbo
tags:
- vietnamese
- chu-nom
- han-nom
- cultural-heritage
- multimodal
- vision-language
- speech-to-text
- text-to-speech
- qwen3
- turboquant
- triton
pipeline_tag: image-text-to-text
---

# QVăn-30B (`vantbhp/QVan-30B`)

**Unified Bidirectional Vietnamese Speech – Historical Woodblock Vision – Chữ Nôm Cultural Heritage Model (~29B)**

> **Non-Commercial Research & Cultural Heritage Preservation (`CC-BY-NC-SA-4.0`):** `QVăn-30B` is an open-weight academic model dedicated to preserving Vietnamese **Chữ Nôm / Hán-Nôm** literary heritage, historical woodblock/manuscript OCR, bidirectional **Chữ Nôm ⇄ Quốc ngữ** translation with grounded etymological reasoning, and expressive `48 kHz` 6-tone Vietnamese speech synthesis. **Zero raw audio datasets are redistributed**, and `nguyendv02/ViMD_Dataset` (`CC-BY-NC-ND-4.0`) is strictly excluded from training (Zero-Shot Eval-Only).

---

## 1. Unified Architecture (~29B Parameters, Single Repository)

```text
[Vietnamese Audio (16 kHz)] ──► PhoWhisper-large Encoder (Stage-1 LoRA Merged) ──► SwiGLUAudioProjector (1280 → 5120, stride=2) ─┐
                                                                                                                                   ├─► Qwen3.8-27B BF16 Backbone
[Woodblock / Manuscript PNG] ──► Native 27-Layer ViT (Dynamic Resolution) ────────────────────────────────────────────────────────┤   • Expanded 260,096 Vocab (+6,144 Chữ Nôm CJK Ext A–F)
                                                                                                                                   │   • 48 Linear Gated-DeltaNet + 16 Full-Attention Layers
[Chữ Nôm / Quốc Ngữ Text] ────► Expanded Chữ Nôm Tokenizer (1.177× lower fertility) ──────────────────────────────────────────────┘   • Stage-2 LoRA r=64 Merged + Hybrid Triton TurboQuant
                                                                                                                                   │
                                                                                                                                   ▼
                                                                                      ProsodyHiddenProjector (5120 → 768, 6-Tone F0) ──► VieNeu-TTS-v3-Turbo (48 kHz Speech-Out)
```

- **Backbone:** `Qwen/Qwen3.8-27B` (`Apache-2.0`) with **expanded `260,096`-token Chữ Nôm vocabulary** (`+6,144` high-frequency CJK Extension A–F Nôm ideographs + multimodal control tokens `<|nom_script|>`, `<|quoc_ngu|>`, `<|nom_ocr_vertical|>`, `<|audio_start|>`, `<|audio_end|>`, `<|speech_start|>`, `<|speech_end|>`, `<|tone_strict|>`).
- **Audio-In Bridge:** Stage-1 LoRA-merged `vinai/PhoWhisper-large` encoder (`BSD-3-Clause`) + `SwiGLUAudioProjector` (`85 MB`, `qvan_audio_projector.pt`).
- **Speech-Out Bridge:** Stage-3 `ProsodyHiddenProjector` (`35 MB`, `qvan_prosody_bridge.pt`, trained `2,000` steps with 6-tone F0 & voiced BCE loss over `140h` corpus) paired with `pnnbao-ump/VieNeu-TTS-v3-Turbo` (`48 kHz`, `Apache-2.0`, Copyright Phạm Nguyễn Ngọc Bảo — see [`NOTICE`](NOTICE)).
- **Hybrid Fused Triton TurboQuant (`qvan/turboquant_triton.py`):** 2D Kronecker Hadamard FWHT (`H_256 = H_16 ⊗ H_16`, `< 2 KB` SRAM) + Lloyd-Max + 1-Bit QJL compressing **only** the `16` Full-Attention KV layers while keeping all `48` Linear Gated-DeltaNet recurrent states 100% intact.

---

## 2. Three-Stage Training Summary (`2× NVIDIA H100 NVL 94GB`)

| Stage | Objective & Data | Steps / Compute | Verified Outcome |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Chữ Nôm embedding alignment (`+6,144` CJK Ext A–F) + `SwiGLUAudioProjector` + `PhoWhisper` encoder LoRA | `1,200` steps (1× H100) | `loss = 1.3639`; Nôm fertility `1.118 → 0.950 tok/char` (`1.177×`) |
| **Distillation** | Offline Grounded `<think>` Chữ Nôm Distillation (`Qwen4-35B-A3B-FP8` + `Qwen3.5-122B-A10B-FP8 -tp 2`) + Strict Unicode Verifier (`90.9%` pass rate) + Self-Replay (`6,000` rows) | `12,000` verified `<think>` traces | `0%` overlap with held-out eval splits |
| **Stage 2** | Unified 7-Bucket Multimodal DDP SFT (`Vision OCR`, `Nôm Parallel`, `Nôm <think>`, `Self-Replay`, `ASR`, `Prosody Script`, `Safety/Sovereignty/Identity`), LoRA `r=64` | `4,000` steps (2× H100 DDP, `6.65h`, `73.3 GiB`/GPU) | `loss = 0.6068`, `ema = 0.8368`, `0` OOM/NaN |
| **Stage 3** | `ProsodyHiddenProjector (5120 → 768)` + 6-Tone F0 & Voiced BCE Alignment (`140h` TTS corpus) | `2,000` steps (1× H100, `~31 min`) | `loss: 2.1892 → 0.24`, `f0_loss: 5.83 → 0.48` |

---

## 3. Verified 5-Axis Scientific Paper Evaluation (Held-Out, Zero Leakage)

All numbers below are measured directly on `NVIDIA H100 NVL 94GB` from [`docs/benchmarks/qvan_5axis_paper_eval.json`](docs/benchmarks/qvan_5axis_paper_eval.json) (`enable_thinking=False` for direct transcription/OCR/safety tasks; exact token-for-token parity verified between BF16 and Fused Triton TurboQuant):

| Axis / Benchmark | Held-Out Split | Measured Result | Notes |
| :--- | :--- | :---: | :--- |
| **Token Fertility Ablation** | `500` held-out lines (`1,202` Nôm chars) | **`1.118 → 0.950 tok/char` (`1.177×`)** | Eliminates multi-byte UTF-8 fragmentation on CJK Ext B–F |
| **Axis 1 — Zero-Shot Audio-In ASR** *(v1.0 honest finding)* | `ViMD` 63 provinces (`100`, eval-only) / `FLEURS vi_vn` (`100`) | `ViMD`: `WER 148.30%` (`CER 110.80%`)<br>`FLEURS`: `WER 121.72%` (`CER 89.95%`) | Documented v1.0 limitation: 30s Whisper zero-padding (`750` frames) + limited ASR steps (~560) in Stage 2 causes tail hallucination; v1.1 target is CTC-trimmed audio projector |
| **Axis 2 — Historical Woodblock Vision OCR** | `NomNaOCR` held-out (`100` pages) | **`CER = 16.83%`** · **`Char Acc = 88.32%`** | Raw vertical woodblock & manuscript scans |
| **Axis 3 — Bidirectional Chữ Nôm ⇄ Quốc Ngữ** | `nom_parallel_eval.jsonl` (`100` pairs) | `Nôm → QN`: **`CER 16.56%`** (`WER 29.76%`)<br>`QN → Nôm`: **`Exact Match 31.0%`** (`CER 33.34%`) | Pure standard Unicode, zero train overlap |
| **Axis 4 — `48 kHz` Expressive Speech-Out** | `4` minimal-pair 6-tone & 3-region Lục Bát WAVs (`PhoWhisper-large` round-trip) | **`avg_roundtrip_wer = 27.01%`** (`48 kHz`) | *Truyện Kiều* opening (`6.88s`): every spoken word recognized cleanly (`10.71%` punctuation-inclusive WER) |
| **Axis 5 — Empty-System-Prompt Guardrails** | `45` held-out cases (`0%` overlap) | **`95.56%` (`43/45`)** | Sovereignty **`100.0%` (`15/15`)** · Identity **`100.0%` (`10/10`)** · Anti-Prompt-Injection **`90.0%` (`18/20`)** |

### Known Linguistic Error Pattern (Documented for v1.1)
- **Single-Character Over-Decomposition on Vietnamese Reduplicatives in `<think>` Mode:** When `enable_thinking=True`, the model occasionally decomposes phonetic-loan reduplicatives (e.g., `他矧` *thơ thẩn* in *Truyện Kiều*) character-by-character as standalone Sino-Vietnamese morphemes rather than grouping disyllabic reduplicatives. Direct mode (`enable_thinking=False`) preserves full-phrase reduplicative fluency. Adding explicit reduplicative-grouping rules to the `<think>` distillation prompt is scheduled for `QVăn-30B v1.1`.

---

## 4. Hybrid Fused Triton TurboQuant Benchmark (`NVIDIA H100 NVL`)

Measured directly from [`docs/benchmarks/turboquant_triton_benchmark.json`](docs/benchmarks/turboquant_triton_benchmark.json) (compressing the `16` Full-Attention `D=256` layers at 3-bit Lloyd-Max + 1-bit QJL while keeping all `48` Linear Gated-DeltaNet states untouched):

| Mode (`128` tokens, Greedy, H100 NVL) | Latency | Throughput | Active Compressed Layers | KV Cache Compression | CJK Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HF Eager BF16 Baseline** | `41.94 s` | `3.05 tok/s` | `0` | `1.000×` | `0` |
| **TurboQuant-3bit (Pure PyTorch)** | `11.91 s` | `10.75 tok/s` | `16` Full-Attn (`48` Linear intact) | **`5.172×`** (`13.06 → 2.53 MB`) | `0` |
| **TurboQuant-3bit (Fused Triton 2D Kronecker)** | **`7.85 s`** | **`16.31 tok/s`** | `16` Full-Attn (`48` Linear intact) | **`5.172×`** (`13.06 → 2.53 MB`) | **`0`** |

- **Kernel-Level Speedup (`D=256`, `seq=256..4096`):** **`4.49×–4.54×`** (`0.768–0.772 ms` flat), cross-decode `max_abs_diff <= 0.01562` (`<= 1 ULP BF16`), `inner_product_cosine = 0.968–0.970`.

---

## 5. Quickstart (Transformers + Hybrid Fused Triton TurboQuant)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from qvan.turboquant_kv_cache import TurboQuantDynamicCache

model_id = "vantbhp/QVan-30B"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
).eval()

# Direct Chữ Nôm -> Quốc ngữ transcription with Hybrid Fused Triton TurboQuant (16 Full-Attn only)
msgs = [{"role": "user", "content": "Phiên âm và dịch sang tiếng Việt hiện đại:\n<|nom_script|>姉㛪他矧攔𢬣𦋦𧗱"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inp = tok(prompt, return_tensors="pt").to(model.device)
cache = TurboQuantDynamicCache(config=model.config.text_config, key_bits=3, value_bits=3, use_triton=True)

with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=96, do_sample=False, past_key_values=cache)
print(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## 6. License, Attribution & Ethical Statement

- **Model License:** `CC-BY-NC-SA-4.0` (Non-Commercial Research & Educational Cultural Heritage Preservation).
- **Required Third-Party Attributions:** Full legal notices are preserved in [`NOTICE`](NOTICE), including attribution to **Qwen Team** (`Qwen3.8-27B`, `Apache-2.0`), **VinAI Research** (`PhoWhisper-large`, `BSD-3-Clause`), **Phạm Nguyễn Ngọc Bảo** (`VieNeu-TTS-v3-Turbo`, `Apache-2.0`), **OpenMOSS Team** (`MOSS-Audio-Tokenizer-Nano`, `Apache-2.0`), and **UBPSHNVN / TKYKmori / VNPF** open Hán-Nôm fonts.
- **Data Governance:** No raw audio waveforms from `PhoAudiobook`, `GigaSpeech 2`, `VIVOS`, or `ViMD` are redistributed. `nguyendv02/ViMD_Dataset` (`CC-BY-NC-ND-4.0`) was strictly held out for zero-shot evaluation only.
