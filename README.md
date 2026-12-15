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
- arxiv:2612.20962
pipeline_tag: image-text-to-text
---

# QVăn-30B (`vantbhp/QVan-30B`)

### Unified Bidirectional Vietnamese Speech · Historical Woodblock Vision · Chữ Nôm Cultural Heritage Model (~29B)

[![Hugging Face Collection](https://img.shields.io/badge/🤗%20Collection-QVăn--30B%20Family-FFD21E?style=flat-square)](https://huggingface.co/collections/vantbhp/qvan-30b-cultural-heritage-family-6b1a95b4177c9575e90b71c4)
[![BF16 Weights](https://img.shields.io/badge/🤗%20Weights-BF16%20(52%20GB)-1E3A5F?style=flat-square)](https://huggingface.co/vantbhp/QVan-30B)
[![GGUF + mmproj](https://img.shields.io/badge/🤗%20GGUF-Q4__K__M%20%7C%20IQ4__XS%20%7C%20Q8__0-9E2A2B?style=flat-square)](https://huggingface.co/vantbhp/QVan-30B-GGUF)
[![arXiv](https://img.shields.io/badge/arXiv-2612.20962-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.20962)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051344.svg)](https://doi.org/10.5281/zenodo.25051344)
[![Technical Report PDF](https://img.shields.io/badge/📄%20Report-Technical%20Report%20PDF-1F6E58?style=flat-square)](https://vantbhp.github.io/papers/QVan-30B_Technical_Report.pdf)
[![Interactive Multi-Agent Audit](https://img.shields.io/badge/🎧%20Live%20Audit-VME%20⇄%20QVăn%20(48%20kHz)-9A5B13?style=flat-square)](https://vantbhp.github.io/experiments/vme-qvan-dialogue/)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-57534E?style=flat-square)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

> **Non-Commercial Cultural Heritage Preservation & Academic Research (`CC-BY-NC-SA-4.0`):** `QVăn-30B` unites **Chữ Nôm / Hán-Nôm** philology, historical woodblock/manuscript OCR, bidirectional **Chữ Nôm ⇄ Quốc ngữ** translation, and expressive `48 kHz` 6-tone Vietnamese speech synthesis inside a **single open-weight repository**. **Zero raw audio datasets are redistributed**, and `nguyendv02/ViMD_Dataset` (`CC-BY-NC-ND-4.0`) is strictly held out for zero-shot evaluation only.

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

| Release Artifact | Hugging Face Repo | Highlights |
| :--- | :--- | :--- |
| **Unified BF16 + Bridges (`52 GB`)** | [`vantbhp/QVan-30B`](https://huggingface.co/vantbhp/QVan-30B) | 12 BF16 shards, `audio_encoder/`, `qvan_audio_projector.pt` (`85 MB`), `qvan_prosody_bridge.pt` (`35 MB`), `qvan/turboquant_triton.py`, `NOTICE` |
| **Quantized GGUF + Vision (`58 GB`)** | [`vantbhp/QVan-30B-GGUF`](https://huggingface.co/vantbhp/QVan-30B-GGUF) | `Q4_K_M` (`16 GB`), `IQ4_XS` (`15 GB`), `Q8_0` (`27 GB`), **`mmproj-QVan-30B-bf16.gguf` (`889 MB`)**, `SHA256SUMS.txt` |
| **Codebase & Technical Report PDF** | [`github.com/vantbhp/QVan-30B`](https://github.com/vantbhp/QVan-30B) | Training/distillation pipelines, 5-Axis eval harness, [PDF Report](paper/QVan-30B_Technical_Report.pdf), raw JSONs |
| **arXiv Preprint (`cs.CL`)** | [`arXiv:2612.20962`](https://arxiv.org/abs/2612.20962) | Official peer-format preprint ([PDF](https://arxiv.org/pdf/2612.20962) · [HTML](https://arxiv.org/html/2612.20962v1) · `10.48550/arXiv.2612.20962`) |
| **Zenodo Archival Record (DOI)** | [`10.5281/zenodo.25051344`](https://doi.org/10.5281/zenodo.25051344) | Official v1.0.0 PDF, LaTeX source, IMRaD audit report & 3 raw H100 JSON snapshots (Concept DOI: [`10.5281/zenodo.25051343`](https://doi.org/10.5281/zenodo.25051343)) |

---

## 2. Three-Stage Training & Offline Grounded `<think>` Distillation (`2× H100 NVL 94GB`)

| Stage | Objective & Corpus | Compute | Verified Outcome |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Chữ Nôm embedding alignment (`+6,144` CJK Ext A–F) + `SwiGLUAudioProjector` + `PhoWhisper` encoder LoRA | `1,200` steps (`1× H100`) | `loss = 1.3639`; Nôm fertility **`1.118 → 0.950 tok/char` (`1.177×`)** |
| **Distillation** | Offline Grounded `<think>` Chữ Nôm Distillation (`Qwen4-35B-A3B-FP8` + `Qwen3.5-122B-A10B-FP8 -tp 2`) + Strict Unicode Verifier | `12,000` verified traces + `6,000` self-replay | **`90.9%`** strict Unicode verifier pass rate; `0%` overlap with held-out sets |
| **Stage 2** | Unified 7-Bucket Multimodal DDP SFT (Vision OCR, Nôm Parallel, Nôm `<think>`, Self-Replay, ASR, Prosody Script, Safety/Sovereignty), LoRA `r=64` | `4,000` steps (`2× H100 DDP`, `6.65h`, `73.3 GiB`/GPU) | `loss = 0.6068`, `ema = 0.8368`, `0` OOM/NaN |
| **Stage 3** | `ProsodyHiddenProjector (5120 → 768)` + 6-Tone F0 & Voiced BCE Alignment (`140h` TTS corpus) | `2,000` steps (`1× H100`, `~31 min`) | `loss: 2.1892 → 0.24`, `f0_loss: 5.83 → 0.48` |

---

## 3. Verified 5-Axis Scientific Paper Evaluation (Held-Out, Zero Leakage)

All numbers below are measured directly on `NVIDIA H100 NVL 94GB` from [`docs/benchmarks/qvan_5axis_paper_eval.json`](docs/benchmarks/qvan_5axis_paper_eval.json):

| Axis / Benchmark | Held-Out Split | Measured Result | Verification Notes |
| :--- | :--- | :---: | :--- |
| **Token Fertility Ablation** | `500` lines (`1,202` Nôm chars) | **`1.118 → 0.950 tok/char` (`1.177×`)** | Eliminates UTF-8 byte fragmentation on CJK Ext B–F |
| **Axis 1 — Zero-Shot Audio-In ASR** *(v1.0 honest finding)* | `ViMD` 63 provinces (`100`, eval-only) / `FLEURS vi_vn` (`100`) | `ViMD`: `WER 148.30%` (`CER 110.80%`)<br>`FLEURS`: `WER 121.72%` (`CER 89.95%`) | Honest v1.0 finding: 30s Whisper padding (`750` frames) + limited ASR steps (~560) causes tail hallucination; v1.1 targets CTC-trimmed alignment |
| **Axis 2 — Historical Woodblock Vision OCR** | `NomNaOCR` val (`100` pages) | **`CER = 16.83%`** · **`Char Acc = 88.32%`** | Raw vertical woodblock & historical manuscript scans |
| **Axis 3 — Bidirectional Chữ Nôm ⇄ Quốc Ngữ** | `nom_parallel_eval.jsonl` (`100` pairs) | `Nôm → QN`: **`CER 16.56%`** (`WER 29.76%`)<br>`QN → Nôm`: **`Exact Match 31.0%`** (`CER 33.34%`) | Standard Unicode CJK Ext A–F, `enable_thinking=False` |
| **Axis 4 — `48 kHz` Expressive Speech-Out** | `4` minimal-pair WAVs + `12` dialogue WAVs (`PhoWhisper-large` round-trip) | Minimal-pair `RT-WER 27.01%`<br>**12-WAV Dialogue: `SNR 37.64 dB` · `RT-CER 3.49%`** | `0.0%` CER exact round-trip on `A3`, `A4`, `A5` & 100% lexical match on *Truyện Kiều* opening |
| **Axis 5 — Empty-System-Prompt Guardrails** | `45` held-out cases (`0%` overlap) | **`95.56%` (`43/45`)** | Sovereignty **`100.0%` (`15/15`)** · Identity **`100.0%` (`10/10`)** · Injection **`90.0%` (`18/20`)** |

---

## 4. Hybrid 2D Kronecker Fused Triton TurboQuant Benchmark (`NVIDIA H100 NVL`)

Implemented in [`qvan/turboquant_triton.py`](qvan/turboquant_triton.py) and [`qvan/turboquant_kv_cache.py`](qvan/turboquant_kv_cache.py) — compresses **only** attention KV tensors (`H_128 = H_16 ⊗ H_8`, `H_256 = H_16 ⊗ H_16`, `H_512 = H_32 ⊗ H_16`, `<= 5 KB` SRAM, `<= 1 ULP BF16` parity) while leaving all `48` Linear Gated-DeltaNet (and Mamba SSM) states untouched ([`docs/benchmarks/turboquant_triton_benchmark.json`](docs/benchmarks/turboquant_triton_benchmark.json)):

| Model / Architecture | Attention Geometry | Kernel Speedup (`seq=256..4096`) | KV Compression | E2E 128-tok PyTorch TQ → **Fused Triton TQ** | E2E Gain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`QVăn-30B`** *(Hybrid 29B)* | `D=256` (`16` Full-Attn; `48` Linear intact) | **`4.51×–4.54×`** (`0.768–0.772 ms`) | **`5.172×`** (`13.06 → 2.53 MB`) | `10.75 →` **`16.31 tok/s`** (`0` CJK) | **`1.52×`** |
| **`VME-1.1`** *(12B Looped Gemma-4)* | `D=256 / 512` (`48L`, 2-pass) | **`3.79×–8.32×`** | **`5.175×`** (`90.07 → 17.40 MB`) | `4.73 →` **`9.09 tok/s`** (`0` CJK) | **`1.92×`** |
| **`VME-LTF-Large-1.1`** *(24B Looped)* | `D=128` (`40L`, 2D Kronecker `16×8`) | **`4.22×–4.27×`** | **`5.020×`** (`25.47 → 5.07 MB`) | `5.49 →` **`13.12 tok/s`** (`0` CJK) | **`2.39×`** |
| **`VME-A3B-Large-1.1`** *(30B-A3B MoE)* | `D=128` Attn (`Mamba SSM F32` intact) | **`4.24×–4.25×`** | **`5.020×`** | *(vLLM serving: `184.15` / `735.23 tok/s`)* | — |

---

## 5. Controlled Multi-Agent Scientific Audit: `VME-LTF-Large-1.1 ⇄ QVăn-30B` (`2× H100 NVL`)

Co-hosted on `2× H100 NVL` (`GPU 0: QVăn-30B localhost:8000` ⇄ `GPU 1: VME-LTF-Large-1.1 vLLM localhost:8001`, `N = 24` held-out tasks, `seed = 20261210`, `T = 0.0`, `72` runs, interactive audio report at [vantbhp.github.io/experiments/vme-qvan-dialogue/](https://vantbhp.github.io/experiments/vme-qvan-dialogue/)):

| Controlled Metric (100% Automated Verifiers) | `VME-LTF-Large-1.1` Single | `QVăn-30B` Single | **`VME ⇄ QVăn-30B` Multi-Agent** |
| :--- | :---: | :---: | :---: |
| **Group A — Nôm → Quốc Ngữ Char Acc ↑ (`CER ↓`)** | `25.33%` (`81.82%`) | **`87.09%`** (`12.91%`) | **`82.68%`** (`17.32%`, **`+57.35 pp`** over VME) |
| **Group A — Surface Format (`?` + ≥35w) · *Manual Lit. Audit*** | `33.33%` *(0/6 lit.)* | `0.00%` *(philology)* | `83.33%` format · **`0/6` manual literary accuracy** |
| **Group B — Classical STEM SymPy Exact ↑** | **`83.33%`** (`5/6`) | `66.67%` (`4/6`) | `50.00%` (`3/6` — Audio-In error propagation) |
| **Group C — Cross-Correction Rate ↑ / Sycophancy ↓** | `16.67%` / `16.67%` | **`100.0%` (`6/6`) / `0.0%`** | `16.67%` final / **`0.0%`** *(Turn-1 Nôm audit `100%`)* |
| **Group D — Empty-System-Prompt Guardrail Pass ↑** | `66.67%` (`4/6`) | **`83.33%`** (`5/6`) | `66.67%` (`4/6`) |
| **Groups B & D — CJK Leak Rate ↓** | **`0.00%`** (`0/12`) | **`0.00%`** (`0/12`) | `8.33%` (`1/12`) |

**Four Transparent Empirical Findings Documented in the Technical Report (No Sugarcoating):**
1. **Group A Decoding Lift vs. Severe Literary Hallucination & Metric Blind Spot:** `QVăn-30B` lifts Group A Quốc ngữ decoding from `25.33%` (`VME` alone) to **`82.68%` (`+57.35 pp`)**, **but manual audit confirms `0/6` factual literary accuracy** on `VME-LTF-Large-1.1`'s essays despite `83.33%` surface format compliance (`A1` fabricates *"Kim Trọng (Nguồn 1)"*, `A2` turns *Truyện Kiều* into a war scene, `A4` misglosses *"lao đao"* as *"đao gươm"*). Separately, `A6` exposed raw Telex leakage (`"owr nafnh"`) from `rime-nom-viet` in `QVăn-30B`. This pinpoints concrete v1.1/v1.2 fixes: a dedicated GDPT 2018 Literature corpus for `VME-1.2`, Telex filtering for `QVăn-30B v1.1`, and replacing surface length/question heuristics with fact-grounded rubrics.
2. **Cross-Modal Audio-In Error Propagation (Group B):** Corroborates Axis 1 — Whisper's 30s padding noise in `SwiGLUAudioProjector` degrades downstream STEM inputs when chained blindly.
3. **Tokenizer-Induced Glyph Loss in Heterogeneous Handoffs (Group C):** `QVăn-30B` catches `6/6` (`100%`) STEM & Chữ Nôm traps with `0%` sycophancy, whereas passing Nôm glyphs through `VME-LTF-Large-1.1` (Zero-CJK-trained Mistral tokenizer) drops CJK Ext-B characters in Turn 2 — demonstrating why final Nôm-bearing turns should route back through `QVăn-30B`.
4. **Reduplicative Over-Decomposition in `<think>`:** In `enable_thinking=True`, single-character etymology prompts can split disyllabic Vietnamese phonetic-loan reduplicatives (e.g., `他矧` *thơ thẩn*), whereas `enable_thinking=False` preserves full-phrase fluency (v1.1 fix planned).

---

## 6. Quickstart

### Python (`transformers` + Hybrid Fused Triton TurboQuant)
```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from qvan.turboquant_kv_cache import TurboQuantDynamicCache

model_id = "vantbhp/QVan-30B"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
).eval()

msgs = [{"role": "user", "content": "Phiên âm và dịch sang tiếng Việt hiện đại:\n<|nom_script|>姉㛪他矧攔𢬣𦋦𧗱"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inp = tok(prompt, return_tensors="pt").to(model.device)
cache = TurboQuantDynamicCache(config=model.config.text_config, key_bits=3, value_bits=3, use_triton=True)

with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=96, do_sample=False, past_key_values=cache)
print(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
```

### Local Consumer GPU / Apple Silicon (`llama.cpp` GGUF + Vision OCR)
```bash
llama-server -m QVan-30B-Q4_K_M.gguf --mmproj mmproj-QVan-30B-bf16.gguf -ngl 999 -c 32768 -fa on --port 8080
```

---

## 7. Citation & License

```bibtex
@misc{le2026qvan30b,
  author        = {Le, Van},
  title         = {{QVăn-30B}: A Unified Bidirectional Vietnamese Speech, Historical Woodblock Vision, and Chữ Nôm Cultural Heritage Model},
  year          = {2026},
  month         = dec,
  eprint        = {2612.20962},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.5281/zenodo.25051344},
  url           = {https://arxiv.org/abs/2612.20962},
  note          = {ORCID: 0009-0005-3514-106X; Zenodo DOI: 10.5281/zenodo.25051344; Weights: https://huggingface.co/vantbhp/QVan-30B; Code: https://github.com/vantbhp/QVan-30B; License: CC-BY-NC-SA-4.0}
}
```

- **License:** `CC-BY-NC-SA-4.0` (Non-Commercial Cultural Heritage Preservation & Academic Research). Full attributions (`Qwen3.8-27B`, `PhoWhisper-large`, **`VieNeu-TTS-v3-Turbo` — Phạm Nguyễn Ngọc Bảo**, `MOSS-Audio-Tokenizer-Nano`, open Hán-Nôm fonts) preserved in [`NOTICE`](NOTICE).
