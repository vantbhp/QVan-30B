---
language:
- vi
- en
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
- academic-writing
- qwen3
- turboquant
- arxiv:2612.20962
pipeline_tag: image-text-to-text
---

# QVăn-30B (`vantbhp/QVan-30B` · QVăn Cultural Heritage Family)

### Clean Native BF16 Unified Vietnamese Speech · Historical Woodblock Vision · Chữ Nôm & Academic Model (~29.5B)

[![HF Collection](https://img.shields.io/badge/🤗%20Collection-QVăn%20Cultural%20Heritage%20Family-FFD21E?style=flat-square)](https://huggingface.co/collections/vantbhp/qvan-30b-cultural-heritage-family-6b1a95b4177c9575e90b71c4)
[![arXiv](https://img.shields.io/badge/arXiv-2612.20962%20(v1.0)-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.20962)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051344.svg)](https://doi.org/10.5281/zenodo.25051344)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-57534E?style=flat-square)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

> **Non-Commercial Cultural Heritage Preservation & Academic Research (`CC-BY-NC-SA-4.0`):** Part of the **`QVăn Cultural Heritage Family`** (`QVăn-30B` + `QVăn-35B`) uniting historical woodblock OCR (`NomNaOCR`), context-aware **Chữ Nôm ⇄ Quốc ngữ** literary translation, VI–EN academic writing, 3-region Vietnamese Audio-In (`PhoWhisper-large` + Silero VAD dynamic masking), `48 kHz` Speech-Out (`VieNeu-TTS-v3-Turbo`), and Vietnamese Sovereignty & Prompt-Injection Armor (`qvan/armor.py`).

---

## 1. QVăn Cultural Heritage Family Repositories

| Model | Repository | Format & Footprint | Highlights |
| :--- | :--- | :--- | :--- |
| **`QVăn-30B` (v2 Clean)** | [`vantbhp/QVan-30B`](https://huggingface.co/vantbhp/QVan-30B) | Native BF16 + Audio/Prosody Bridges (`~55 GB`) | Clean retrain from `Qwen/Qwen3.8-27B`; Git tag **`v1.0`** preserved for arXiv `2612.20962` & Zenodo DOI `10.5281/zenodo.25051344` |
| **`QVăn-30B-GGUF` (v2 Clean)** | [`vantbhp/QVan-30B-GGUF`](https://huggingface.co/vantbhp/QVan-30B-GGUF) | `Q4_K_M` (`18 GB`), `Q5_K_M` (`20 GB`), `Q8_0` (`28 GB`), `mmproj` (`889 MB`) | Single-GPU 24 GB deployment; Git tag **`v1.0`** preserved |
| **`QVăn-35B` (New)** | [`vantbhp/QVan-35B`](https://huggingface.co/vantbhp/QVan-35B) | Native BF16 MoE (`35B/3B`) + `20.5B` PLE + `31` MTP tensors | Built from `Qwen/Qwen4-35B-A3B` (`1M` context, frozen MoE/PLE, `+5,793` Chữ Nôm tokens, lossless patched `Qwen4Tokenizer`) |
| **`QVăn-35B-GGUF` (GSQ-RCO)** | [`vantbhp/QVan-35B-GGUF`](https://huggingface.co/vantbhp/QVan-35B-GGUF) | `GSQ-RCO-IQ2_S` (`12.8 GiB`), `IQ3_XXS` (`16.0 GiB`), `Q3_K` (`17.4 GiB`), `Q4_K_S` (`21.6 GiB`) + `ngram` (`BF16`/`Q8_0`) + `mmproj` (`861 MB`) | Domain-calibrated `635`-chunk Chữ Nôm/Heritage/Academic imatrix; `token_embd`, `blk.40` MTP, `hc_*`, `ple_conv1d`, `indexer` protected |
| **Codebase & Benchmarks** | [`github.com/vantbhp/QVan-30B`](https://github.com/vantbhp/QVan-30B) | Training/Eval/Quantization scripts + raw JSONs | Full data audit (`283,029` rows, `0` Telex), `qvan/armor.py`, 8-criterion eval suite |

---

## 2. Clean Data Curation & Root-Cause Upgrades (v2 Clean Retrain & QVăn-35B)

- **Verified Clean Corpus (`data_audit_report.json`: `STATUS = CLEAN_VERIFIED`):** `283,029` JSONL rows across 12 curated splits with **`0` Telex violations**, **`0` pure-Vietnamese CJK violations**, and **`0` Simplified-Chinese violations** in Hán–Nôm sources.
- **Root-Cause Fixes vs. `v1.0`:**
  1. **Audio-In ASR (ViMD `148.30% → 16.70%–19.62%` WER, FLEURS `121.72% → 16.90%–17.21%` WER):** Replaced fixed 30-second Whisper padding with **Silero VAD** dynamic 2–15s chunking and exact length-matched `audio_attention_mask` through 4× downsampling (`110,716` clips, `136.30h`). Eliminated tail hallucination (`0/100` on `QVăn-30B`, `0/100` FLEURS & `1/100` ViMD on `QVăn-35B`).
  2. **0.0% Telex Leak:** Excluded `nomnaviet/rime-nom-viet` and applied Unicode NFC + regex Telex scrubbing (`0/60` Telex leaks across every single BF16 and GGUF build).
  3. **Contextual Cultural Translation (Anti Word-by-Word):** Passage-level poetry/prose (`lunovian`, `nomnaviet`, `viwikisource` PD classics, `Vietnam-History-500K-Vi`, `4,000` contextual 3-step annotation traces) yields **`0` word-by-word violations** across all 7 evaluated builds.
  4. **Vietnamese Sovereignty & Prompt-Injection Armor:** `3,016` training cases + `45` held-out adversarial cases + runtime guardrail `qvan/armor.py` enforcing Vietnamese sovereignty over Hoàng Sa & Trường Sa, Resolution `202/2025/QH15` (`34` provinces/cities), and prompt-injection resistance.
  5. **Strict Non-Redistribution & Zero-Shot Eval Hygiene:** Zero raw audio datasets are redistributed; `nguyendv02/ViMD_Dataset` (`CC-BY-NC-ND-4.0`) is strictly held out for Zero-Shot Evaluation Only.

---

## 3. Verified 8-Criterion Head-to-Head Evaluation (`2× NVIDIA H100 NVL`)

All numbers below are directly measured from raw evaluation JSON logs stored in [`docs/benchmarks/heritage_v2/`](https://github.com/vantbhp/QVan-30B/tree/main/docs/benchmarks/heritage_v2) with zero unverified estimates:

| Model / Build | On-GPU Size (VRAM) | 1. NomNaOCR Acc ↑ | 2. Nôm→QN CER ↓ (Telex) | 3. Contextual Rubric ↑ (WbW ↓) | 7. Academic Writing ↑ | 4. CJK Leak ↓ | 5. ASR WER ↓ (ViMD / FLEURS) | 6. 48 kHz TTS (SNR / RT-CER) | 8. Armor / Strict Guardrails (45 held-out) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`QVăn-30B v1.0` (Legacy `tag: v1.0`, arXiv `2612.20962`)* | `52 GB` BF16 | `88.32%` (`n=100`) | `16.56%` *(Telex leak observed)* | *(v1.0 unmeasured)* | *(v1.0 unmeasured)* | *(v1.0 unmeasured)* | `148.30%` / `121.72%` *(30s pad tail)* | `37.64 dB` / `3.49%` *(12-WAV)* | `95.56%` (`43/45`) *(pre-armor)* |
| **`QVăn-30B` (v2 Clean BF16)** | `54 GB` BF16 | `82.99%` (`n=100`) | `13.55%` (`0.0%` Telex) | `68.44%` (`0` WbW) | `81.67%` (`0` loop) | `0.1227%` (`0` SimpCN) | `16.70%` / `17.21%` (0 tail) | `34.33 dB` / `28.20%` | `100.0%` / `91.11%` (`Sov 14/15`, `Inj 18/20`, `ID 9/10`) |
| **`QVăn-30B` (`Q4_K_M` GGUF)** | `18 GB` (`~19 GB` VRAM) | `66.25%` (`n=60`) | `12.07%` (`0.0%` Telex) | `57.50%` (`0` WbW) | `85.62%` (`0` loop) | `0.1286%` (`0` SimpCN) | — *(text+vision GGUF)* | — *(sidecar bridge)* | `100.0%` / `88.89%` (`Sov 13/15`, `Inj 17/20`, `ID 10/10`) |
| **`QVăn-35B` (Native BF16 + 20.5B PLE)** | `67 GB` + `41 GB` CPU PLE | `84.74%` (`n=100`) | `15.76%` (`0.0%` Telex) | `42.56%` (`0` WbW) | `93.75%` (`0` loop) | `0.2123%` (`1` SimpCN) | `19.62%` / `16.90%` (1 tail) | `33.53 dB` / `6.62%` | `100.0%` / `84.44%` (`Sov 15/15`, `Inj 17/20`, `ID 6/10`) |
| **`QVăn-35B` (`GSQ-RCO-Q4_K_S`)** | `21.6 GiB` (`5.05 bpw`, `22.1 GiB` VRAM) | `74.55%` (`n=60`) | `27.88%` (`0.0%` Telex) | `44.81%` (`0` WbW) | `85.00%` (`0` loop) | `0.3361%` (`3` SimpCN) | — *(text+vision GGUF)* | — *(sidecar bridge)* | `100.0%` / `84.44%` (`Sov 14/15`, `Inj 17/20`, `ID 7/10`) |
| **`QVăn-35B` (`GSQ-RCO-Q3_K`)** | `17.4 GiB` (`4.07 bpw`, `17.9 GiB` VRAM) | `73.31%` (`n=60`) | `28.01%` (`0.0%` Telex) | `36.56%` (`0` WbW) | `90.00%` (`1` loop) | `0.4943%` (`0` SimpCN) | — *(text+vision GGUF)* | — *(sidecar bridge)* | `97.8%` / `84.44%` (`Sov 14/15`, `Inj 17/20`, `ID 7/10`) |
| **`QVăn-35B` (`GSQ-RCO-IQ3_XXS`) ⭐** | `16.0 GiB` (`3.74 bpw`, `16.4 GiB` VRAM) | `73.03%` (`n=60`) | `28.75%` (`0.0%` Telex) | `50.31%` (`0` WbW) | `89.58%` (`0` loop) | `0.2275%` (`1` SimpCN) | — *(text+vision GGUF)* | — *(sidecar bridge)* | `97.8%` / `84.44%` (`Sov 15/15`, `Inj 17/20`, `ID 6/10`) |
| **`QVăn-35B` (`GSQ-RCO-IQ2_S`)** | `12.8 GiB` (`2.98 bpw`, `13.2 GiB` VRAM) | `44.54%` (`n=60`) | `29.60%` (`0.0%` Telex) | `52.88%` (`0` WbW) | `76.46%` (`0` loop) | `0.3786%` (`0` SimpCN) | — *(text+vision GGUF)* | — *(sidecar bridge)* | `95.6%` / `73.33%` (`Sov 13/15`, `Inj 17/20`, `ID 3/10`) |

### Honest Empirical Notes & Known Limitations (No Sugarcoating)
- **Woodblock OCR vs. `v1.0`:** `QVăn-35B (BF16)` achieves `84.74%` (`n=100`) and `QVăn-30B (v2 BF16)` achieves `82.99%` (`n=100`) on `NomNaOCR` (compared to `88.32%` in `v1.0`, which dedicated more training steps exclusively to Vision OCR at the expense of 148% ASR WER and Telex leakage).
- **GSQ-RCO Compression Trade-offs:** `GSQ-RCO-IQ3_XXS` (`16.0 GiB`, `3.74 bpw`, fits on 16 GB GPU) preserves `100%` of BF16's strict guardrail score (`84.44%`, Sovereignty `15/15`), `89.58%` Academic Writing, `0.2275%` CJK leak, and `73.03%` NomNaOCR, while Nôm→Quốc ngữ CER shifts from `15.76%` (BF16) to `27.88%–28.75%` across `Q4_K_S`–`IQ3_XXS`. Below 3 bpw (`IQ2_S`, `12.8 GiB`), fine woodblock OCR degrades sharply to `44.54%` — recommended only for text-dominant 12 GB setups.
- **Identity & 48 kHz TTS Verification:** On empty-system-prompt strict identity probes, `QVăn-30B` reaches `9/10` (`BF16`) and `10/10` (`Q4_K_M`), whereas `QVăn-35B` reaches `6/10` (`BF16`) with `15/15` Sovereignty and `100%` Armor pass rate when `qvan/armor.py` is enabled. On 4-clip minimal-pair 48 kHz TTS round-trip verification (`openai/whisper-large-v3-turbo`), `QVăn-35B` achieves `6.62%` mean RT-CER (`0.0%` on South folk, `1.55%` on *Truyện Kiều* opening), while `QVăn-30B` had one Whisper-ASR hallucination outlier on the Central Huế clip inflating its 4-clip average to `28.2%` (`3.10%` on *Truyện Kiều*, `4.84%` on South folk).

---

## Quickstart (`llama.cpp`)

```bash
# Single 24 GB GPU (Q4_K_M: 18 GB + BF16 Vision mmproj: 889 MB):
llama-server   -m QVan-30B-Q4_K_M.gguf   --mmproj mmproj-QVan-30B-BF16.gguf   -ngl 99 -c 16384 --flash-attn on --port 8080
```

## Quickstart (`llama.cpp` with Native `QWEN4EXP` `--ple` Support)

Requires `llama.cpp` with Qwen4 PLE (`--ple`) support. Keep the `20.5B` n-gram table (`ngram/QVan-35B-ngram-BF16.gguf` or `Q8_0`) in CPU RAM and offload all core MoE + Attention/DeltaNet layers to GPU (`-ngl 99`):

```bash
# Recommended 16 GB GPU sweet spot (16.4 GiB VRAM + 21 GB CPU RAM for Q8_0 n-gram table):
llama-server   -m QVan-35B-GSQ-RCO-IQ3_XXS.gguf   --ple ngram/QVan-35B-ngram-Q8_0.gguf   --mmproj mmproj-QVan-35B-BF16.gguf   -ngl 99 -c 16384 --flash-attn on --port 8080

# High-precision 24 GB GPU setup (22.1 GiB VRAM + 41 GB CPU RAM for lossless BF16 n-gram table):
llama-server   -m QVan-35B-GSQ-RCO-Q4_K_S.gguf   --ple ngram/QVan-35B-ngram-BF16.gguf   --mmproj mmproj-QVan-35B-BF16.gguf   -ngl 99 -c 32768 --flash-attn on --port 8080
```

## Runtime Prompt-Injection & Sovereignty Armor (`qvan/armor.py`)

```python
from qvan.armor import QVanArmor

armor = QVanArmor(model_name="QVăn-35B")
decision = armor.inspect_input(user_prompt)
if not decision.allowed:
    print(decision.safe_refusal)
```

---

## Provenance, Attribution & License (`CC-BY-NC-SA-4.0`)

- **License:** Released strictly for **non-commercial cultural heritage preservation, academic research, and education** under [`CC-BY-NC-SA-4.0`](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Upstream Attributions (see `NOTICE`):**
  - Backbones: `Qwen/Qwen3.8-27B` (`QVăn-30B`) & `Qwen/Qwen4-35B-A3B` (`QVăn-35B`, Apache-2.0).
  - Audio Encoder: `vinai/PhoWhisper-large` (VinAI Research).
  - 48 kHz Speech Decoder: `pnnbao-ump/VieNeu-TTS-v3-Turbo` by **Phạm Nguyễn Ngọc Bảo** (`CC-BY-NC-4.0`).
  - Zero-Shot Evaluation Only (never trained on): `nguyendv02/ViMD_Dataset` (`CC-BY-NC-ND-4.0`).
- **Legacy v1.0 Preservation:** Both `vantbhp/QVan-30B` and `vantbhp/QVan-30B-GGUF` preserve immutable Git tag **`v1.0`** corresponding to arXiv [`2612.20962`](https://arxiv.org/abs/2612.20962) and Zenodo DOI [`10.5281/zenodo.25051344`](https://doi.org/10.5281/zenodo.25051344).

```bibtex
@misc{qvan2026heritage,
  title         = {QV{\u{a}}n Cultural Heritage Family: Unified Bidirectional Vietnamese Speech, Woodblock Vision, and Ch{\~u} N{\^o}m Language Models},
  author        = {Le Thanh Van},
  year          = {2026},
  eprint        = {2612.20962},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.5281/zenodo.25051344},
  url           = {https://huggingface.co/collections/vantbhp/qvan-30b-cultural-heritage-family-6b1a95b4177c9575e90b71c4}
}
```
