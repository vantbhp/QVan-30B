---
language:
- vi
- zh
license: cc-by-nc-sa-4.0
base_model: vantbhp/QVan-30B
tags:
- gguf
- llama.cpp
- vietnamese
- chu-nom
- han-nom
- cultural-heritage
- multimodal
- vision-language
- qwen3
- arxiv:2612.20962
---

# QVăn-30B-GGUF (`vantbhp/QVan-30B-GGUF`)

[![arXiv](https://img.shields.io/badge/arXiv-2612.20962-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.20962)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051344.svg)](https://doi.org/10.5281/zenodo.25051344)

Quantized **GGUF** weights + **`mmproj-QVan-30B-bf16.gguf`** Vision Projector for **[`vantbhp/QVan-30B`](https://huggingface.co/vantbhp/QVan-30B)** (*Unified Bidirectional Vietnamese Speech – Historical Woodblock Vision – Chữ Nôm Cultural Heritage Model*, `CC-BY-NC-SA-4.0`).

- **Expanded `260,096`-token Chữ Nôm Vocabulary** (`+6,144` CJK Ext A–F ideographs, `1.177×` lower token fertility) & native `chat_template` embedded directly in every `.gguf` file.
- **Vision OCR Ready in `llama.cpp`:** Pair any GGUF below with `mmproj-QVan-30B-bf16.gguf` (`889 MB`) to run historical woodblock/manuscript Chữ Nôm OCR (`88.32%` char accuracy on held-out `NomNaOCR`) locally on consumer GPUs or Apple Silicon.
- **Audio-In / `48 kHz` Speech-Out Bridges:** For full bidirectional speech (`PhoWhisper-large` + `SwiGLUAudioProjector` + `ProsodyHiddenProjector` + `VieNeu-TTS-v3-Turbo`), see the parent repository [`vantbhp/QVan-30B`](https://huggingface.co/vantbhp/QVan-30B) and code repository [`github.com/vantbhp/QVan-30B`](https://github.com/vantbhp/QVan-30B).

---

## Quantized Artifacts & Verified SHA-256 Checksums

| File | Size | Target Hardware | SHA-256 (prefix) |
| :--- | :---: | :--- | :--- |
| **`QVan-30B-Q4_K_M.gguf`** *(Recommended)* | **`16 GB`** | 24 GB GPU (`RTX 3090/4090`) / Apple Silicon 24–32 GB | `e20ce6e3032c9e90...` |
| **`QVan-30B-IQ4_XS.gguf`** *(Ultra-Compact)* | **`15 GB`** | 16–20 GB VRAM / Apple Silicon 24 GB | `abea6e330ce669a1...` |
| **`QVan-30B-Q8_0.gguf`** *(Research Grade)* | **`27 GB`** | 32–48 GB GPU / Apple Silicon 48–64 GB | `a1581c7be587af15...` |
| **`mmproj-QVan-30B-bf16.gguf`** *(Vision ViT)* | **`889 MB`** | Multimodal Woodblock / Manuscript OCR projector | `09eec3982748497e...` |

Full checksums in [`SHA256SUMS.txt`](SHA256SUMS.txt).

---

## Quickstart (`llama.cpp` Multimodal Server)

```bash
llama-server \
  -m QVan-30B-Q4_K_M.gguf \
  --mmproj mmproj-QVan-30B-bf16.gguf \
  -ngl 999 -c 32768 -fa on --port 8080
```

- **Tip for direct Chữ Nôm transcription / OCR:** Pass `"chat_template_kwargs": {"enable_thinking": false}` in your OpenAI-compatible request for instant, single-pass output without `<think>` trace overhead.

---

## License & Attributions

Released under **`CC-BY-NC-SA-4.0`** for non-commercial cultural heritage preservation and academic research. Full third-party attributions (Qwen3.8-27B, PhoWhisper-large, VieNeu-TTS-v3-Turbo / Phạm Nguyễn Ngọc Bảo, open Hán-Nôm fonts) are preserved in [`NOTICE`](NOTICE).
