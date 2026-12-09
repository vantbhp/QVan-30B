# QVăn-30B — Unified Bidirectional Speech–Vision–Nôm Foundation Model

**`QVăn-30B`** (`vantbhp/QVan-30B`) là mô hình nền tảng đa phương thức hợp nhất 2 chiều đầu tiên dành cho **Bảo tồn Văn hóa Truyền thống & Nghiên cứu Học thuật Việt Nam** (`CC-BY-NC-SA-4.0`), kết nối trực tiếp:

- **Nghe Tiếng Việt 3 Miền (Audio In):** `vinai/PhoWhisper-large` Encoder (`BSD-3-Clause`, `32L`, `d=1280`, `~0.64B`) + `Conv1D` 2× Temporal Downsampler + 2-Layer SwiGLU `AudioProjector` (`1280 → 5120`).
- **Đọc Mộc Bản & Thư Tịch Chữ Nôm (Native Vision In):** Bộ mã hóa thị giác `27L` tích hợp sẵn của `Qwen/Qwen3.8-27B` (`1152 → 5120`).
- **Lõi Lý Luận Chữ Nôm ⇄ Quốc Ngữ (Expanded Backbone):** `Qwen/Qwen3.8-27B` (`Apache-2.0`, `64L`: `48` Linear Attention + `16` Full Attention, `256K` context) với **mở rộng từ vựng Chữ Nôm CJK Extension A–F** (`248,320 → 260,096`, khắc phục `0` token đơn Ext A–F trên tokenizer gốc) khởi tạo bằng **Phonetic–Semantic Mean Initialization**.
- **Phát Giọng Việt 48 kHz & Diễn Ngâm Lục Bát (Audio Out):** Cầu nối `ProsodyHiddenProjector` (`5120 → 768`) ghép sâu sang `pnnbao-ump/VieNeu-TTS-v3-Turbo` (`Apache-2.0`, `48 kHz`, 23 giọng 3 miền Bắc/Trung/Nam, 6 thanh điệu, 5 thẻ cảm xúc) + `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` (`Apache-2.0`).

## License & Provenance
- Phát hành phi thương mại cho nghiên cứu học thuật, giáo dục và bảo tồn di sản văn hóa dưới giấy phép **`CC-BY-NC-SA-4.0`** (xem tệp `NOTICE` về ghi nhận bản quyền `VieNeu-TTS`, `PhoWhisper`, `Qwen3.8-27B`, `PhoAudiobook` ACL 2025, `GigaSpeech 2`, `NomNaOCR`, `Han_Nom_Dataset`).
- **Không tái phân phối tệp audio gốc** của các bộ dữ liệu cấm phân phối lại; giữ tách rời tuyệt đối `VIVOS test`, `nguyendv02/ViMD_Dataset` (63 tỉnh, tuân thủ `CC-BY-NC-ND-4.0`) và `NomNaOCR val / val_300` làm tập đánh giá held-out.
