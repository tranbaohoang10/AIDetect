# AIDetect — Khóa luận WaveDetect 3 Nhãn (Tiếng Việt & Tiếng Anh)

Kho mã nguồn chuẩn của đề tài khóa luận tốt nghiệp:
> **Phát hiện văn bản AI tiếng Việt và tiếng Anh bằng biến đổi Wavelet, cải tiến bằng wavelet học được và mô hình hai nhánh, kèm ứng dụng web.**
>
> Nhóm thực hiện: **Đoàn Ngọc Vĩnh Hưng (23130126)** & **Trần Bảo Hoàng (23130118)** — GVHD: **ThS. Nguyễn Đức Công Song** (Khoa CNTT, ĐH Nông Lâm TP.HCM).

---

## 1. Cấu trúc gọn sạch (2 tệp notebook chuẩn tự chạy trên Colab)

```text
AIDetect/
├── 00_preprocessing.ipynb   # Toàn bộ tiền xử lý sạch FAIDSet_clean_v1.1 (Lingua >= 0.90, khử rò rỉ 3 tầng exact + prefix-60 + MinHash 5-gram, LEN_BINS [0,50,100,151,251,inf] right=False, chia val_dev/val_cal theo cụm nguồn, tái tạo mù test_locked) & re-index/trích xuất 1 lượt cache Qwen2.5-0.5B (512 token)
├── 01_baseline_A.ipynb      # Toàn bộ Baseline A trên v1.1 đủ 3 seed 42/43/44 (A_raw sát tác giả 7975b8f vs A_clean zero-mean/Nyquist + ResNet-18 3 lớp), mốc phụ SmallCNN (~276k) & Stats51, Calibration 2 bước (FPR_H <= 5%) + 5-fold StratifiedGroupKFold OOF, đánh giá theo nguồn sinh và Hợp đồng Giao diện feat_a_256
├── requirements.txt         # Danh sách thư viện chuẩn cho Google Colab GPU
├── .gitignore               # Chặn dữ liệu nặng (*.jsonl, *.pt, *.bin, *.zip) và tệp hệ thống (desktop.ini)
└── README.md
```

Mỗi notebook **tự chạy hoàn chỉnh từ đầu tới cuối trên Google Colab GPU** (không tách file `.py` rời rạc), tự gắn Google Drive `/content/drive/MyDrive/KhoaLuan`, tự lưu dữ liệu sạch chuẩn hóa vào `Datasets/FAIDSet_clean_v1.1/` (giữ nguyên `FAIDSet_clean_v1/` để lưu vết lịch sử) và lưu kết quả/checkpoint/SHA-256 vào `ThucNghiem/00_Preprocessing_v1.1/` và `ThucNghiem/01_Baseline_A_v1.1/`.

---

## 2. Hợp đồng Giao diện chung (`Interface Contract`) cho 4 biến thể A / B / C / D

Để **Hưng** (Biến thể **B** — *Constrained Learnable Wavelet*) và **Hoàng** (Biến thể **C** — *Semantic Branch + Gated Fusion*) làm song song rồi ghép gọn vào **Biến thể D = B + C**:

```python
logits, feat_a = spectral_model(signals, valid_lens)
# - logits : (B, 3)   -> 3 lớp [0=human, 1=collab, 2=AI]
# - feat_a : (B, 256) -> vector đặc trưng phổ 256 chiều đưa thẳng vào Gated Fusion (C & D)
```

Nhánh Semantic (Biến thể C & D) đọc trực tiếp `mean_hidden` `(B, 896)` từ tệp cache `qwen25_05b_cache_512.pt` (đã trích xuất 1 lượt duy nhất ở `00_preprocessing.ipynb`), chiếu thành `feat_b (B, 256)` rồi kết hợp qua cổng:
$$g = \sigma(W \cdot [a, b]), \qquad z = g \odot a + (1 - g) \odot b$$

---

## 3. Hướng dẫn Git cho Hoàng & Hưng

```bash
git clone https://github.com/tranbaohoang10/AIDetect.git
cd AIDetect

# Hưng tạo nhánh riêng cho Biến thể B (Learnable Wavelet):
git checkout -b feat/branch-b-learnable-wavelet

# Hoàng tạo nhánh riêng cho Biến thể C (Semantic Branch + Gated Fusion):
git checkout -b feat/branch-c-semantic-gated
```

**Kỷ luật bắt buộc:**
- **Không đưa dữ liệu (`*.jsonl`, `*.parquet`), cache (`*.pt`), trọng số (`*.bin`, `*.pth`) lên GitHub** — mọi tệp nặng chỉ lưu trên Google Drive.
- **Tuyệt đối không mở `test_locked/`** trong quá trình phát triển `A / B / C / D`; chỉ chọn checkpoint trên `val_dev` và chẩn đoán/hiệu chỉnh ngưỡng trên `val_cal`.
- **Luôn chạy 3 seed (`42, 43, 44`)**, riêng `vi` và `en`, trên Colab/Kaggle GPU.
