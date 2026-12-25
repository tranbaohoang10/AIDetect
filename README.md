# AIDetect — Khóa luận WaveDetect 3 Nhãn (Tiếng Việt & Tiếng Anh)

Kho mã nguồn chuẩn của đề tài khóa luận tốt nghiệp:
> **Phát hiện văn bản AI tiếng Việt và tiếng Anh bằng biến đổi Wavelet, cải tiến bằng wavelet học được và mô hình hai nhánh, kèm ứng dụng web.**
>
> Nhóm thực hiện: **Đoàn Ngọc Vĩnh Hưng (23130126)** & **Trần Bảo Hoàng (23130118)** — GVHD: **ThS. Nguyễn Đức Công Song** (Khoa CNTT, ĐH Nông Lâm TP.HCM).

---

## 1. Cấu trúc kho mã nguồn

```text
AIDetect/
├── notebooks/
│   ├── 00_preprocessing.ipynb     # Chạy trên Colab: Làm sạch FAIDSet, Lingua, MinHash 3 tầng, chia val_dev/val_cal, khóa test_locked & trích xuất cache Qwen2.5-0.5B (512 token)
│   └── 01_baseline_A.ipynb        # Chạy trên Colab: Baseline A (A_raw sát tác giả vs A_clean zero-mean/Nyquist) + chẩn đoán 4 yếu tố lớp Collab + mốc phụ SmallCNN/Stats51
├── src/
│   ├── config.py                  # Hằng số chuẩn, đường dẫn, nhãn 3 lớp (0=human, 1=collab, 2=AI) & tham số Nyquist-safe
│   ├── preprocessing.py           # Tiền xử lý FAIDSet, Lingua ≥ 0.90, khử trùng 3 tầng (exact + tiền tố 60 ký tự + MinHash 5-gram) ưu tiên test > valid > train
│   ├── qwen_cache.py              # Trích xuất 1 lượt Qwen/Qwen2.5-0.5B đóng băng (fp16, 512 token): probs, log_probs, z_t, mean_hidden_896
│   ├── wavelet.py                 # AuthorWaveletCWT (sát KaitongQin/WaveDetect 7975b8f) & CleanMorletCWT (exact discrete zero-mean + chặn Nyquist)
│   ├── models.py                  # WaveDetectResNet18 (trả về (logits_3, feat_a_256)), SmallCNNBaseline, Stats51 và MultiClassWeightedCE
│   ├── metrics.py                 # Chỉ số 3 lớp (AUROC OvR, Macro-F1, tách FPR Human→Collab & Human→AI, TPR@1%/5%FPR, Wilson CI) & hiệu chỉnh trên val_cal
│   └── train_baseline_a.py        # Kịch bản huấn luyện 3 seed (42/43/44) và chẩn đoán 4 yếu tố lớp Collab trên val_dev/val_cal (không mở test_locked)
├── tests/
│   └── test_pipeline_cpu.py       # Kiểm thử toán học Wavelet, MinHash 3 tầng và thước đo cục bộ (không chạy mô hình ML trên máy cá nhân)
├── requirements.txt
└── .gitignore
```

---

## 2. Hợp đồng giao diện chung (`Interface Contract`) cho 4 biến thể A / B / C / D

Để **Hưng** (phụ trách chính **Biến thể B — Constrained Learnable Wavelet**) và **Hoàng** (phụ trách chính **Biến thể C — Semantic Branch + Gated Fusion**) làm song song rồi ghép gọn vào **Biến thể D = B + C**, mọi nhánh phổ đều tuân theo một chữ ký đầu ra duy nhất:

```python
# Đầu vào: tín hiệu từ cache Qwen2.5-0.5B (B, C_in, T) và độ dài hợp lệ valid_lens (B,)
logits, feat_a = spectral_model(signals, valid_lens)
# - logits : (B, 3)   -> 3 lớp [human, collab, AI]
# - feat_a : (B, 256) -> vector đặc trưng phổ 256 chiều đưa thẳng vào Gated Fusion (C & D)
```

Nhánh Semantic (Biến thể C & D) nhận `mean_hidden` `(B, 896)` từ cùng tệp cache `qwen25_05b_cache_512.pt`, chiếu qua `LayerNorm → Linear(896, 256) → GELU → Dropout` thành `feat_b (B, 256)` rồi kết hợp với `feat_a (B, 256)` qua cổng học được:
$$g = \sigma(W \cdot [a, b]), \qquad z = g \odot a + (1 - g) \odot b$$

---

## 3. Quy tắc Git & Chạy Colab cho hai thành viên

1. **Kéo kho về máy hoặc Colab:**
   ```bash
   git clone https://github.com/tranbaohoang10/AIDetect.git
   cd AIDetect
   ```
2. **Tạo nhánh riêng cho từng cải tiến (không push trực tiếp thử nghiệm chưa duyệt lên `main`):**
   - Hưng (Biến thể B): `git checkout -b feat/branch-b-learnable-wavelet`
   - Hoàng (Biến thể C): `git checkout -b feat/branch-c-semantic-gated`
   - Tích hợp (Biến thể D): `git checkout -b feat/branch-d-combined`
3. **Kỷ luật bắt buộc:**
   - **Không đẩy dữ liệu (`*.jsonl`, `*.parquet`), cache (`*.pt`), trọng số (`*.bin`, `*.pth`) lên GitHub** — mọi tệp nặng chỉ lưu trên Google Drive (`KhoaLuan/Datasets/` và `KhoaLuan/ThucNghiem/`).
   - **Tuyệt đối không mở hoặc đánh giá trên `test_locked/`** trong suốt quá trình phát triển `A / B / C / D`; chỉ chọn checkpoint trên `val_dev` và chẩn đoán/hiệu chỉnh ngưỡng trên `val_cal`.
   - **Mọi mô hình chạy huấn luyện/suy luận trên Google Colab/Kaggle GPU** với đủ 3 seed (`42, 43, 44`), riêng hai ngôn ngữ `vi` và `en`.

---

## 4. Chạy kiểm thử nhanh (CPU, không chạy mô hình)

```bash
python tests/test_pipeline_cpu.py
```
