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

Mỗi notebook **tự chạy hoàn chỉnh từ đầu tới cuối trên Google Colab GPU** (không tách file `.py` rời rạc), tự gắn Google Drive `/content/drive/MyDrive/KhoaLuan`, dùng **duy nhất mốc chuẩn `FAIDSet_clean_v1.1`** tại `Datasets/FAIDSet_clean_v1.1/` và lưu kết quả/checkpoint/SHA-256 tại `ThucNghiem/00_Preprocessing_v1.1/` và `ThucNghiem/01_Baseline_A_v1.1/`. *(Bản `v1` cũ đã được cất gọn vào `LuuTru_LichSu_v1/` để không gây nhầm lẫn khi kéo mã làm Biến thể B & C.)*

### Kết quả mốc chuẩn `01_Baseline_A_v1.1` (3 seed `42/43/44` trên `val_cal`, chưa mở `test_locked`)

| Biến thể (`v1.1`) | Tham số | VI AUROC | VI OOF F1 (`FPR_H`) | EN AUROC | EN OOF F1 (`FPR_H`) |
|---|---:|---:|---:|---:|---:|
| `a_raw_p_512` (ResNet-18 tác giả) | 11,31M | `0,8730±0,0036` | `0,5671` (`5,30%`) | `0,8192±0,0029` | `0,5227` (`5,93%`) |
| `a_clean_3ch_512` (ResNet-18 3ch) | 11,31M | `0,9204±0,0012` | `0,6148` (`5,05%`) | `0,8869±0,0055` | `0,6074` (`5,93%`) |
| `small_cnn_3ch_512` (SmallCNN 3ch) | **0,276M** | **`0,9273±0,0048`** | **`0,6575` (`4,80%`)** | **`0,9051±0,0016`** | **`0,6793` (`5,19%`)** |
| `Stats51 HGB` (mốc phụ) | — | `0,9164±0,0016` | `0,6609` (`5,43%`) | `0,8869±0,0043` | `0,6100` (`6,67%`) |

> **Lưu ý đồng bộ cho Biến thể B (Hưng) & Biến thể C (Hoàng):** Cả hai dùng chung tập `Datasets/FAIDSet_clean_v1.1/`, đầu vào 3 kênh sạch `[probs, log_probs, z_t]` (`MAX_LEN = 512`), 3 seed `42/43/44`, và cùng bộ Calibration 2 bước + 5-fold `StratifiedGroupKFold` OOF trên `val_cal`.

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
