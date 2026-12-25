"""Cấu hình trung tâm cho Khóa luận WaveDetect 3 nhãn (Biến thể A / B / C / D)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

# ============================================================
# 1. Nhãn 3 lớp (mức toàn văn bản)
# ============================================================
# Hỗ trợ cả dấu gạch nối ngắn '-' và en-dash '–' để chống sai lệch nguồn mirror.
LABEL_MAP = {
    "human-written": 0,
    "human–LLM collaborative": 1,
    "human-LLM collaborative": 1,
    "LLM-generated": 2,
}
ID2LABEL = {
    0: "human-written",
    1: "human–LLM collaborative",
    2: "LLM-generated",
}
SHORT_NAME = {0: "human", 1: "collab", 2: "AI"}
CLASS_NAMES = ["human", "collab", "AI"]
NUM_CLASSES = 3
SUPPORTED_LANGS = ("vi", "en")

# ============================================================
# 2. Nguồn dữ liệu FAIDSet & Tiền xử lý 00
# ============================================================
HF_FAIDSET_REPO = "ngocminhta/FAIDSet"
HF_FAIDSET_REVISION = "e2927dd1218b32767b212f822366c01bd406f5b3"
MIRROR_URLS = {
    "train": "https://raw.githubusercontent.com/Hung1135/Detecting-AI-generated-text/refs/heads/main/train.jsonl",
    "valid": "https://raw.githubusercontent.com/Hung1135/Detecting-AI-generated-text/refs/heads/main/valid.jsonl",
    "test": "https://raw.githubusercontent.com/Hung1135/Detecting-AI-generated-text/refs/heads/main/test.jsonl",
}

MIN_WORDS_RAW = 15
MIN_WORDS_MAIN = 100
LEN_BINS = [0, 50, 100, 150, 250, 100000]
LEN_LABELS = ["<50", "50-100", "100-150", "150-250", ">250"]

# Nhận diện ngôn ngữ và khử trùng 3 tầng xuyên tập (ưu tiên test > valid > train)
LANG_CONF_MIN = 0.90
PREFIX_CHARS = 60
MINHASH_NUM_PERM = 128
MINHASH_BANDS = 32
MINHASH_ROWS = 4  # 32 * 4 = 128; ở Jaccard=0.70 xác suất bắt ứng viên ~99.985%
MINHASH_SHINGLE_K = 5
MINHASH_JACCARD_THRESHOLD = 0.70

# ============================================================
# 3. Mô hình ngôn ngữ thay thế (Surrogate LM) & Hợp đồng giao diện
# ============================================================
SURROGATE_MODEL = "Qwen/Qwen2.5-0.5B"
MAX_LEN = 512
HIDDEN_DIM = 896
EMBED_DIM = 256  # Chiều chung cho vector a (nhánh phổ) và b (nhánh ngữ nghĩa)

# ============================================================
# 4. Tham số Wavelet (A_raw sát tác giả vs A_clean an toàn Nyquist & zero-mean)
# ============================================================
# Mã nguồn tác giả KaitongQin/WaveDetect (commit 7975b8f):
AUTHOR_NUM_SCALES = 16
AUTHOR_KERNEL_SIZE = 128
AUTHOR_FREQ0 = 5.0
AUTHOR_SIGMA = 1.0

# Bản chuẩn A_clean (Complex Morlet rời rạc zero-mean, chuẩn L2, an toàn Nyquist):
# Kiểm tra Nyquist: (omega0 + 1) / s_min = (5.0 + 1.0) / 2.0 = 3.0 < pi (~3.14159)
CLEAN_NUM_SCALES = 48
CLEAN_SCALE_MIN = 2.0
CLEAN_SCALE_MAX = 24.0
CLEAN_OMEGA0 = 5.0
CLEAN_KERNEL_HALF = 84  # Độ dài kernel lẻ K = 2 * 84 + 1 = 169 (không lệch độ dài T+1)

assert (CLEAN_OMEGA0 + 1.0) / CLEAN_SCALE_MIN < math.pi, (
    "Vi phạm điều kiện biên băng thông Nyquist cho A_clean!"
)

# ============================================================
# 5. Huấn luyện & Đánh giá đa seed
# ============================================================
SEEDS = (42, 43, 44)
SPLIT_SEED = 42
DEFAULT_EPOCHS = 20
DEFAULT_PATIENCE = 5
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-2
DEFAULT_FPR_CAP = 0.05


@dataclass(frozen=True)
class ProjectPaths:
    """Đường dẫn chuẩn hóa cho Google Colab (/content/drive/MyDrive/KhoaLuan) hoặc máy cục bộ."""

    root: Path

    @property
    def datasets_clean_dir(self) -> Path:
        return self.root / "Datasets" / "FAIDSet_clean_v1"

    @property
    def test_locked_dir(self) -> Path:
        return self.datasets_clean_dir / "test_locked"

    @property
    def qwen_cache_path(self) -> Path:
        return self.datasets_clean_dir / f"qwen25_05b_cache_{MAX_LEN}.pt"

    @property
    def exp_00_dir(self) -> Path:
        return self.root / "ThucNghiem" / "00_Preprocessing"

    @property
    def exp_01_dir(self) -> Path:
        return self.root / "ThucNghiem" / "01_Baseline_A"

    @property
    def raid_old_en_path(self) -> Path:
        return self.root / "Datasets" / "raid_external_en.jsonl"
