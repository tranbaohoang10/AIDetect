"""Module 00 — Tiền xử lý FAIDSet 3 nhãn sạch, chống rò rỉ 3 tầng và khóa tập test.

Quy trình chuẩn (chốt ngày 25/12/2026):
1. Làm sạch Unicode NFC, bỏ thẻ HTML, ký tự vô hình và khoảng trắng thừa
   (giữ nguyên dấu câu, kiểu chữ và dấu tiếng Việt cho mô hình ngôn ngữ).
2. Nhận diện ngôn ngữ bằng Lingua (ngưỡng tin cậy >= 0.90), chỉ giữ 'vi' và 'en'.
3. Khử trùng 3 tầng xuyên tập với thứ tự ưu tiên NGHIÊM NGẶT test > valid > train:
   - Tầng 1: Khớp chính xác (exact dedup) + loại xung đột nhãn trên văn bản chuẩn hóa.
   - Tầng 2: Khớp tiền tố 60 ký tự đầu xuyên tập (bắt bài cùng mở đầu bị AI sửa/viết tiếp).
   - Tầng 3: Gần trùng MinHash 5-gram (128 hoán vị, LSH 32 băng x 4 hàng, kiểm chứng Jaccard >= 0.70).
4. Kiểm soát rò rỉ độ dài (>= 100 từ cho thực nghiệm chính):
   - train_w: toàn bộ mẫu train >= 100 từ kèm trọng số cân bằng 3 lớp theo (lang, len_bin).
   - val_main >= 100 từ (cân bằng 3 lớp x độ dài) -> tách phân tầng 50/50 thành val_dev và val_cal.
   - test_locked/: lưu riêng test_main, test_full100, test_short và KHÓA tuyệt đối đến cuối khóa luận.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .config import (
    CLASS_NAMES,
    HF_FAIDSET_REPO,
    HF_FAIDSET_REVISION,
    LABEL_MAP,
    LANG_CONF_MIN,
    LEN_BINS,
    LEN_LABELS,
    MIN_WORDS_MAIN,
    MIN_WORDS_RAW,
    MINHASH_BANDS,
    MINHASH_JACCARD_THRESHOLD,
    MINHASH_NUM_PERM,
    MINHASH_ROWS,
    MINHASH_SHINGLE_K,
    MIRROR_URLS,
    NUM_CLASSES,
    PREFIX_CHARS,
    SHORT_NAME,
    SPLIT_SEED,
)
from .metrics import write_sha256_manifest

# ============================================================
# 1. Làm sạch & chuẩn hóa tìm trùng
# ============================================================
_HTML_RE = re.compile(r"<[^>]+>")
_INVIS_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_VI_CHARS_RE = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)


def clean_text(text: Any) -> str:
    """Làm sạch văn bản giữ nguyên dấu câu, hoa/thường và dấu tiếng Việt để đưa vào LM."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _HTML_RE.sub(" ", s)
    s = _INVIS_RE.sub("", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def norm_for_dedup(text: str) -> str:
    """Chuẩn hóa mạnh CHỈ dùng cho so khớp trùng/gần trùng (không ghi đè cột text gốc)."""
    s = clean_text(text).lower()
    s = _NON_WORD_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


# ============================================================
# 2. Nhận diện ngôn ngữ (Lingua ưu tiên >= 0.90)
# ============================================================
def _heuristic_lang_detect(text: str) -> Tuple[str, float]:
    """Bộ dự phòng nhẹ CHỈ dùng khi kiểm thử cục bộ không cài lingua."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return ("other", 0.0)
    vi_ratio = len(_VI_CHARS_RE.findall(text)) / len(letters)
    if vi_ratio > 0.03:
        return ("vi", min(0.99, 0.85 + vi_ratio))
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    if ascii_ratio > 0.98:
        return ("en", ascii_ratio)
    return ("other", 0.0)


def build_lang_detector(backend: str = "auto", conf_min: float = LANG_CONF_MIN) -> Tuple[str, Callable[[str], Tuple[str, float]]]:
    """Khởi tạo bộ nhận diện ngôn ngữ Lingua (mặc định trên Colab)."""
    if backend in ("auto", "lingua"):
        try:
            from lingua import Language, LanguageDetectorBuilder

            # Đưa thêm các ngôn ngữ gây nhiễu phổ biến để Lingua không ép văn bản ngoại lai thành VI/EN
            detector = LanguageDetectorBuilder.from_languages(
                Language.ENGLISH,
                Language.VIETNAMESE,
                Language.FRENCH,
                Language.CHINESE,
                Language.GERMAN,
                Language.SPANISH,
                Language.JAPANESE,
                Language.KOREAN,
                Language.RUSSIAN,
            ).build()

            def _detect_lingua(text: str) -> Tuple[str, float]:
                if not text:
                    return ("other", 0.0)
                confs = detector.compute_language_confidence_values(text)
                if not confs:
                    return ("other", 0.0)
                top = confs[0]
                score = float(top.value)
                if score < conf_min:
                    return ("other", score)
                if top.language == Language.VIETNAMESE:
                    return ("vi", score)
                if top.language == Language.ENGLISH:
                    return ("en", score)
                return ("other", score)

            return ("lingua", _detect_lingua)
        except ImportError:
            if backend == "lingua":
                raise ImportError(
                    "Chưa cài lingua-language-detector. Hãy chạy: pip install lingua-language-detector"
                )
    return ("heuristic_fallback", _heuristic_lang_detect)


# ============================================================
# 3. MinHash 5-gram + LSH thuần NumPy (tất định, không phụ thuộc gói ngoài)
# ============================================================
_MERSENNE_PRIME = (1 << 61) - 1


def word_shingles(norm_text: str, k: int = MINHASH_SHINGLE_K) -> Set[int]:
    """Tạo tập băm 64-bit cho các word k-gram (mặc định 5-gram)."""
    tokens = norm_text.split()
    if len(tokens) < k:
        if not tokens:
            return set()
        grams = [" ".join(tokens)]
    else:
        grams = [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
    out: Set[int] = set()
    for g in grams:
        # Dùng blake2b 8 byte cắt về 61 bit dương để tất định trên mọi máy/Python
        digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little") & _MERSENNE_PRIME
        out.add(h)
    return out


def jaccard_similarity(a: Set[int], b: Set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


class MinHashLSHIndex:
    """Chỉ mục MinHash LSH thuần NumPy (128 hoán vị, 32 băng x 4 hàng) để chặn rò rỉ xuyên tập."""

    def __init__(
        self,
        num_perm: int = MINHASH_NUM_PERM,
        bands: int = MINHASH_BANDS,
        rows: int = MINHASH_ROWS,
        shingle_k: int = MINHASH_SHINGLE_K,
        seed: int = SPLIT_SEED,
    ) -> None:
        if bands * rows != num_perm:
            raise ValueError(f"bands ({bands}) * rows ({rows}) phải bằng num_perm ({num_perm})")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self.shingle_k = shingle_k
        rng = np.random.default_rng(seed)
        # Dùng hệ số 31-bit trên không gian uint64 để (a * x + b) không tràn int64
        self._prime = np.uint64(4294967291)  # Số nguyên tố lớn nhất < 2^32
        self._a = rng.integers(1, int(self._prime) - 1, size=(num_perm,), dtype=np.uint64)
        self._b = rng.integers(0, int(self._prime) - 1, size=(num_perm,), dtype=np.uint64)
        self._buckets: List[Dict[bytes, List[int]]] = [defaultdict(list) for _ in range(bands)]
        self._shingles: List[Set[int]] = []

    def signature(self, shingles: Set[int]) -> np.ndarray:
        if not shingles:
            return np.full((self.num_perm,), self._prime, dtype=np.uint64)
        arr = np.fromiter((s % int(self._prime) for s in shingles), dtype=np.uint64, count=len(shingles))
        # (M, 1) * (1, P) -> min theo trục shingle (tránh tốn RAM với văn bản rất dài bằng chunk)
        sig = np.full((self.num_perm,), self._prime, dtype=np.uint64)
        for start in range(0, len(arr), 256):
            chunk = arr[start : start + 256, None]
            vals = (chunk * self._a[None, :] + self._b[None, :]) % self._prime
            sig = np.minimum(sig, vals.min(axis=0))
        return sig

    def add(self, norm_text: str) -> int:
        sh = word_shingles(norm_text, self.shingle_k)
        sig = self.signature(sh)
        doc_id = len(self._shingles)
        self._shingles.append(sh)
        sig32 = sig.astype(np.uint32)
        for b_idx in range(self.bands):
            s = b_idx * self.rows
            key = sig32[s : s + self.rows].tobytes()
            self._buckets[b_idx][key].append(doc_id)
        return doc_id

    def has_near_duplicate(self, norm_text: str, threshold: float = MINHASH_JACCARD_THRESHOLD) -> Tuple[bool, float]:
        sh = word_shingles(norm_text, self.shingle_k)
        if not sh:
            return (False, 0.0)
        sig = self.signature(sh)
        sig32 = sig.astype(np.uint32)
        candidates: Set[int] = set()
        for b_idx in range(self.bands):
            s = b_idx * self.rows
            key = sig32[s : s + self.rows].tobytes()
            hit = self._buckets[b_idx].get(key)
            if hit:
                candidates.update(hit)
        best_j = 0.0
        for cid in candidates:
            j = jaccard_similarity(sh, self._shingles[cid])
            if j > best_j:
                best_j = j
            if j >= threshold:
                return (True, best_j)
        return (False, best_j)


# ============================================================
# 4. Nạp dữ liệu FAIDSet & Tiền xử lý tổng thể
# ============================================================
def load_raw_faidset(
    source: str = "auto",
    local_raw_dir: Optional[Path] = None,
) -> Tuple[Dict[str, pd.DataFrame], str]:
    """Nạp 3 tập gốc (train, valid, test) từ thư mục cục bộ, Hugging Face hoặc mirror GitHub."""
    if local_raw_dir is not None and local_raw_dir.exists():
        dfs = {}
        for sp in ("train", "valid", "test"):
            p_jsonl = local_raw_dir / f"{sp}.jsonl"
            p_parq = local_raw_dir / f"{sp}.parquet"
            if p_jsonl.exists():
                dfs[sp] = pd.read_json(p_jsonl, lines=True)
            elif p_parq.exists():
                dfs[sp] = pd.read_parquet(p_parq)
            else:
                raise FileNotFoundError(f"Không tìm thấy {p_jsonl} hoặc {p_parq}")
        return dfs, f"local:{local_raw_dir}"

    if source in ("auto", "hf"):
        try:
            from datasets import load_dataset

            ds = load_dataset(HF_FAIDSET_REPO, revision=HF_FAIDSET_REVISION)
            val_key = "validation" if "validation" in ds else "valid"
            dfs = {
                "train": ds["train"].to_pandas(),
                "valid": ds[val_key].to_pandas(),
                "test": ds["test"].to_pandas(),
            }
            return dfs, f"hf:{HF_FAIDSET_REPO}@{HF_FAIDSET_REVISION}"
        except Exception as exc:
            if source == "hf":
                raise RuntimeError(f"Lỗi tải FAIDSet từ Hugging Face: {exc}") from exc
            print(f"[Cảnh báo] Không tải được từ HF ({exc}), chuyển sang nguồn mirror GitHub...")

    dfs = {sp: pd.read_json(url, lines=True) for sp, url in MIRROR_URLS.items()}
    return dfs, "mirror:Hung1135/Detecting-AI-generated-text"


def _basic_clean_split(
    df: pd.DataFrame,
    split_name: str,
    lang_fn: Callable[[str], Tuple[str, float]],
    min_words_raw: int = MIN_WORDS_RAW,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    d = df.copy().reset_index(drop=True)
    n0 = len(d)
    d["uid"] = [f"{split_name}_{i}" for i in range(n0)]
    if "model" not in d.columns:
        d["model"] = "unknown"

    unknown_labels = set(d["label"].dropna().unique()) - set(LABEL_MAP)
    if unknown_labels:
        raise ValueError(f"[{split_name}] Phát hiện nhãn lạ: {unknown_labels}")

    d["text"] = d["text"].map(clean_text)
    d["norm_text"] = d["text"].map(norm_for_dedup)
    d["y"] = d["label"].map(LABEL_MAP).astype(int)
    d["n_words"] = d["text"].str.split().str.len()

    lang_res = [lang_fn(t) for t in d["text"].tolist()]
    d["lang"] = [r[0] for r in lang_res]
    d["lang_conf"] = [round(r[1], 4) for r in lang_res]

    # Lọc rỗng, ngôn ngữ ngoài vi/en và văn bản quá ngắn (< min_words_raw)
    n_after_lang = int(d["lang"].isin(["vi", "en"]).sum())
    d = d[d["lang"].isin(["vi", "en"])].copy()
    d = d[d["n_words"] >= min_words_raw].copy()
    n_after_len = len(d)

    # Khử trùng nội bộ + loại xung đột nhãn trên cùng norm_text
    conflict_keys = d.groupby("norm_text")["y"].nunique()
    bad_keys = set(conflict_keys[conflict_keys > 1].index)
    n_conflict = int(d["norm_text"].isin(bad_keys).sum())
    if bad_keys:
        d = d[~d["norm_text"].isin(bad_keys)].copy()

    n_before_dup = len(d)
    d = d.drop_duplicates(subset="norm_text", keep="first").reset_index(drop=True)
    n_internal_dup = n_before_dup - len(d)

    d["prefix60"] = d["norm_text"].map(lambda s: s[:PREFIX_CHARS] if len(s) >= PREFIX_CHARS else "")
    stats = {
        "raw_rows": n0,
        "dropped_non_vi_en": n0 - n_after_lang,
        "dropped_lt_min_words_raw": n_after_lang - n_after_len,
        "dropped_label_conflict_internal": n_conflict,
        "dropped_exact_dup_internal": n_internal_dup,
        "kept_after_basic": len(d),
    }
    return d, stats


def remove_cross_split_leakage(
    df_train: pd.DataFrame,
    df_valid: pd.DataFrame,
    df_test: pd.DataFrame,
    jaccard_threshold: float = MINHASH_JACCARD_THRESHOLD,
    seed: int = SPLIT_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Khử rò rỉ 3 tầng xuyên tập theo ưu tiên tuyệt đối: test > valid > train."""
    test_clean = df_test.reset_index(drop=True).copy()
    valid_clean = df_valid.reset_index(drop=True).copy()
    train_clean = df_train.reset_index(drop=True).copy()
    audit: Dict[str, Any] = {}

    # ----- Tầng 1: Khớp chính xác xuyên tập (test > valid > train) -----
    test_norms = set(test_clean["norm_text"])
    m_val_exact = valid_clean["norm_text"].isin(test_norms)
    audit["tier1_exact_valid_vs_test_dropped"] = int(m_val_exact.sum())
    valid_clean = valid_clean[~m_val_exact].reset_index(drop=True)

    heldout_norms = test_norms | set(valid_clean["norm_text"])
    m_tr_exact = train_clean["norm_text"].isin(heldout_norms)
    audit["tier1_exact_train_vs_heldout_dropped"] = int(m_tr_exact.sum())
    train_clean = train_clean[~m_tr_exact].reset_index(drop=True)

    # ----- Tầng 2: Khớp tiền tố 60 ký tự xuyên tập (test > valid > train) -----
    test_p60 = {p for p in test_clean["prefix60"] if p}
    m_val_p60 = valid_clean["prefix60"].isin(test_p60)
    audit["tier2_prefix60_valid_vs_test_dropped"] = int(m_val_p60.sum())
    valid_clean = valid_clean[~m_val_p60].reset_index(drop=True)

    heldout_p60 = test_p60 | {p for p in valid_clean["prefix60"] if p}
    m_tr_p60 = train_clean["prefix60"].isin(heldout_p60)
    audit["tier2_prefix60_train_vs_heldout_dropped"] = int(m_tr_p60.sum())
    train_clean = train_clean[~m_tr_p60].reset_index(drop=True)

    # ----- Tầng 3: Gần trùng MinHash 5-gram xuyên tập (Jaccard >= threshold) -----
    test_index = MinHashLSHIndex(seed=seed)
    for txt in test_clean["norm_text"].tolist():
        test_index.add(txt)

    val_drop_mh = [
        test_index.has_near_duplicate(txt, threshold=jaccard_threshold)[0]
        for txt in valid_clean["norm_text"].tolist()
    ]
    val_drop_mh_arr = np.asarray(val_drop_mh, dtype=bool)
    audit["tier3_minhash_valid_vs_test_dropped"] = int(val_drop_mh_arr.sum())
    valid_clean = valid_clean[~val_drop_mh_arr].reset_index(drop=True)

    # Thêm valid đã sạch vào chỉ mục heldout rồi lọc train
    for txt in valid_clean["norm_text"].tolist():
        test_index.add(txt)

    tr_drop_mh = [
        test_index.has_near_duplicate(txt, threshold=jaccard_threshold)[0]
        for txt in train_clean["norm_text"].tolist()
    ]
    tr_drop_mh_arr = np.asarray(tr_drop_mh, dtype=bool)
    audit["tier3_minhash_train_vs_heldout_dropped"] = int(tr_drop_mh_arr.sum())
    train_clean = train_clean[~tr_drop_mh_arr].reset_index(drop=True)

    audit["remaining_after_3tier"] = {
        "train": int(len(train_clean)),
        "valid": int(len(valid_clean)),
        "test": int(len(test_clean)),
    }
    return train_clean, valid_clean, test_clean, audit


def add_length_bins(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["len_bin"] = pd.cut(d["n_words"], bins=LEN_BINS, labels=LEN_LABELS, right=True).astype(str)
    return d


def build_length_matched(df: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Ghép cân bằng 3 nhãn trong từng tầng (lang, len_bin)."""
    rng = np.random.RandomState(seed)
    parts: List[pd.DataFrame] = []
    for (_, _), grp in df.groupby(["lang", "len_bin"], observed=True):
        cls_groups = [grp[grp["y"] == c] for c in range(NUM_CLASSES)]
        n_min = min(len(g) for g in cls_groups)
        if n_min <= 0:
            continue
        for g in cls_groups:
            parts.append(g.sample(n=n_min, random_state=rng))
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def compute_train_weights(df_train_ge100: pd.DataFrame) -> pd.DataFrame:
    """Tính trọng số cân bằng 3 lớp trong từng (lang, len_bin), chuẩn hóa trung bình = 1.0 mỗi ngôn ngữ."""
    tr = df_train_ge100.copy().reset_index(drop=True)
    grp_size = tr.groupby(["lang", "len_bin"], observed=True)["y"].transform("size")
    grp_ncls = tr.groupby(["lang", "len_bin"], observed=True)["y"].transform("nunique")
    cls_size = tr.groupby(["lang", "len_bin", "y"], observed=True)["y"].transform("size")
    tr["weight"] = grp_size / (grp_ncls * cls_size)
    tr["weight"] = tr["weight"] / tr.groupby("lang")["weight"].transform("mean")
    return tr


def split_val_dev_cal(df_val_main: pd.DataFrame, seed: int = SPLIT_SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tách val_main (>= 100 từ, cân bằng 3 lớp x độ dài) thành val_dev (50%) và val_cal (50%) phân tầng."""
    rng = np.random.RandomState(seed)
    dev_parts: List[pd.DataFrame] = []
    cal_parts: List[pd.DataFrame] = []
    for _, grp in df_val_main.groupby(["lang", "len_bin", "y"], observed=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        mid = len(idx) // 2
        if mid == 0 and len(idx) == 1:
            dev_parts.append(df_val_main.loc[idx])
        else:
            dev_parts.append(df_val_main.loc[idx[:mid]])
            cal_parts.append(df_val_main.loc[idx[mid:]])
    val_dev = pd.concat(dev_parts, ignore_index=True) if dev_parts else df_val_main.iloc[0:0].copy()
    val_cal = pd.concat(cal_parts, ignore_index=True) if cal_parts else df_val_main.iloc[0:0].copy()
    return val_dev, val_cal


def _summarize_df(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": int(len(df)), "by_lang_y": {}}
    if len(df) == 0:
        return out
    for lg in ("vi", "en"):
        sub = df[df["lang"] == lg]
        vc = sub["y"].value_counts().to_dict()
        out["by_lang_y"][lg] = {SHORT_NAME[c]: int(vc.get(c, 0)) for c in range(NUM_CLASSES)}
    return out


def run_preprocessing_pipeline(
    out_dir: Path,
    source: str = "auto",
    local_raw_dir: Optional[Path] = None,
    lang_backend: str = "auto",
    min_words_main: int = MIN_WORDS_MAIN,
    seed: int = SPLIT_SEED,
    raw_dfs_override: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline 00 và xuất dữ liệu sạch + test_locked + audit_00.json + SHA256."""
    out_dir = Path(out_dir)
    test_locked_dir = out_dir / "test_locked"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_locked_dir.mkdir(parents=True, exist_ok=True)

    if raw_dfs_override is not None:
        raw_dfs = raw_dfs_override
        data_source = "in_memory_override"
    else:
        raw_dfs, data_source = load_raw_faidset(source=source, local_raw_dir=local_raw_dir)

    backend_used, lang_fn = build_lang_detector(backend=lang_backend, conf_min=LANG_CONF_MIN)
    print(f"[00] Nguồn dữ liệu: {data_source} | Bộ nhận diện ngôn ngữ: {backend_used}")

    cleaned: Dict[str, pd.DataFrame] = {}
    basic_audit: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "valid", "test"):
        cleaned[sp], basic_audit[sp] = _basic_clean_split(raw_dfs[sp], sp, lang_fn)
        print(f"  [{sp:5s}] giữ {len(cleaned[sp]):,}/{len(raw_dfs[sp]):,} sau lọc cơ bản & khử trùng nội bộ")

    tr_c, va_c, te_c, cross_audit = remove_cross_split_leakage(
        cleaned["train"], cleaned["valid"], cleaned["test"], seed=seed
    )
    print(
        f"[00] Sau khử rò rỉ 3 tầng xuyên tập (test > valid > train): "
        f"train={len(tr_c):,} | valid={len(va_c):,} | test={len(te_c):,}"
    )

    tr_c = add_length_bins(tr_c)
    va_c = add_length_bins(va_c)
    te_c = add_length_bins(te_c)

    # Xây dựng các tập chuẩn theo đề cương + tách val_dev / val_cal
    train_w = compute_train_weights(tr_c[tr_c["n_words"] >= min_words_main])
    val_full100 = va_c[va_c["n_words"] >= min_words_main].reset_index(drop=True)
    val_main = build_length_matched(val_full100, seed=seed)
    val_dev, val_cal = split_val_dev_cal(val_main, seed=seed)

    # Tập test KHÓA TUYỆT ĐỐI trong test_locked/
    test_full100 = te_c[te_c["n_words"] >= min_words_main].reset_index(drop=True)
    test_main = build_length_matched(test_full100, seed=seed)
    test_short = te_c[te_c["n_words"] < min_words_main].reset_index(drop=True)

    # Bỏ cột phụ trợ norm_text, prefix60 khi lưu JSONL để gọn ổ đĩa
    keep_cols_base = ["uid", "text", "label", "y", "model", "lang", "lang_conf", "n_words", "len_bin"]
    saved_paths: List[Path] = []

    def _export(df: pd.DataFrame, path: Path, extra_cols: Sequence[str] = ()) -> None:
        cols = [c for c in list(keep_cols_base) + list(extra_cols) if c in df.columns]
        df[cols].to_json(path, orient="records", lines=True, force_ascii=False)
        saved_paths.append(path)

    _export(train_w, out_dir / "train_w.jsonl", extra_cols=("weight",))
    _export(val_dev, out_dir / "val_dev.jsonl")
    _export(val_cal, out_dir / "val_cal.jsonl")
    _export(val_full100, out_dir / "val_full100.jsonl")

    _export(test_main, test_locked_dir / "test_main.jsonl")
    _export(test_full100, test_locked_dir / "test_full100.jsonl")
    _export(test_short, test_locked_dir / "test_short.jsonl")

    lock_note = (
        "THƯ MỤC TEST ĐÃ KHÓA (test_locked)\n"
        "==================================\n"
        "KHÔNG mở, KHÔNG chạy đánh giá, KHÔNG tinh chỉnh ngưỡng hay chọn biến thể trên các tệp trong thư mục này\n"
        "cho đến khi toàn bộ 4 biến thể A / B / C / D đã được khóa cấu hình trên val_dev và val_cal.\n"
    )
    (test_locked_dir / "LOCK_README.txt").write_text(lock_note, encoding="utf-8")

    audit_report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "lang_backend": backend_used,
        "lang_conf_min": LANG_CONF_MIN,
        "min_words_raw": MIN_WORDS_RAW,
        "min_words_main": min_words_main,
        "dedup_config": {
            "priority": "test > valid > train",
            "prefix_chars": PREFIX_CHARS,
            "minhash_num_perm": MINHASH_NUM_PERM,
            "minhash_bands": MINHASH_BANDS,
            "minhash_rows": MINHASH_ROWS,
            "minhash_shingle_k": MINHASH_SHINGLE_K,
            "minhash_jaccard_threshold": MINHASH_JACCARD_THRESHOLD,
        },
        "basic_audit": basic_audit,
        "cross_split_audit": cross_audit,
        "final_splits": {
            "train_w": _summarize_df(train_w),
            "val_dev": _summarize_df(val_dev),
            "val_cal": _summarize_df(val_cal),
            "val_full100": _summarize_df(val_full100),
            "test_locked_main": _summarize_df(test_main),
            "test_locked_full100": _summarize_df(test_full100),
            "test_locked_short": _summarize_df(test_short),
        },
    }

    audit_path = out_dir / "audit_00.json"
    audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
    saved_paths.append(audit_path)
    write_sha256_manifest(saved_paths, out_dir / "SHA256.txt")
    print(f"[00] Hoàn tất! Đã lưu dữ liệu sạch & SHA256 tại: {out_dir}")
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="00 — Tiền xử lý FAIDSet 3 nhãn sạch & chống rò rỉ 3 tầng")
    parser.add_argument("--out_dir", type=Path, required=True, help="Thư mục đầu ra trên Drive (vd: Datasets/FAIDSet_clean_v1)")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "hf", "mirror"])
    parser.add_argument("--local_raw_dir", type=Path, default=None, help="Thư mục chứa train/valid/test gốc nếu đã tải sẵn")
    parser.add_argument("--lang_backend", type=str, default="auto", choices=["auto", "lingua", "heuristic"])
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    run_preprocessing_pipeline(
        out_dir=args.out_dir,
        source=args.source,
        local_raw_dir=args.local_raw_dir,
        lang_backend=args.lang_backend,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
