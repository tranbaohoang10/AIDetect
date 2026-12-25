"""Kiểm thử cục bộ (chỉ CPU, KHÔNG chạy mô hình ML) cho toán học Wavelet, chống rò rỉ 3 tầng và thước đo 3 lớp."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Thêm thư mục gốc AIDetect vào sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import CLEAN_OMEGA0, CLEAN_SCALE_MIN
from src.metrics import apply_temp_bias, evaluate_3cls, fit_temp_bias_constrained, wilson_ci
from src.models import extract_stats51_np
from src.preprocessing import (
    MinHashLSHIndex,
    clean_text,
    norm_for_dedup,
    run_preprocessing_pipeline,
)
from src.wavelet import (
    build_author_morlet_kernels_np,
    build_clean_morlet_kernels_np,
    verify_wavelet_bank_np,
)


def test_wavelet_math() -> None:
    # 1. Kiểm chứng A_clean thỏa chính xác zero-mean rời rạc (< 1e-6), chuẩn L2 = 1 và biên Nyquist
    scales, psi_re, psi_im = build_clean_morlet_kernels_np()
    audit_clean = verify_wavelet_bank_np(scales, psi_re, psi_im, omega0=CLEAN_OMEGA0)
    assert audit_clean["max_dc_leakage"] < 1e-6, f"Rò DC quá lớn: {audit_clean}"
    assert abs(audit_clean["min_l2_norm"] - 1.0) < 1e-6, f"Chuẩn L2 lệch: {audit_clean}"
    assert abs(audit_clean["max_l2_norm"] - 1.0) < 1e-6, f"Chuẩn L2 lệch: {audit_clean}"
    assert audit_clean["nyquist_margin_rad"] > 0.0, f"Vi phạm Nyquist: {audit_clean}"

    # 2. Kiểm chứng hàm phải ném lỗi khi cố tình đặt tham số vi phạm Nyquist (giống bản sơ bộ omega0=6, s_min=1)
    try:
        build_clean_morlet_kernels_np(scale_min=1.0, omega0=6.0)
        raise AssertionError("Phải chặn tham số vi phạm Nyquist (s_min=1.0, omega0=6.0)!")
    except ValueError:
        pass

    # 3. Xác nhận kiểm toán rò DC ở A_raw tác giả (7975b8f) để đối chiếu
    sc_auth, k_auth = build_author_morlet_kernels_np()
    audit_auth = verify_wavelet_bank_np(sc_auth, k_auth)
    assert audit_auth["max_dc_leakage"] > 0.1, "Mã tác giả vốn có rò DC đáng kể do không trừ trung bình"
    print(
        f"[OK] test_wavelet_math | A_clean max_DC={audit_clean['max_dc_leakage']:.2e}, "
        f"Nyquist margin={audit_clean['nyquist_margin_rad']:.4f} rad | "
        f"A_raw max_DC={audit_auth['max_dc_leakage']:.4f}"
    )


def test_preprocessing_3tier_leakage_and_lock() -> None:
    # Tạo tập mẫu nhỏ giả lập: mỗi tài liệu gốc có từ vựng riêng biệt (không trùng 5-gram ngẫu nhiên),
    # sau đó cấy cố ý đúng 3 loại rò rỉ xuyên tập: exact, tiền tố 60 ký tự và gần trùng MinHash.
    vi_vocab = [
        "nghiên", "cứu", "phương", "pháp", "phát", "hiện", "văn", "bản", "tiếng", "việt",
        "mô", "hình", "ngôn", "ngữ", "xác", "suất", "biến", "đổi", "tín", "hiệu",
        "thực", "nghiệm", "đánh", "giá", "dữ", "liệu", "học", "thuật", "hệ", "thống",
        "kiểm", "chứng", "tổng", "quát", "hiệu", "quả", "chính", "xác", "độ", "bền",
        "sinh", "viên", "giảng", "khoa", "công", "nghệ", "thông", "tin", "đại", "bài",
    ]

    def _make_unique_doc(doc_seed: int, n_words: int = 125) -> str:
        rng = np.random.default_rng(doc_seed)
        chosen = rng.choice(vi_vocab, size=n_words, replace=True)
        # Chèn chỉ số duy nhất mỗi 3 từ để bảo đảm các văn bản khác nhau không vô tình trùng 5-gram
        words = [f"{w}_{doc_seed}" if (i % 3 == 0) else str(w) for i, w in enumerate(chosen)]
        return f"Tài liệu tiếng Việt số {doc_seed} về hệ thống phát hiện tự động: " + " ".join(words)

    rows = {"train": [], "valid": [], "test": []}
    labels = ["human-written", "human–LLM collaborative", "LLM-generated"]
    models = ["human", "gpt", "gemini"]

    uid_counter = 1
    for split in ("train", "valid", "test"):
        for c_idx, lbl in enumerate(labels):
            for k in range(10):
                txt = _make_unique_doc(uid_counter, n_words=125)
                uid_counter += 1
                rows[split].append({"id": f"{split}_{c_idx}_{k}", "text": txt, "label": lbl, "model": models[c_idx]})

    # Rò rỉ Tầng 1 (exact): lấy nguyên văn 1 bài từ test bỏ vào valid (bọc HTML) và train (chữ hoa)
    test_doc_0 = rows["test"][0]["text"]
    rows["valid"].append({"id": "leak_exact_v", "text": f"<b>{test_doc_0}</b>", "label": "human-written", "model": "human"})
    rows["train"].append({"id": "leak_exact_t", "text": test_doc_0.upper(), "label": "human-written", "model": "human"})

    # Rò rỉ Tầng 2 (tiền tố 60 ký tự giống hệt test_doc_1, phần đuôi hoàn toàn mới)
    test_doc_1 = rows["test"][1]["text"]
    tail_new = _make_unique_doc(9001, n_words=110)
    prefix_leak = test_doc_1[:80] + " " + tail_new
    rows["train"].append({"id": "leak_p60_t", "text": prefix_leak, "label": "human–LLM collaborative", "model": "gpt"})

    # Rò rỉ Tầng 3 (MinHash 5-gram gần trùng: đổi 60 ký tự đầu để lọt qua Tầng 2, giữ >85% thân bài test_doc_2)
    test_doc_2 = rows["test"][2]["text"]
    body_tokens = test_doc_2.split()[15:]
    minhash_leak = "Đoạn mở đầu hoàn toàn mới dài quá sáu mươi ký tự tiếng Việt nhằm thử lọc gần trùng " + " ".join(body_tokens)
    rows["train"].append({"id": "leak_mh_t", "text": minhash_leak, "label": "LLM-generated", "model": "gemini"})

    raw_dfs = {k: pd.DataFrame(v) for k, v in rows.items()}

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "FAIDSet_clean_v1"
        audit = run_preprocessing_pipeline(
            out_dir=out_dir,
            lang_backend="heuristic",
            raw_dfs_override=raw_dfs,
        )
        cross = audit["cross_split_audit"]
        assert cross["tier1_exact_valid_vs_test_dropped"] == 1, f"Tầng 1 sai exact valid-test: {cross}"
        assert cross["tier1_exact_train_vs_heldout_dropped"] == 1, f"Tầng 1 sai exact train-test: {cross}"
        assert cross["tier2_prefix60_train_vs_heldout_dropped"] == 1, f"Tầng 2 sai prefix60: {cross}"
        assert cross["tier3_minhash_train_vs_heldout_dropped"] == 1, f"Tầng 3 sai MinHash: {cross}"

        # Kiểm tra test_locked giữ nguyên 30 mẫu test gốc (ưu tiên test > valid > train!)
        assert cross["remaining_after_3tier"]["test"] == 30, f"Test bị mất mẫu trái ưu tiên: {cross}"
        assert cross["remaining_after_3tier"]["valid"] == 30, f"Valid sạch phải còn đúng 30: {cross}"
        assert cross["remaining_after_3tier"]["train"] == 30, f"Train sạch phải còn đúng 30: {cross}"
        assert (out_dir / "test_locked" / "LOCK_README.txt").exists()
        assert (out_dir / "SHA256.txt").exists()
        assert (out_dir / "val_dev.jsonl").exists() and (out_dir / "val_cal.jsonl").exists()

        # Kiểm tra trọng số train_w trung bình mỗi ngôn ngữ = 1.0
        tr_w = pd.read_json(out_dir / "train_w.jsonl", lines=True)
        assert abs(float(tr_w["weight"].mean()) - 1.0) < 1e-5
    print(f"[OK] test_preprocessing_3tier_leakage_and_lock | cross_audit={cross}")


def test_metrics_and_calibration() -> None:
    rng = np.random.default_rng(42)
    n_per = 100
    y = np.array([0] * n_per + [1] * n_per + [2] * n_per)
    # Giả lập logits bị thiên lệch nhẹ sang lớp collab khiến FPR_human ban đầu cao (> 20%)
    logits = np.zeros((len(y), 3), dtype=np.float64)
    logits[y == 0] = rng.normal([1.0, 0.7, -1.5], 0.8, size=(n_per, 3))
    logits[y == 1] = rng.normal([0.0, 1.5, 0.2], 0.8, size=(n_per, 3))
    logits[y == 2] = rng.normal([-1.5, 0.2, 2.5], 0.8, size=(n_per, 3))

    probs_raw = apply_temp_bias(logits, 1.0, np.zeros(3))
    m_raw = evaluate_3cls(y, probs_raw)
    assert m_raw["human_counts"]["n_human"] == n_per
    assert (
        m_raw["human_counts"]["n_human_as_collab"] + m_raw["human_counts"]["n_human_as_ai"]
        == m_raw["human_counts"]["n_human_any_false_alarm"]
    )
    lo, hi = wilson_ci(5, 100)
    assert 0.01 < lo < 0.05 < hi < 0.12

    cal = fit_temp_bias_constrained(logits, y, max_fpr_human=0.05)
    assert cal["val_cal_achieved_fpr_human_any"] <= 0.05 + 1e-9, f"Hiệu chỉnh không đạt trần FPR: {cal}"
    print(
        f"[OK] test_metrics_and_calibration | raw FPR_H={m_raw['fpr_human_any']:.3f} -> "
        f"calibrated FPR_H={cal['val_cal_achieved_fpr_human_any']:.3f} (cap=0.05)"
    )


def test_stats51_shape_and_finite() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(0.01, 0.99, size=(200,)).astype(np.float32)
    lp = np.log(p)
    feats = extract_stats51_np(p, lp)
    assert feats.shape == (51,), f"Sai số lượng đặc trưng Stats51: {feats.shape}"
    assert np.all(np.isfinite(feats)), "Phát hiện NaN/Inf trong Stats51"
    print("[OK] test_stats51_shape_and_finite | shape=(51,), all finite")


if __name__ == "__main__":
    test_wavelet_math()
    test_preprocessing_3tier_leakage_and_lock()
    test_metrics_and_calibration()
    test_stats51_shape_and_finite()
    print("\n=== TẤT CẢ KIỂM THỬ CỤC BỘ (CPU) ĐÃ ĐẠT 100% ===")
