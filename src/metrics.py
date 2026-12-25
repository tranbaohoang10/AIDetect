"""Thước đo chuẩn 3 lớp, khoảng tin cậy Wilson và hiệu chỉnh ngưỡng kiểm soát FPR trên val_cal."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import CLASS_NAMES, NUM_CLASSES


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Softmax ổn định số học trên mảng 2D (N, C)."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Khoảng tin cậy Wilson 95% cho tỷ lệ k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def tpr_at_fpr(y_binary: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Tính TPR tại mức FPR mục tiêu (vd: 1% hoặc 5%) trên đường cong ROC."""
    y_bin = np.asarray(y_binary, dtype=int)
    if len(np.unique(y_bin)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_bin, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def evaluate_3cls(
    y_true: np.ndarray,
    probs: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Đánh giá đầy đủ bài toán 3 lớp (0=human, 1=collab, 2=AI) kèm số đếm gốc và tách lỗi báo oan."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != NUM_CLASSES:
        raise ValueError(f"probs phải có kích thước (N, {NUM_CLASSES}), nhận được {p.shape}")

    pred = np.asarray(y_pred, dtype=int) if y_pred is not None else np.argmax(p, axis=1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])

    present_classes = np.unique(y)
    if len(present_classes) == NUM_CLASSES:
        auroc_macro = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    else:
        auroc_macro = float("nan")

    per_class: Dict[str, Dict[str, Any]] = {}
    prec_all = precision_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    rec_all = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    f1_all = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)

    for c_idx, cname in enumerate(CLASS_NAMES):
        y_bin = (y == c_idx).astype(int)
        sup = int(y_bin.sum())
        c_auc = float(roc_auc_score(y_bin, p[:, c_idx])) if 0 < sup < len(y) else float("nan")
        tp_c = int(cm[c_idx, c_idx])
        rec_lo, rec_hi = wilson_ci(tp_c, sup)
        per_class[cname] = {
            "precision": float(prec_all[c_idx]),
            "recall": float(rec_all[c_idx]),
            "recall_ci95": [round(rec_lo, 4), round(rec_hi, 4)],
            "f1": float(f1_all[c_idx]),
            "auroc": c_auc,
            "tp": tp_c,
            "support": sup,
        }

    # Tách bạch báo oan người viết (Human -> Collab và Human -> AI) kèm số đếm gốc
    n_human = int((y == 0).sum())
    n_h_to_c = int(cm[0, 1])
    n_h_to_a = int(cm[0, 2])
    n_h_any = n_h_to_c + n_h_to_a

    fpr_h_any = n_h_any / n_human if n_human > 0 else float("nan")
    fpr_h_c = n_h_to_c / n_human if n_human > 0 else float("nan")
    fpr_h_a = n_h_to_a / n_human if n_human > 0 else float("nan")

    fpr_any_ci = wilson_ci(n_h_any, n_human)
    fpr_c_ci = wilson_ci(n_h_to_c, n_human)
    fpr_a_ci = wilson_ci(n_h_to_a, n_human)

    # TPR phát hiện AI tại 1% và 5% báo oan người viết (xét riêng Human vs AI trên xác suất P(AI))
    mask_ha = np.isin(y, [0, 2])
    if mask_ha.sum() > 0 and (y[mask_ha] == 0).any() and (y[mask_ha] == 2).any():
        y_ai_vs_h = (y[mask_ha] == 2).astype(int)
        s_ai = p[mask_ha, 2]
        tpr_ai_1 = tpr_at_fpr(y_ai_vs_h, s_ai, 0.01)
        tpr_ai_5 = tpr_at_fpr(y_ai_vs_h, s_ai, 0.05)
    else:
        tpr_ai_1, tpr_ai_5 = float("nan"), float("nan")

    # TPR phát hiện AI/Collab tổng quát (1 - P(human)) tại 5% FPR người viết
    if n_human > 0 and (y != 0).any():
        y_non_human = (y != 0).astype(int)
        tpr_nonh_5 = tpr_at_fpr(y_non_human, 1.0 - p[:, 0], 0.05)
    else:
        tpr_nonh_5 = float("nan")

    return {
        "n": int(len(y)),
        "auroc_ovr_macro": auroc_macro,
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "acc": float(accuracy_score(y, pred)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "human_counts": {
            "n_human": n_human,
            "n_human_correct": int(cm[0, 0]),
            "n_human_as_collab": n_h_to_c,
            "n_human_as_ai": n_h_to_a,
            "n_human_any_false_alarm": n_h_any,
        },
        "fpr_human_any": float(fpr_h_any),
        "fpr_human_any_ci95": [round(fpr_any_ci[0], 4), round(fpr_any_ci[1], 4)],
        "fpr_human_as_collab": float(fpr_h_c),
        "fpr_human_as_collab_ci95": [round(fpr_c_ci[0], 4), round(fpr_c_ci[1], 4)],
        "fpr_human_as_ai": float(fpr_h_a),
        "fpr_human_as_ai_ci95": [round(fpr_a_ci[0], 4), round(fpr_a_ci[1], 4)],
        "tpr_ai_at_1pct_fpr": tpr_ai_1,
        "tpr_ai_at_5pct_fpr": tpr_ai_5,
        "tpr_non_human_at_5pct_fpr": tpr_nonh_5,
    }


def evaluate_by_group(
    df: pd.DataFrame,
    probs: np.ndarray,
    group_col: str,
    y_col: str = "y",
    y_pred: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Any]]:
    """Đánh giá phân tầng theo nhóm độ dài (len_bin) hoặc nguồn sinh (model), luôn ghi rõ cỡ mẫu n."""
    out: Dict[str, Dict[str, Any]] = {}
    p = np.asarray(probs)
    pred_all = np.asarray(y_pred) if y_pred is not None else np.argmax(p, axis=1)

    for gval, sub in df.groupby(group_col, observed=True):
        idx = sub.index.to_numpy()
        y_sub = sub[y_col].to_numpy(dtype=int)
        p_sub = p[idx]
        pred_sub = pred_all[idx]
        pred_dist = {
            CLASS_NAMES[c]: round(float((pred_sub == c).mean()), 4)
            for c in range(NUM_CLASSES)
        }
        res = evaluate_3cls(y_sub, p_sub, y_pred=pred_sub)
        res["pred_distribution"] = pred_dist
        out[str(gval)] = res
    return out


def apply_temp_bias(logits: np.ndarray, temperature: float, bias: np.ndarray) -> np.ndarray:
    """Áp dụng hiệu chỉnh nhiệt độ T và vector bias 3 lớp lên logits."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature) + np.asarray(bias, dtype=np.float64)
    return softmax_np(z)


def fit_temp_bias_constrained(
    logits_val_cal: np.ndarray,
    y_val_cal: np.ndarray,
    max_fpr_human: Optional[float] = 0.05,
    fpr_penalty_weight: float = 25.0,
) -> Dict[str, Any]:
    """Hiệu chỉnh Temperature + Bias CHỈ trên val_cal, có thể kiểm soát trần báo oan người viết.

    Bước 1: Fit (log_T, b_collab, b_ai) tối thiểu hóa NLL trên val_cal (cố định b_human = 0).
    Bước 2 (nếu max_fpr_human được đặt): tăng biên độ ngưỡng/phạt mềm lên (b_collab, b_ai)
    để đẩy FPR_human_any <= max_fpr_human trong khi tối đa hóa Macro-F1 trên val_cal.
    """
    logits = np.asarray(logits_val_cal, dtype=np.float64)
    y = np.asarray(y_val_cal, dtype=int)
    n = len(y)
    human_mask = y == 0

    def nll_obj(params: np.ndarray) -> float:
        log_t, b1, b2 = params
        t = math.exp(float(np.clip(log_t, -2.0, 2.0)))
        b = np.array([0.0, b1, b2], dtype=np.float64)
        p = apply_temp_bias(logits, t, b).astype(np.float64)
        loss = -float(np.mean(np.log(np.clip(p[np.arange(n), y], 1e-12, 1.0))))
        if max_fpr_human is not None and human_mask.any():
            # Xấp xỉ trơn cho xác suất báo oan người viết: E[1 - P(human) | y=human]
            soft_fpr = float(np.mean(1.0 - p[human_mask, 0]))
            excess = max(0.0, soft_fpr - max_fpr_human)
            loss += fpr_penalty_weight * (excess ** 2)
        return loss

    res = minimize(nll_obj, x0=np.zeros(3, dtype=np.float64), method="BFGS")
    t_opt = math.exp(float(np.clip(res.x[0], -2.0, 2.0)))
    b_opt = np.array([0.0, float(res.x[1]), float(res.x[2])], dtype=np.float64)

    # Tinh chỉnh rời rạc bằng tìm lưới cục bộ trên val_cal nếu cần siết chặt trần FPR thực tế
    if max_fpr_human is not None and human_mask.any():
        p_cur = apply_temp_bias(logits, t_opt, b_opt)
        cur_fpr = float((p_cur[human_mask].argmax(axis=1) != 0).mean())
        if cur_fpr > max_fpr_human:
            best_score = -1.0
            best_b = b_opt.copy()
            # Dịch chuyển song song hoặc riêng b_collab, b_ai về phía âm để giảm báo oan Human
            shifts = np.linspace(0.0, -4.0, 41)
            for dc in shifts:
                for da in shifts[::2]:
                    cand_b = np.array([0.0, b_opt[1] + dc, b_opt[2] + da], dtype=np.float64)
                    pc = apply_temp_bias(logits, t_opt, cand_b)
                    pred_c = pc.argmax(axis=1)
                    fpr_c = float((pred_c[human_mask] != 0).mean())
                    if fpr_c <= max_fpr_human:
                        mf1 = float(f1_score(y, pred_c, labels=[0, 1, 2], average="macro", zero_division=0))
                        if mf1 > best_score:
                            best_score = mf1
                            best_b = cand_b
            b_opt = best_b

    p_final = apply_temp_bias(logits, t_opt, b_opt)
    val_cal_metrics = evaluate_3cls(y, p_final)
    return {
        "temperature": round(float(t_opt), 6),
        "bias": [round(float(x), 6) for x in b_opt.tolist()],
        "max_fpr_human": max_fpr_human,
        "val_cal_achieved_fpr_human_any": val_cal_metrics["fpr_human_any"],
        "val_cal_macro_f1": val_cal_metrics["macro_f1"],
        "val_cal_recall_collab": val_cal_metrics["per_class"]["collab"]["recall"],
    }


def summarize_multiseed(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tổng hợp trung bình ± độ lệch chuẩn qua các seed, đồng thời giữ nguyên mảng từng seed."""
    keys = [
        "auroc_ovr_macro",
        "macro_f1",
        "acc",
        "fpr_human_any",
        "fpr_human_as_collab",
        "fpr_human_as_ai",
        "tpr_ai_at_1pct_fpr",
        "tpr_ai_at_5pct_fpr",
    ]
    summary: Dict[str, Any] = {"num_seeds": len(seed_results)}
    for k in keys:
        vals = [float(r[k]) for r in seed_results if not math.isnan(float(r[k]))]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4) if vals else float("nan"),
            "std": round(float(np.std(vals, ddof=0)), 4) if vals else float("nan"),
            "per_seed": [round(v, 4) for v in vals],
        }
    for cname in CLASS_NAMES:
        for stat in ("f1", "recall", "precision", "auroc"):
            vals = [
                float(r["per_class"][cname][stat])
                for r in seed_results
                if not math.isnan(float(r["per_class"][cname][stat]))
            ]
            summary[f"{cname}_{stat}"] = {
                "mean": round(float(np.mean(vals)), 4) if vals else float("nan"),
                "std": round(float(np.std(vals, ddof=0)), 4) if vals else float("nan"),
                "per_seed": [round(v, 4) for v in vals],
            }
    return summary


def sha256_file(path: Path) -> str:
    """Tính mã băm SHA-256 của tệp để ghi nhật ký đối chiếu."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(paths: Iterable[Path], manifest_path: Path) -> Dict[str, str]:
    """Xuất tệp SHA256.txt cho danh sách tệp bàn giao."""
    manifest: Dict[str, str] = {}
    lines: List[str] = []
    for p in sorted(paths):
        if p.is_file():
            digest = sha256_file(p)
            rel = p.name
            manifest[str(p)] = digest
            lines.append(f"{digest}  {rel}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest
