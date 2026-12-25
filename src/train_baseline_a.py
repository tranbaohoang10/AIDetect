"""Module 01 — Huấn luyện Baseline A (3 seed) và chẩn đoán 4 yếu tố trên lớp Cộng tác (Collab / HA).

Kỷ luật đánh giá nghiêm ngặt:
- Huấn luyện trên train_w (có trọng số cân bằng 3 lớp theo (lang, len_bin)).
- Chọn checkpoint tốt nhất theo Macro OvR AUROC trên val_dev (early stopping).
- Chẩn đoán 4 yếu tố và hiệu chỉnh kiểm soát FPR_H trên val_cal (độc lập với val_dev).
- TUYỆT ĐỐI KHÔNG NẠP HOẶC ĐÁNH GIÁ TRÊN test_locked/ trong tệp này!

Các cấu hình Baseline A + Chẩn đoán lớp Collab:
1. a_raw_p_512   : A_raw (Morlet thực 16 thang sát tác giả 7975b8f, 1 kênh p, ResNet-18, MAX_LEN=512).
2. a_clean_p_512 : A_clean (Complex Morlet 48 thang zero-mean + Nyquist + masked pool, 1 kênh p, 512).
3. a_clean_z_512 : A_clean (1 kênh z_t giải tích, 512) — tách ảnh hưởng của tín hiệu chuẩn hóa bối cảnh.
4. a_clean_3ch_512: A_clean (3 kênh [p, log_p, z_t], 512) — so 1 kênh vs 3 kênh bảo toàn biên độ toàn cục.
5. a_clean_p_256 : A_clean (1 kênh p, cắt 256 token) — kiểm chứng cắt 256 có làm mất phần AI viết tiếp trong Collab.
6. (Phụ --run_secondary): SmallCNN (3 kênh) và Stats-only 51 đặc trưng (HistGradientBoosting).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_FPR_CAP,
    DEFAULT_LR,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    MAX_LEN,
    SEEDS,
    SUPPORTED_LANGS,
)
from .metrics import (
    apply_temp_bias,
    evaluate_3cls,
    evaluate_by_group,
    fit_temp_bias_constrained,
    softmax_np,
    summarize_multiseed,
    write_sha256_manifest,
)
from .models import extract_stats51_np


@dataclass(frozen=True)
class VariantSpec:
    name: str
    arch: str  # "resnet18" | "small_cnn"
    cwt_mode: str  # "author" | "clean"
    channels: Tuple[str, ...]  # subset of ("probs", "log_probs", "z_t")
    max_len: int


VARIANT_REGISTRY: Dict[str, VariantSpec] = {
    "a_raw_p_512": VariantSpec("a_raw_p_512", "resnet18", "author", ("probs",), MAX_LEN),
    "a_clean_p_512": VariantSpec("a_clean_p_512", "resnet18", "clean", ("probs",), MAX_LEN),
    "a_clean_z_512": VariantSpec("a_clean_z_512", "resnet18", "clean", ("z_t",), MAX_LEN),
    "a_clean_3ch_512": VariantSpec("a_clean_3ch_512", "resnet18", "clean", ("probs", "log_probs", "z_t"), MAX_LEN),
    "a_clean_p_256": VariantSpec("a_clean_p_256", "resnet18", "clean", ("probs",), 256),
    "small_cnn_3ch_512": VariantSpec("small_cnn_3ch_512", "small_cnn", "clean", ("probs", "log_probs", "z_t"), MAX_LEN),
}


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_padded_signal_tensor(
    split_cache: Dict[str, Any],
    indices: np.ndarray,
    channels: Tuple[str, ...],
    max_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tạo mảng tín hiệu (N, C, T_pad) và valid_lens (N,) đã cắt đúng max_len (không rò rỉ độ dài)."""
    # Làm tròn T_pad lên bội số của 32 để ResNet-18 stride 32 không méo biên
    t_pad = ((max_len + 31) // 32) * 32
    n = len(indices)
    c = len(channels)
    arr = np.zeros((n, c, t_pad), dtype=np.float32)
    lens = np.zeros((n,), dtype=np.int64)

    for out_i, src_i in enumerate(indices):
        ii = int(src_i)
        vlen = min(int(split_cache["valid_len"][ii]), max_len)
        vlen = max(vlen, 1)
        lens[out_i] = vlen
        for ch_i, ch_name in enumerate(channels):
            seq = np.asarray(split_cache[ch_name][ii], dtype=np.float32)[:vlen]
            if ch_name == "log_probs":
                seq = np.clip(seq, -20.0, 0.0)
            elif ch_name == "z_t":
                seq = np.clip(seq, -15.0, 15.0)
            arr[out_i, ch_i, : len(seq)] = seq
    return arr, lens


def estimate_train_spec_stats(
    model: Any,
    x_tr: np.ndarray,
    l_tr: np.ndarray,
    device: Any,
    batch_size: int = 128,
) -> Tuple[Any, Any]:
    """Tính trung bình & độ lệch chuẩn toàn cục của ảnh phổ CHỈ trên tập train_w (chỉ vị trí hợp lệ)."""
    import torch

    model.eval()
    c = x_tr.shape[1]
    sum_c = torch.zeros(c, dtype=torch.float64, device=device)
    sq_c = torch.zeros(c, dtype=torch.float64, device=device)
    cnt_total = 0.0

    with torch.no_grad():
        for start in range(0, len(x_tr), batch_size):
            xb = torch.from_numpy(x_tr[start : start + batch_size]).to(device)
            lb = torch.from_numpy(l_tr[start : start + batch_size]).to(device)
            spec = model.cwt(xb, lb)  # (B, C, S, T)
            T = spec.shape[-1]
            S = spec.shape[2]
            mask = (torch.arange(T, device=device).unsqueeze(0) < lb.unsqueeze(1)).to(torch.float64)
            mask4 = mask.unsqueeze(1).unsqueeze(2)
            sf = spec.to(torch.float64) * mask4
            sum_c += sf.sum(dim=(0, 2, 3))
            sq_c += (sf * sf).sum(dim=(0, 2, 3))
            cnt_total += float(mask.sum().item() * S)

    mean = (sum_c / max(cnt_total, 1.0)).float()
    var = (sq_c / max(cnt_total, 1.0) - mean.to(torch.float64).square()).clamp_min(1e-6)
    std = var.sqrt().float()
    return mean, std


def predict_logits(
    model: Any,
    x_arr: np.ndarray,
    l_arr: np.ndarray,
    device: Any,
    batch_size: int = 128,
) -> np.ndarray:
    import torch

    model.eval()
    outs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(x_arr[start : start + batch_size]).to(device)
            lb = torch.from_numpy(l_arr[start : start + batch_size]).to(device)
            logits, _ = model(xb, lb)
            outs.append(logits.cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_single_run(
    spec: VariantSpec,
    lang: str,
    seed: int,
    dfs: Dict[str, pd.DataFrame],
    cache_splits: Dict[str, Any],
    out_dir: Path,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    fpr_cap: float = DEFAULT_FPR_CAP,
) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from .models import MultiClassWeightedCrossEntropy, SmallCNNBaseline, WaveDetectResNet18

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Không phát hiện GPU CUDA. Theo quy tắc dự án, huấn luyện WaveDetect chỉ chạy trên Colab/Kaggle GPU."
        )
    device = torch.device("cuda")
    set_all_seeds(seed)

    tr_df = dfs["train_w"]
    dev_df = dfs["val_dev"]
    cal_df = dfs["val_cal"]

    tr_idx = tr_df.index[tr_df["lang"] == lang].to_numpy()
    dev_idx = dev_df.index[dev_df["lang"] == lang].to_numpy()
    cal_idx = cal_df.index[cal_df["lang"] == lang].to_numpy()

    x_tr, l_tr = build_padded_signal_tensor(cache_splits["train_w"], tr_idx, spec.channels, spec.max_len)
    y_tr = tr_df.loc[tr_idx, "y"].to_numpy(dtype=np.int64)
    w_tr = tr_df.loc[tr_idx, "weight"].to_numpy(dtype=np.float32)

    x_dev, l_dev = build_padded_signal_tensor(cache_splits["val_dev"], dev_idx, spec.channels, spec.max_len)
    y_dev = dev_df.loc[dev_idx, "y"].to_numpy(dtype=np.int64)

    x_cal, l_cal = build_padded_signal_tensor(cache_splits["val_cal"], cal_idx, spec.channels, spec.max_len)
    y_cal = cal_df.loc[cal_idx, "y"].to_numpy(dtype=np.int64)

    if spec.arch == "resnet18":
        model: Any = WaveDetectResNet18(
            cwt_mode=spec.cwt_mode,
            in_channels=len(spec.channels),
            use_spec_aug=(spec.cwt_mode == "clean"),
        ).to(device)
    else:
        model = SmallCNNBaseline(in_channels=len(spec.channels)).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Chuẩn hóa ảnh phổ toàn cục theo train_w (chỉ áp dụng cho A_clean & SmallCNN; A_raw giữ nguyên phổ thô sát tác giả)
    if spec.cwt_mode == "clean":
        s_mean, s_std = estimate_train_spec_stats(model, x_tr, l_tr, device)
        model.set_spec_norm(s_mean, s_std)

    ds_tr = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(l_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(w_tr),
    )
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    criterion = MultiClassWeightedCrossEntropy(label_smoothing=0.05 if spec.cwt_mode == "clean" else 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{spec.name}_{lang}_s{seed}.pt"

    best_auc = -1.0
    best_ep = 0
    no_improve = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    print(
        f"\n[01] {spec.name} | lang={lang.upper()} | seed={seed} | "
        f"train={len(tr_idx)} val_dev={len(dev_idx)} val_cal={len(cal_idx)} | params={n_params:,}"
    )

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, lb, yb, wb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            lb = lb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)

            logits, _ = model(xb, lb)
            loss = criterion(logits, yb, wb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item())

        scheduler.step()
        tr_loss = tot_loss / max(len(tr_loader), 1)
        dev_logits = predict_logits(model, x_dev, l_dev, device)
        dev_probs = softmax_np(dev_logits)
        dev_met = evaluate_3cls(y_dev, dev_probs)
        auc = dev_met["auroc_ovr_macro"]
        mf1 = dev_met["macro_f1"]

        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 5),
                "val_dev_auroc": round(auc, 5),
                "val_dev_macro_f1": round(mf1, 5),
                "val_dev_fpr_h": round(dev_met["fpr_human_any"], 5),
                "val_dev_f1_collab": round(dev_met["per_class"]["collab"]["f1"], 5),
            }
        )

        if auc > best_auc + 1e-5:
            best_auc = auc
            best_ep = ep
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs or no_improve == patience:
            print(
                f"  ep {ep:2d}/{epochs} | loss={tr_loss:.4f} | val_dev AUROC={auc:.4f} "
                f"MacroF1={mf1:.4f} F1_Co={dev_met['per_class']['collab']['f1']:.4f} "
                f"FPR_H={dev_met['fpr_human_any']:.4f} (best={best_auc:.4f} @ep{best_ep})"
            )
        if no_improve >= patience:
            print(f"  -> Early stopping tại epoch {ep} (không cải thiện sau {patience} epoch).")
            break

    elapsed = time.time() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    dev_logits = predict_logits(model, x_dev, l_dev, device)
    dev_probs = softmax_np(dev_logits)
    cal_logits = predict_logits(model, x_cal, l_cal, device)
    cal_probs_raw = softmax_np(cal_logits)

    # Hiệu chỉnh Temperature + Bias kiểm soát FPR_H CHỈ trên val_cal
    cal_fit = fit_temp_bias_constrained(cal_logits, y_cal, max_fpr_human=fpr_cap)
    cal_probs_tuned = apply_temp_bias(
        cal_logits,
        cal_fit["temperature"],
        np.asarray(cal_fit["bias"], dtype=np.float64),
    )

    # Đánh giá phân tầng trên val_cal (độ dài & nguồn sinh)
    cal_sub_df = cal_df.loc[cal_idx].reset_index(drop=True)
    by_len = evaluate_by_group(cal_sub_df, cal_probs_raw, group_col="len_bin")
    by_model = evaluate_by_group(cal_sub_df, cal_probs_raw, group_col="model")

    return {
        "variant": spec.name,
        "arch": spec.arch,
        "cwt_mode": spec.cwt_mode,
        "channels": list(spec.channels),
        "max_len": spec.max_len,
        "lang": lang,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_ep,
        "train_time_s": round(elapsed, 2),
        "ckpt_path": str(ckpt_path),
        "history": history,
        "val_dev_raw": evaluate_3cls(y_dev, dev_probs),
        "val_cal_raw": evaluate_3cls(y_cal, cal_probs_raw),
        "val_cal_calibrated": evaluate_3cls(y_cal, cal_probs_tuned),
        "calibration_params": cal_fit,
        "val_cal_by_len_bin": by_len,
        "val_cal_by_model": by_model,
    }


def run_stats51_secondary(
    langs: Sequence[str],
    seeds: Sequence[int],
    dfs: Dict[str, pd.DataFrame],
    cache_splits: Dict[str, Any],
) -> Dict[str, Any]:
    """Mốc phụ Stats-only 51 đặc trưng (HistGradientBoosting) trên cùng dữ liệu sạch val_dev / val_cal."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    print("\n[01] Chạy mốc phụ Stats51 (HistGradientBoosting, bất biến độ dài)...")
    raw_stats: Dict[str, np.ndarray] = {}
    for sp in ("train_w", "val_dev", "val_cal"):
        ps = cache_splits[sp]["probs"]
        lps = cache_splits[sp]["log_probs"]
        raw_stats[sp] = np.stack([extract_stats51_np(p, lp) for p, lp in zip(ps, lps)], axis=0)

    results: Dict[str, Any] = {}
    for lang in langs:
        tr_df, dev_df, cal_df = dfs["train_w"], dfs["val_dev"], dfs["val_cal"]
        tr_idx = tr_df.index[tr_df["lang"] == lang].to_numpy()
        dev_idx = dev_df.index[dev_df["lang"] == lang].to_numpy()
        cal_idx = cal_df.index[cal_df["lang"] == lang].to_numpy()

        seed_runs_dev, seed_runs_cal = [], []
        for s in seeds:
            clf = HistGradientBoostingClassifier(
                max_iter=350,
                learning_rate=0.05,
                max_depth=6,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=s,
            )
            clf.fit(
                raw_stats["train_w"][tr_idx],
                tr_df.loc[tr_idx, "y"].to_numpy(),
                sample_weight=tr_df.loc[tr_idx, "weight"].to_numpy(),
            )
            p_dev = clf.predict_proba(raw_stats["val_dev"][dev_idx])
            p_cal = clf.predict_proba(raw_stats["val_cal"][cal_idx])
            seed_runs_dev.append(evaluate_3cls(dev_df.loc[dev_idx, "y"].to_numpy(), p_dev))
            seed_runs_cal.append(evaluate_3cls(cal_df.loc[cal_idx, "y"].to_numpy(), p_cal))
        results[lang] = {
            "val_dev_summary": summarize_multiseed(seed_runs_dev),
            "val_cal_summary": summarize_multiseed(seed_runs_cal),
        }
        s_cal = results[lang]["val_cal_summary"]
        print(
            f"  [Stats51/{lang.upper()}] val_cal AUROC={s_cal['auroc_ovr_macro']['mean']:.4f} "
            f"| MacroF1={s_cal['macro_f1']['mean']:.4f} | F1_Co={s_cal['collab_f1']['mean']:.4f} "
            f"| FPR_H={s_cal['fpr_human_any']['mean']:.4f}"
        )
    return results


def run_baseline_a_suite(
    data_dir: Path,
    cache_path: Path,
    out_dir: Path,
    variants: Sequence[str],
    langs: Sequence[str] = SUPPORTED_LANGS,
    seeds: Sequence[int] = SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    fpr_cap: float = DEFAULT_FPR_CAP,
    run_secondary: bool = False,
) -> Dict[str, Any]:
    """Chạy toàn bộ bộ Baseline A & chẩn đoán Collab trên val_dev / val_cal (KHÔNG mở test_locked)."""
    import torch

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Khẳng định an toàn: chỉ nạp 3 tập hợp lệ, tuyệt đối không đụng test_locked
    dfs = {
        sp: pd.read_json(data_dir / f"{sp}.jsonl", lines=True)
        for sp in ("train_w", "val_dev", "val_cal")
    }
    cache_payload = torch.load(cache_path, weights_only=False)
    cache_splits = cache_payload["splits"]

    run_variants = list(variants)
    if run_secondary and "small_cnn_3ch_512" not in run_variants:
        run_variants.append("small_cnn_3ch_512")

    all_runs: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for vname in run_variants:
        if vname not in VARIANT_REGISTRY:
            raise ValueError(f"Biến thể không hợp lệ: {vname}. Hỗ trợ: {list(VARIANT_REGISTRY)}")
        spec = VARIANT_REGISTRY[vname]
        for lang in langs:
            per_seed_dev, per_seed_cal_raw, per_seed_cal_tuned = [], [], []
            for seed in seeds:
                res = train_single_run(
                    spec=spec,
                    lang=lang,
                    seed=seed,
                    dfs=dfs,
                    cache_splits=cache_splits,
                    out_dir=out_dir,
                    epochs=epochs,
                    patience=patience,
                    batch_size=batch_size,
                    lr=lr,
                    fpr_cap=fpr_cap,
                )
                all_runs.append(res)
                per_seed_dev.append(res["val_dev_raw"])
                per_seed_cal_raw.append(res["val_cal_raw"])
                per_seed_cal_tuned.append(res["val_cal_calibrated"])

            sum_cal_raw = summarize_multiseed(per_seed_cal_raw)
            sum_cal_tuned = summarize_multiseed(per_seed_cal_tuned)
            summary_rows.append(
                {
                    "variant": vname,
                    "lang": lang,
                    "cwt_mode": spec.cwt_mode,
                    "channels": "+".join(spec.channels),
                    "max_len": spec.max_len,
                    "val_cal_auroc_mean": sum_cal_raw["auroc_ovr_macro"]["mean"],
                    "val_cal_auroc_std": sum_cal_raw["auroc_ovr_macro"]["std"],
                    "val_cal_macro_f1_mean": sum_cal_raw["macro_f1"]["mean"],
                    "val_cal_macro_f1_std": sum_cal_raw["macro_f1"]["std"],
                    "val_cal_f1_human": sum_cal_raw["human_f1"]["mean"],
                    "val_cal_f1_collab": sum_cal_raw["collab_f1"]["mean"],
                    "val_cal_f1_ai": sum_cal_raw["AI_f1"]["mean"],
                    "val_cal_fpr_h_raw": sum_cal_raw["fpr_human_any"]["mean"],
                    "val_cal_fpr_h_to_collab": sum_cal_raw["fpr_human_as_collab"]["mean"],
                    "val_cal_fpr_h_to_ai": sum_cal_raw["fpr_human_as_ai"]["mean"],
                    "val_cal_tpr_ai_1pct": sum_cal_raw["tpr_ai_at_1pct_fpr"]["mean"],
                    "val_cal_macro_f1_cal": sum_cal_tuned["macro_f1"]["mean"],
                    "val_cal_fpr_h_cal": sum_cal_tuned["fpr_human_any"]["mean"],
                    "val_cal_rec_collab_cal": sum_cal_tuned["collab_recall"]["mean"],
                }
            )

    secondary_stats51 = None
    if run_secondary:
        secondary_stats51 = run_stats51_secondary(langs, seeds, dfs, cache_splits)

    summary_df = pd.DataFrame(summary_rows)
    csv_path = out_dir / "baseline_a_summary_val_cal.csv"
    summary_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    report = {
        "protocol_note": "Đánh giá nghiêm ngặt trên val_dev (chọn checkpoint) và val_cal (chẩn đoán & hiệu chỉnh). KHÔNG mở test_locked.",
        "cache_meta": cache_payload.get("meta", {}),
        "seeds": list(seeds),
        "fpr_cap": fpr_cap,
        "summary_table": summary_rows,
        "secondary_stats51": secondary_stats51,
        "runs": all_runs,
    }
    json_path = out_dir / "baseline_a_results.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    write_sha256_manifest([csv_path, json_path], out_dir / "SHA256.txt")
    print(f"\n[01] Hoàn tất Baseline A! Bảng tổng hợp đã lưu tại: {csv_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="01 — Huấn luyện Baseline A (3 seed) & chẩn đoán Collab")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--cache_path", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["a_raw_p_512", "a_clean_p_512", "a_clean_z_512", "a_clean_3ch_512", "a_clean_p_256"],
    )
    parser.add_argument("--langs", nargs="+", default=list(SUPPORTED_LANGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--fpr_cap", type=float, default=DEFAULT_FPR_CAP)
    parser.add_argument("--run_secondary", action="store_true")
    args = parser.parse_args()

    run_baseline_a_suite(
        data_dir=args.data_dir,
        cache_path=args.cache_path,
        out_dir=args.out_dir,
        variants=args.variants,
        langs=args.langs,
        seeds=args.seeds,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        fpr_cap=args.fpr_cap,
        run_secondary=args.run_secondary,
    )


if __name__ == "__main__":
    main()
