"""Trích xuất 1 lượt chuỗi xác suất, z_t giải tích và mean_hidden từ Qwen2.5-0.5B đóng băng.

Một lượt suy luận duy nhất (MAX_LEN = 512, fp16) phục vụ chung cho cả 4 biến thể A / B / C / D:
- probs       : p_t = P(x_t | x_<t)  (float16, độ dài valid_len)
- log_probs   : l_t = log P(x_t | x_<t) (float16, độ dài valid_len)
- z_t         : (l_t - mu_t) / sigma_t với mu_t, sigma_t tính giải tích theo toàn bộ từ vựng V
- mean_hidden : trung bình lớp ẩn cuối trên các token hợp lệ (float16, vector 896 chiều cho nhánh C & D)
- valid_len   : số token có xác suất hợp lệ (= số token đầu vào - 1)

Mặc định CHỈ trích xuất trên train_w, val_dev, val_cal, val_full100; KHÔNG đụng test_locked trừ khi
truyền tường minh --include_test_cache ở giai đoạn khóa mô hình cuối cùng.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import HIDDEN_DIM, MAX_LEN, SURROGATE_MODEL
from .metrics import sha256_file

DEFAULT_DEV_SPLITS = ("train_w", "val_dev", "val_cal", "val_full100")


def _extract_unique_texts(
    texts: Sequence[str],
    model_name: str = SURROGATE_MODEL,
    max_len: int = MAX_LEN,
    batch_size: int = 16,
    log_every: int = 200,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    """Chạy 1 lượt Qwen2.5-0.5B trên GPU với sắp xếp theo độ dài và chia tiểu-lô theo từ vựng để chống tràn VRAM."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Không phát hiện GPU CUDA. Theo quy tắc dự án, trích xuất Qwen2.5-0.5B chỉ chạy trên Google Colab/Kaggle GPU."
        )

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[QwenCache] Nạp {model_name} trên {torch.cuda.get_device_name(0)} (dtype={dtype}, max_len={max_len})")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    enc = tokenizer(list(texts), truncation=True, max_length=max_len, add_special_tokens=True)
    input_ids_list: List[List[int]] = enc["input_ids"]
    order = np.argsort([len(ids) for ids in input_ids_list])

    n_total = len(texts)
    probs_out: List[np.ndarray] = [np.empty(0, dtype=np.float16)] * n_total
    logp_out: List[np.ndarray] = [np.empty(0, dtype=np.float16)] * n_total
    zt_out: List[np.ndarray] = [np.empty(0, dtype=np.float16)] * n_total
    hidden_dim = int(getattr(lm.config, "hidden_size", HIDDEN_DIM))
    mean_hidden_out = np.zeros((n_total, hidden_dim), dtype=np.float16)
    valid_lens_out = np.zeros((n_total,), dtype=np.int32)

    t0 = time.time()
    n_batches = (n_total + batch_size - 1) // batch_size
    has_split_head = hasattr(lm, "model") and hasattr(lm, "lm_head")

    with torch.no_grad():
        for bi, start in enumerate(range(0, n_total, batch_size), 1):
            idxs = order[start : start + batch_size]
            seqs = [input_ids_list[int(i)] for i in idxs]
            maxlen_b = max(len(s) for s in seqs)

            if maxlen_b < 2:
                for i in idxs:
                    ii = int(i)
                    probs_out[ii] = np.array([0.5], dtype=np.float16)
                    logp_out[ii] = np.array([-0.693], dtype=np.float16)
                    zt_out[ii] = np.array([0.0], dtype=np.float16)
                    valid_lens_out[ii] = 1
                continue

            bs_cur = len(seqs)
            batch_ids = torch.full((bs_cur, maxlen_b), pad_id, dtype=torch.long)
            batch_mask = torch.zeros((bs_cur, maxlen_b), dtype=torch.long)
            lengths: List[int] = []
            for j, s in enumerate(seqs):
                L = len(s)
                lengths.append(L)
                batch_ids[j, :L] = torch.tensor(s, dtype=torch.long)
                batch_mask[j, :L] = 1

            batch_ids = batch_ids.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=dtype):
                if has_split_head:
                    last_h = lm.model(
                        input_ids=batch_ids,
                        attention_mask=batch_mask,
                        use_cache=False,
                    ).last_hidden_state  # (B, T, H)
                else:
                    out = lm(
                        input_ids=batch_ids,
                        attention_mask=batch_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    last_h = out.hidden_states[-1]
                    full_logits = out.logits

            # 1. Trung bình lớp ẩn cuối CHỈ trên token hợp lệ (loại hoàn toàn padding)
            mask_f = batch_mask.unsqueeze(-1).float()
            h_sum = (last_h.float() * mask_f).sum(dim=1)
            h_den = mask_f.sum(dim=1).clamp_min(1.0)
            mean_h_np = (h_sum / h_den).cpu().numpy().astype(np.float16)

            # 2. Tính log_probs, probs và z_t giải tích theo tiểu-lô nhỏ để không tràn VRAM (V ~ 152k)
            shift_targets = batch_ids[:, 1:]
            tm1 = maxlen_b - 1
            logp_buf = torch.empty((bs_cur, tm1), dtype=torch.float32, device=device)
            zt_buf = torch.empty((bs_cur, tm1), dtype=torch.float32, device=device)

            sub_bs = 1 if tm1 > 256 else 2
            for r in range(0, bs_cur, sub_bs):
                re_end = min(r + sub_bs, bs_cur)
                if has_split_head:
                    with torch.autocast("cuda", dtype=dtype):
                        sub_logits = lm.lm_head(last_h[r:re_end, :-1, :])
                    sub_logits = sub_logits.float()
                else:
                    sub_logits = full_logits[r:re_end, :-1, :].float()

                lprobs = F.log_softmax(sub_logits, dim=-1)
                obs_lp = lprobs.gather(dim=-1, index=shift_targets[r:re_end].unsqueeze(-1)).squeeze(-1)
                probs_dist = lprobs.exp()
                mu = (probs_dist * lprobs).sum(dim=-1)
                diff = lprobs - mu.unsqueeze(-1)
                var = (probs_dist * diff.square()).sum(dim=-1).clamp_min(1e-6)
                z_val = (obs_lp - mu) / var.sqrt()

                logp_buf[r:re_end] = obs_lp
                zt_buf[r:re_end] = z_val
                del sub_logits, lprobs, probs_dist, diff

            lp_np = logp_buf.cpu().numpy()
            p_np = np.exp(np.clip(lp_np, -50.0, 0.0))
            z_np = np.clip(zt_buf.cpu().numpy(), -20.0, 20.0)

            for j, i in enumerate(idxs):
                ii = int(i)
                vlen = max(lengths[j] - 1, 1)
                probs_out[ii] = p_np[j, :vlen].astype(np.float16)
                logp_out[ii] = lp_np[j, :vlen].astype(np.float16)
                zt_out[ii] = z_np[j, :vlen].astype(np.float16)
                mean_hidden_out[ii] = mean_h_np[j]
                valid_lens_out[ii] = vlen

            del last_h, logp_buf, zt_buf
            if not has_split_head:
                del full_logits

            if bi % log_every == 0 or bi == n_batches:
                done = min(start + batch_size, n_total)
                print(
                    f"  [QwenCache] batch {bi:4d}/{n_batches} ({done:6d}/{n_total:6d} văn bản duy nhất) | "
                    f"{time.time() - t0:6.1f}s",
                    flush=True,
                )

    del lm, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return probs_out, logp_out, zt_out, mean_hidden_out, valid_lens_out


def build_qwen_cache(
    data_dir: Path,
    cache_path: Path,
    model_name: str = SURROGATE_MODEL,
    max_len: int = MAX_LEN,
    batch_size: int = 16,
    include_test_cache: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Xây tệp cache 1 lượt trên Drive cho các tập chuẩn (bỏ qua test_locked theo mặc định)."""
    import torch

    data_dir = Path(data_dir)
    cache_path = Path(cache_path)

    if cache_path.exists() and not force_rebuild:
        print(f"[QwenCache] Đã tồn tại cache tại {cache_path} (dùng --force_rebuild nếu muốn tạo lại).")
        return cache_path

    split_files: Dict[str, Path] = {sp: data_dir / f"{sp}.jsonl" for sp in DEFAULT_DEV_SPLITS}
    if include_test_cache:
        print("[Cảnh báo] Đã bật --include_test_cache: trích xuất thêm cache cho test_locked!")
        test_dir = data_dir / "test_locked"
        for sp in ("test_main", "test_full100", "test_short"):
            split_files[sp] = test_dir / f"{sp}.jsonl"

    split_dfs: Dict[str, pd.DataFrame] = {}
    split_hashes: Dict[str, str] = {}
    for sp, fp in split_files.items():
        if not fp.exists():
            raise FileNotFoundError(f"Thiếu tệp dữ liệu đã tiền xử lý: {fp}")
        split_dfs[sp] = pd.read_json(fp, lines=True)
        split_hashes[sp] = sha256_file(fp)

    # Khử trùng văn bản giữa các tập (vd: val_dev/val_cal là tập con của val_full100) để chỉ chạy LM 1 lần
    unique_texts: List[str] = []
    text_to_uid: Dict[str, int] = {}
    split_uids: Dict[str, List[int]] = {}
    total_rows = 0
    for sp, df in split_dfs.items():
        uids: List[int] = []
        for txt in df["text"].tolist():
            if txt not in text_to_uid:
                text_to_uid[txt] = len(unique_texts)
                unique_texts.append(txt)
            uids.append(text_to_uid[txt])
        split_uids[sp] = uids
        total_rows += len(df)

    print(
        f"[QwenCache] Tổng số dòng={total_rows:,} -> văn bản duy nhất={len(unique_texts):,} "
        f"(tiết kiệm {total_rows - len(unique_texts):,} lượt suy luận LM)"
    )

    u_probs, u_logp, u_zt, u_hidden, u_lens = _extract_unique_texts(
        unique_texts,
        model_name=model_name,
        max_len=max_len,
        batch_size=batch_size,
    )

    payload: Dict[str, object] = {
        "meta": {
            "surrogate_model": model_name,
            "max_len": max_len,
            "hidden_dim": int(u_hidden.shape[1]),
            "include_test_cache": include_test_cache,
            "splits_included": list(split_dfs.keys()),
            "split_sha256": split_hashes,
        },
        "splits": {},
    }
    splits_dict: Dict[str, Dict[str, object]] = {}
    for sp, uids in split_uids.items():
        idx_arr = np.asarray(uids, dtype=np.int64)
        splits_dict[sp] = {
            "uids": split_dfs[sp]["uid"].tolist(),
            "probs": [u_probs[u] for u in uids],
            "log_probs": [u_logp[u] for u in uids],
            "z_t": [u_zt[u] for u in uids],
            "mean_hidden": u_hidden[idx_arr],
            "valid_len": u_lens[idx_arr],
        }
    payload["splits"] = splits_dict

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"[QwenCache] Đã lưu cache hoàn chỉnh tại: {cache_path}")
    return cache_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích xuất 1 lượt cache Qwen2.5-0.5B (512 token)")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--cache_path", type=Path, required=True)
    parser.add_argument("--model_name", type=str, default=SURROGATE_MODEL)
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--include_test_cache", action="store_true")
    parser.add_argument("--force_rebuild", action="store_true")
    args = parser.parse_args()

    build_qwen_cache(
        data_dir=args.data_dir,
        cache_path=args.cache_path,
        model_name=args.model_name,
        max_len=args.max_len,
        batch_size=args.batch_size,
        include_test_cache=args.include_test_cache,
        force_rebuild=args.force_rebuild,
    )


if __name__ == "__main__":
    main()
