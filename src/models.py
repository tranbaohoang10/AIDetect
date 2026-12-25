"""Kiến trúc mô hình Baseline A (ResNet-18 3 lớp), mốc phụ (SmallCNN & Stats51) và hàm loss 3 lớp.

HỢP ĐỒNG GIAO DIỆN CHUNG (INTERFACE CONTRACT) cho 4 biến thể A / B / C / D:
Mọi mô hình nhánh phổ đều trả về tuple (logits, feat_a):
    - logits : (B, 3)   -> [human, collab, AI]
    - feat_a : (B, 256) -> vector đặc trưng phổ 256 chiều đưa thẳng vào Gated Fusion (Biến thể C & D).

Ghi chú sửa lỗi so với mã tác giả KaitongQin/WaveDetect (commit 7975b8f):
1. MultiClassWeightedCrossEntropy: hỗ trợ đủ 3 lớp kèm trọng số cân bằng (lang, len_bin) thay vì
   weighted_loss chỉ lọc labels == 0/1 (bỏ rơi lớp 2) của mã tác giả.
2. Masked Spatial-Temporal Pooling: chỉ lấy trung bình trên các cột thời gian hợp lệ (sau stride 32)
   để chống pha loãng tín hiệu bởi phần padding mà KHÔNG dùng F.interpolate về 128 gây méo tần số.
3. Chuẩn hóa toàn cục theo train_w (channel-wise mean/std): bảo toàn biên độ phổ toàn văn bản thay vì
   z-score từng mẫu làm xóa sạch thông tin độ lớn dao động.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .config import EMBED_DIM, NUM_CLASSES


# ============================================================
# 1. Trích xuất 51 đặc trưng thống kê bất biến độ dài (mốc phụ Stats-only HGB)
# ============================================================
def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(c) else c


def _skew_kurt(x: np.ndarray) -> Tuple[float, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x)) + 1e-8
    z = (x - mu) / sd
    return float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)


def extract_stats51_np(p_arr: np.ndarray, lp_arr: np.ndarray) -> np.ndarray:
    """Trích xuất 51 đặc trưng thống kê bất biến độ dài từ (p_t, log p_t) — tuyệt đối không đưa độ dài vào."""
    p = np.clip(np.asarray(p_arr, dtype=np.float32), 1e-7, 1.0)
    lp = np.clip(np.asarray(lp_arr, dtype=np.float32), -20.0, 0.0)
    dlp = np.diff(lp) if len(lp) > 1 else np.array([0.0], dtype=np.float32)
    adlp = np.abs(dlp)
    dp = np.diff(p) if len(p) > 1 else np.array([0.0], dtype=np.float32)
    adp = np.abs(dp)

    feats = []
    # 1. Phân bố xác suất p_t (10 đặc trưng)
    pq = np.quantile(p, [0.1, 0.25, 0.5, 0.75, 0.9])
    feats += [
        float(p.mean()),
        float(p.std()),
        *pq.tolist(),
        float((p < 0.05).mean()),
        float((p < 0.2).mean()),
        float((p > 0.8).mean()),
    ]

    # 2. Phân bố log p_t (11 đặc trưng — giữ nguyên mức perplexity gốc)
    lpq = np.quantile(lp, [0.1, 0.25, 0.5, 0.75, 0.9])
    sk, ku = _skew_kurt(lp)
    log_ppl = float(np.log1p(np.exp(np.clip(-lp.mean(), 0.0, 10.0))))
    feats += [
        float(lp.mean()),
        float(lp.std()),
        *lpq.tolist(),
        float(lp.min()),
        sk,
        ku,
        log_ppl,
    ]

    # 3. Độ giật cục bộ / burstiness (11 đặc trưng)
    adlpq = np.quantile(adlp, [0.5, 0.9])
    dlpq = np.quantile(dlp, [0.1, 0.9])
    feats += [
        float(adlp.mean()),
        float(adlp.std()),
        float(adlpq[0]),
        float(adlpq[1]),
        float(adlp.max()),
        float(dlp.std()),
        float(dlpq[0]),
        float(dlpq[1]),
        float(adp.mean()),
        float(adp.std()),
        float(np.quantile(adp, 0.9)),
    ]

    # 4. Dịch chuyển phong cách giữa 2 nửa & 4 phần tư (8 đặc trưng — nhạy với lớp Collab)
    L = len(lp)
    mid = max(L // 2, 1)
    h1, h2 = lp[:mid], (lp[mid:] if mid < L else lp[:mid])
    p1, p2 = p[:mid], (p[mid:] if mid < L else p[:mid])
    q_chunks = [c for c in np.array_split(lp, 4) if len(c) > 0]
    pq_chunks = [c for c in np.array_split(p, 4) if len(c) > 0]
    q_means = np.array([c.mean() for c in q_chunks])
    q_stds = np.array([c.std() for c in q_chunks])
    pq_means = np.array([c.mean() for c in pq_chunks])
    feats += [
        float(abs(h1.mean() - h2.mean())),
        float(h2.mean() - h1.mean()),
        float(abs(h1.std() - h2.std())),
        float(q_means.max() - q_means.min()),
        float(q_means.std()),
        float(q_stds.std()),
        float(p2.mean() - p1.mean()),
        float(pq_means.max() - pq_means.min()),
    ]

    # 5. Biến thiên trên 8 phân đoạn bằng nhau (7 đặc trưng)
    s_chunks = [c for c in np.array_split(lp, 8) if len(c) > 0]
    sp_chunks = [c for c in np.array_split(p, 8) if len(c) > 0]
    sm = np.array([c.mean() for c in s_chunks])
    ss = np.array([c.std() for c in s_chunks])
    sh = np.array([(c > 0.5).mean() for c in sp_chunks])
    sdiff = np.abs(np.diff(sm)) if len(sm) > 1 else np.array([0.0])
    feats += [
        float(sm.std()),
        float(sm.max() - sm.min()),
        float(sdiff.mean()),
        float(ss.std()),
        float(ss.max() - ss.min()),
        float(sh.std()),
        float(sh.max() - sh.min()),
    ]

    # 6. Tự tương quan lag-1 và lag-2 (4 đặc trưng)
    feats += [
        _safe_corr(lp[:-1], lp[1:]) if L > 2 else 0.0,
        _safe_corr(lp[:-2], lp[2:]) if L > 3 else 0.0,
        _safe_corr(p[:-1], p[1:]) if L > 2 else 0.0,
        _safe_corr(p[:-2], p[2:]) if L > 3 else 0.0,
    ]
    arr = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


# ============================================================
# 2. Các mô-đun PyTorch (ResNet-18, SmallCNN, Loss 3 lớp)
# ============================================================
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import resnet18

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


if _HAS_TORCH:
    from .wavelet import AuthorWaveletCWT, CleanMorletCWT

    class MultiClassWeightedCrossEntropy(nn.Module):
        """Cross-Entropy 3 lớp có trọng số mẫu (cân bằng ngôn ngữ x độ dài) & label smoothing."""

        def __init__(self, label_smoothing: float = 0.0) -> None:
            super().__init__()
            self.label_smoothing = label_smoothing

        def forward(
            self,
            logits: torch.Tensor,
            targets: torch.Tensor,
            sample_weights: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            per_sample = F.cross_entropy(
                logits,
                targets,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            if sample_weights is not None:
                return (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)
            return per_sample.mean()

    def spec_augment_batch(
        spec: torch.Tensor,
        max_freq_mask: int = 4,
        max_time_mask: int = 24,
        p: float = 0.5,
    ) -> torch.Tensor:
        """Che ngẫu nhiên dải thang/thời gian khi huấn luyện để giảm quá khớp trên ảnh phổ."""
        if not spec.requires_grad and p <= 0.0:
            return spec
        out = spec.clone()
        B, _, H, W = out.shape
        for i in range(B):
            if torch.rand(1, device=spec.device).item() > p:
                continue
            if H > 2 and max_freq_mask > 0:
                f_len = int(torch.randint(1, min(max_freq_mask, H - 1) + 1, (1,)).item())
                f0 = int(torch.randint(0, H - f_len + 1, (1,)).item())
                out[i, :, f0 : f0 + f_len, :] = 0.0
            if W > 4 and max_time_mask > 0:
                t_len = int(torch.randint(1, min(max_time_mask, W - 1) + 1, (1,)).item())
                t0 = int(torch.randint(0, W - t_len + 1, (1,)).item())
                out[i, :, :, t0 : t0 + t_len] = 0.0
        return out

    def masked_temporal_avg_pool(
        feat_map: torch.Tensor,
        valid_lens: torch.Tensor,
        total_stride: int,
    ) -> torch.Tensor:
        """Lấy trung bình không gian-thời gian CHỈ trên vùng token hợp lệ (chống pha loãng padding)."""
        B, C, H, W = feat_map.shape
        w_valid = torch.clamp(
            torch.ceil(valid_lens.float() / float(total_stride)).long(),
            min=1,
            max=W,
        )
        w_idx = torch.arange(W, device=feat_map.device).unsqueeze(0)  # (1, W)
        mask = (w_idx < w_valid.unsqueeze(1)).to(feat_map.dtype)  # (B, W)
        mask_4d = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, W)
        denom = (H * mask.sum(dim=1, keepdim=True)).clamp_min(1.0)  # (B, 1)
        return (feat_map * mask_4d).sum(dim=(2, 3)) / denom

    class WaveDetectResNet18(nn.Module):
        """Biến thể A (Baseline chuẩn): CWT + ResNet-18 3 lớp tuân thủ Hợp đồng Giao diện (logits, feat_a_256).

        Hỗ trợ hai chế độ đối chứng trực tiếp:
        - cwt_mode="author" (A_raw): Morlet thực 16 thang cố định, lặp 3 kênh như mã tác giả 7975b8f.
        - cwt_mode="clean"  (A_clean): Complex Morlet 48 thang zero-mean rời rạc + chặn Nyquist +
          chuẩn hóa toàn cục theo train_w + masked temporal pooling.
        """

        def __init__(
            self,
            cwt_mode: str = "clean",
            in_channels: int = 1,
            num_classes: int = NUM_CLASSES,
            embed_dim: int = EMBED_DIM,
            dropout: float = 0.3,
            use_spec_aug: bool = True,
        ) -> None:
            super().__init__()
            if cwt_mode not in ("author", "clean"):
                raise ValueError(f"cwt_mode phải là 'author' hoặc 'clean', nhận '{cwt_mode}'")
            self.cwt_mode = cwt_mode
            self.in_channels = in_channels
            self.use_spec_aug = use_spec_aug

            if cwt_mode == "author":
                self.cwt: nn.Module = AuthorWaveletCWT()
                resnet_in_ch = 3 if in_channels == 1 else in_channels
            else:
                self.cwt = CleanMorletCWT()
                resnet_in_ch = in_channels

            # Bộ đệm chuẩn hóa toàn cục theo train_w (KHÔNG z-score từng mẫu!)
            self.register_buffer("spec_mean", torch.zeros(1, in_channels, 1, 1))
            self.register_buffer("spec_std", torch.ones(1, in_channels, 1, 1))

            backbone = resnet18(weights=None)
            if resnet_in_ch != 3:
                backbone.conv1 = nn.Conv2d(
                    resnet_in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False
                )
            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4
            self.total_stride = 32  # conv1(2) * maxpool(2) * layer2(2) * layer3(2) * layer4(2)

            # Chiếu về vector a (256 chiều) theo Hợp đồng Giao diện chung cho nhánh C & D
            self.proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(512, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
            )
            self.classifier = nn.Linear(embed_dim, num_classes)

        def set_spec_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
            """Nạp thống kê (mean, std) ảnh phổ tính duy nhất trên tập train_w."""
            self.spec_mean.copy_(mean.view(1, self.in_channels, 1, 1).to(self.spec_mean.device))
            self.spec_std.copy_(std.clamp_min(1e-5).view(1, self.in_channels, 1, 1).to(self.spec_std.device))

        def compute_scalogram(self, signals: torch.Tensor, valid_lens: torch.Tensor) -> torch.Tensor:
            return self.cwt(signals, valid_lens)

        def forward(
            self,
            signals: torch.Tensor,
            valid_lens: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            spec = self.cwt(signals, valid_lens)  # (B, C, S, T)
            # Chuẩn hóa toàn cục theo train_w và giữ 0 ở phần padding
            T = spec.shape[-1]
            t_mask = (
                torch.arange(T, device=spec.device).unsqueeze(0) < valid_lens.unsqueeze(1)
            ).to(spec.dtype).unsqueeze(1).unsqueeze(2)
            spec = ((spec - self.spec_mean) / self.spec_std) * t_mask

            if self.training and self.use_spec_aug:
                spec = spec_augment_batch(spec, max_freq_mask=4, max_time_mask=24, p=0.5) * t_mask

            if self.cwt_mode == "author" and self.in_channels == 1:
                # Lặp 3 kênh như wavelet_spectrum.repeat(1, 3, 1, 1) trong mã tác giả 7975b8f
                spec = spec.repeat(1, 3, 1, 1)

            h = self.stem(spec)
            h = self.layer1(h)
            h = self.layer2(h)
            h = self.layer3(h)
            h = self.layer4(h)  # (B, 512, H', W')

            if self.cwt_mode == "clean":
                pooled = masked_temporal_avg_pool(h, valid_lens, total_stride=self.total_stride)
            else:
                # Chế độ author giữ global avg pool giống cnn_out.last_hidden_state.mean(dim=[2,3])
                pooled = h.mean(dim=(2, 3))

            feat_a = self.proj(pooled)  # (B, 256)
            logits = self.classifier(feat_a)  # (B, 3)
            return logits, feat_a

    class SmallCNNBaseline(nn.Module):
        """Mốc phụ (theo Đề cương mục 8.1): CNN 4 lớp nhẹ (~307k tham số) trên CleanMorletCWT."""

        def __init__(
            self,
            in_channels: int = 3,
            num_classes: int = NUM_CLASSES,
            embed_dim: int = EMBED_DIM,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.cwt = CleanMorletCWT()
            self.register_buffer("spec_mean", torch.zeros(1, in_channels, 1, 1))
            self.register_buffer("spec_std", torch.ones(1, in_channels, 1, 1))

            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
            )
            self.total_stride = 8
            self.proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(128, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
            )
            self.classifier = nn.Linear(embed_dim, num_classes)

        def set_spec_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
            self.spec_mean.copy_(mean.view(1, self.in_channels, 1, 1).to(self.spec_mean.device))
            self.spec_std.copy_(std.clamp_min(1e-5).view(1, self.in_channels, 1, 1).to(self.spec_std.device))

        def forward(
            self,
            signals: torch.Tensor,
            valid_lens: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            spec = self.cwt(signals, valid_lens)
            T = spec.shape[-1]
            t_mask = (
                torch.arange(T, device=spec.device).unsqueeze(0) < valid_lens.unsqueeze(1)
            ).to(spec.dtype).unsqueeze(1).unsqueeze(2)
            spec = ((spec - self.spec_mean) / self.spec_std) * t_mask
            if self.training:
                spec = spec_augment_batch(spec, max_freq_mask=4, max_time_mask=24, p=0.5) * t_mask
            h = self.features(spec)
            pooled = masked_temporal_avg_pool(h, valid_lens, total_stride=self.total_stride)
            feat_a = self.proj(pooled)
            logits = self.classifier(feat_a)
            return logits, feat_a
