"""Các bộ biến đổi Wavelet (CWT) cho WaveDetect: A_raw sát tác giả và A_clean an toàn Nyquist + zero-mean.

1. AuthorWaveletCWT (A_raw):
   Tái lập trực tiếp KaitongQin/WaveDetect (commit 7975b8f, model/wavedetect.py):
   - Hàm Morlet thực: exp(-0.5 * (t / sigma)^2) * cos(2*pi*freq0*t), t = linspace(-2, 2, 128) / s.
   - 16 thang tuyến tính từ 1 đến 16, chuẩn hóa L1, đầu ra |W|.
   - Sửa đúng 1 lỗi kỹ thuật cắt chiều dài: do kernel chẵn 128 + padding 64 tạo chiều dài T+1 ở mã gốc,
     ta cắt chính xác về valid_len và che 0 phần padding.

2. CleanMorletCWT (A_clean):
   Complex Morlet giải tích khắc phục triệt để 2 lỗ hổng toán học đã kiểm toán ở mã tác giả & bản sơ bộ:
   - Điều kiện biên Nyquist bắt buộc: (omega0 + 1) / s_min < pi  (mặc định omega0=5.0, s_min=2.0 -> 3.0 < 3.14159).
   - Điều kiện zero-mean rời rạc chính xác (không bệ dư ngoài miền Gaussian):
       w_s(t) = exp(-t^2 / (2 * s^2))
       kappa_s = sum_t [ w_s(t) * exp(i * omega0 * t / s) ] / sum_t [ w_s(t) ]
       psi_s(t) = w_s(t) * (exp(i * omega0 * t / s) - kappa_s)
       psi_s    <- psi_s / ||psi_s||_2
     Bảo đảm |sum_t psi_s(t)| < 1e-6 ở mọi thang và hoàn toàn khả vi theo (log s, omega0) cho Biến thể B!
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from .config import (
    AUTHOR_FREQ0,
    AUTHOR_KERNEL_SIZE,
    AUTHOR_NUM_SCALES,
    AUTHOR_SIGMA,
    CLEAN_KERNEL_HALF,
    CLEAN_NUM_SCALES,
    CLEAN_OMEGA0,
    CLEAN_SCALE_MAX,
    CLEAN_SCALE_MIN,
)

# ============================================================
# 1. Bộ tạo kernel thuần NumPy (dùng cho kiểm toán toán học & unit test CPU)
# ============================================================
def build_author_morlet_kernels_np(
    num_scales: int = AUTHOR_NUM_SCALES,
    kernel_size: int = AUTHOR_KERNEL_SIZE,
    freq0: float = AUTHOR_FREQ0,
    sigma: float = AUTHOR_SIGMA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tạo bộ lọc Morlet thực đúng theo mã nguồn tác giả KaitongQin/WaveDetect (7975b8f)."""
    time_axis = np.linspace(-2.0, 2.0, kernel_size, dtype=np.float64)
    scales = np.linspace(1.0, float(num_scales), num_scales, dtype=np.float64)
    kernels = np.zeros((num_scales, kernel_size), dtype=np.float64)
    for idx, s in enumerate(scales):
        t = time_axis / s
        w = np.exp(-0.5 * (t / sigma) ** 2) * np.cos(2.0 * math.pi * freq0 * t)
        w = w / (np.abs(w).sum() + 1e-6)
        kernels[idx] = w
    return scales, kernels


def build_clean_morlet_kernels_np(
    n_scales: int = CLEAN_NUM_SCALES,
    scale_min: float = CLEAN_SCALE_MIN,
    scale_max: float = CLEAN_SCALE_MAX,
    omega0: float = CLEAN_OMEGA0,
    kernel_half: int = CLEAN_KERNEL_HALF,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo bộ lọc Complex Morlet rời rạc zero-mean chính xác, chuẩn L2 và kiểm soát chặt Nyquist."""
    nyquist_edge = (omega0 + 1.0) / scale_min
    if nyquist_edge >= math.pi:
        raise ValueError(
            f"Vi phạm biên Nyquist: (omega0 + 1)/s_min = {nyquist_edge:.4f} >= pi ({math.pi:.4f}). "
            f"Hãy tăng scale_min hoặc giảm omega0."
        )

    scales = np.geomspace(scale_min, scale_max, n_scales, dtype=np.float64)
    t = np.arange(-kernel_half, kernel_half + 1, dtype=np.float64)  # Độ dài lẻ K = 2*H + 1

    # Vector hóa (S, K)
    t_norm = t[None, :] / scales[:, None]
    env = np.exp(-0.5 * (t_norm ** 2))
    cos_part = np.cos(omega0 * t_norm)
    sin_part = np.sin(omega0 * t_norm)

    env_sum = env.sum(axis=1, keepdims=True)
    kappa_re = (env * cos_part).sum(axis=1, keepdims=True) / env_sum
    kappa_im = (env * sin_part).sum(axis=1, keepdims=True) / env_sum

    psi_re = env * (cos_part - kappa_re)
    psi_im = env * (sin_part - kappa_im)

    # Chuẩn hóa năng lượng L2 = 1 trên mỗi thang (ngăn thang lớn lấn át theo độ rộng cửa sổ)
    l2_norm = np.sqrt((psi_re ** 2 + psi_im ** 2).sum(axis=1, keepdims=True) + 1e-12)
    psi_re = psi_re / l2_norm
    psi_im = psi_im / l2_norm
    return scales, psi_re, psi_im


def verify_wavelet_bank_np(
    scales: np.ndarray,
    psi_re: np.ndarray,
    psi_im: np.ndarray | None = None,
    omega0: float | None = None,
) -> Dict[str, float]:
    """Kiểm toán rò rỉ DC (|sum psi|), chuẩn L2 và biên Nyquist của một ngân hàng bộ lọc."""
    dc_re = np.abs(psi_re.sum(axis=1))
    if psi_im is not None:
        dc_im = np.abs(psi_im.sum(axis=1))
        dc_mag = np.sqrt(dc_re ** 2 + dc_im ** 2)
        l2 = np.sqrt((psi_re ** 2 + psi_im ** 2).sum(axis=1))
    else:
        dc_mag = dc_re
        l2 = np.sqrt((psi_re ** 2).sum(axis=1))

    res = {
        "n_scales": float(len(scales)),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
        "max_dc_leakage": float(dc_mag.max()),
        "mean_dc_leakage": float(dc_mag.mean()),
        "min_l2_norm": float(l2.min()),
        "max_l2_norm": float(l2.max()),
    }
    if omega0 is not None:
        res["max_center_rad"] = float(omega0 / scales.min())
        res["max_upper_bw_rad"] = float((omega0 + 1.0) / scales.min())
        res["nyquist_margin_rad"] = float(math.pi - (omega0 + 1.0) / scales.min())
    return res


# ============================================================
# 2. Các lớp PyTorch nn.Module (chỉ kích hoạt khi có PyTorch trên Colab)
# ============================================================
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


if _HAS_TORCH:

    class AuthorWaveletCWT(nn.Module):
        """A_raw: Biến đổi Wavelet thực cố định sát mã nguồn tác giả KaitongQin/WaveDetect (7975b8f).

        Đầu vào:
            x          : (B, C, T) — thường là 1 kênh xác suất p_t
            valid_lens : (B,) số token hợp lệ mỗi mẫu
        Đầu ra:
            scalogram  : (B, C, num_scales, T) — biên độ |W|, đã che 0 ở phần padding
        """

        def __init__(
            self,
            num_scales: int = AUTHOR_NUM_SCALES,
            kernel_size: int = AUTHOR_KERNEL_SIZE,
            freq0: float = AUTHOR_FREQ0,
            sigma: float = AUTHOR_SIGMA,
        ) -> None:
            super().__init__()
            self.num_scales = num_scales
            self.kernel_size = kernel_size
            _, kernels_np = build_author_morlet_kernels_np(num_scales, kernel_size, freq0, sigma)
            self.register_buffer("weight", torch.from_numpy(kernels_np.astype(np.float32)).unsqueeze(1))

        def forward(self, x: torch.Tensor, valid_lens: torch.Tensor) -> torch.Tensor:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            B, C, T = x.shape
            # Che 0 các vị trí padding trước tích chập giống cách tách x_valid của tác giả
            t_idx = torch.arange(T, device=x.device).unsqueeze(0)
            mask = (t_idx < valid_lens.unsqueeze(1)).to(x.dtype)  # (B, T)
            x_masked = x * mask.unsqueeze(1)

            x_flat = x_masked.reshape(B * C, 1, T)
            pad = self.kernel_size // 2
            conv_out = F.conv1d(x_flat, self.weight, padding=pad)
            # Sửa lỗi chẵn kernel_size=128 + pad=64 cho ra độ dài T+1 ở mã gốc tác giả
            conv_out = conv_out[:, :, :T]
            spec = conv_out.abs().reshape(B, C, self.num_scales, T)
            return spec * mask.unsqueeze(1).unsqueeze(2)

    class CleanMorletCWT(nn.Module):
        """A_clean: Complex Morlet rời rạc zero-mean chính xác, chuẩn L2, an toàn Nyquist.

        Đầu vào:
            x          : (B, C, T) — 1 kênh (p hoặc z_t) hoặc 3 kênh ([p, logp, z_t])
            valid_lens : (B,) số token hợp lệ mỗi mẫu
        Đầu ra:
            scalogram  : (B, C, n_scales, T) — log(1 + |W|^2), đã che 0 ở phần padding
                         (KHÔNG dùng F.interpolate về 128 để tránh méo tần số theo độ dài văn bản!)
        """

        def __init__(
            self,
            n_scales: int = CLEAN_NUM_SCALES,
            scale_min: float = CLEAN_SCALE_MIN,
            scale_max: float = CLEAN_SCALE_MAX,
            omega0: float = CLEAN_OMEGA0,
            kernel_half: int = CLEAN_KERNEL_HALF,
            log_power: bool = True,
        ) -> None:
            super().__init__()
            self.n_scales = n_scales
            self.scale_min = scale_min
            self.scale_max = scale_max
            self.omega0 = omega0
            self.kernel_half = kernel_half
            self.log_power = log_power

            scales_np, psi_re_np, psi_im_np = build_clean_morlet_kernels_np(
                n_scales=n_scales,
                scale_min=scale_min,
                scale_max=scale_max,
                omega0=omega0,
                kernel_half=kernel_half,
            )
            self.register_buffer("scales", torch.from_numpy(scales_np.astype(np.float32)))
            # Ghép real & imag thành 1 tensor (2*S, 1, K) để chạy 1 lệnh conv1d duy nhất trên GPU
            stacked = np.concatenate([psi_re_np, psi_im_np], axis=0).astype(np.float32)
            self.register_buffer("weight_ri", torch.from_numpy(stacked).unsqueeze(1))

        def forward(self, x: torch.Tensor, valid_lens: torch.Tensor) -> torch.Tensor:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            B, C, T = x.shape
            t_idx = torch.arange(T, device=x.device).unsqueeze(0)
            mask = (t_idx < valid_lens.unsqueeze(1)).to(x.dtype)  # (B, T)
            x_masked = x * mask.unsqueeze(1)

            x_flat = x_masked.reshape(B * C, 1, T)
            conv_ri = F.conv1d(x_flat, self.weight_ri, padding=self.kernel_half)  # (B*C, 2*S, T)
            w_re, w_im = conv_ri.split(self.n_scales, dim=1)
            power = w_re.square() + w_im.square()
            spec = torch.log1p(power) if self.log_power else torch.sqrt(power + 1e-8)
            spec = spec.reshape(B, C, self.n_scales, T)
            return spec * mask.unsqueeze(1).unsqueeze(2)
