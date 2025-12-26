# preprocessing/s_transform.py
"""
真正的 Stockwell Transform (S-transform) 实现 + 按论文压缩为 19×256 特征.

步骤:
1. 对每个通道的 10s 段信号 x(t) 做 S-transform，得到 S(f, t) 复值矩阵.
2. 只保留 0.5–70 Hz 频率范围 (论文滤波范围).
3. 在频率轴上等分成 19 个频带 (论文: 19 个 frequency bins).
4. 对每个频带求能量平均, 得到 19×T 的能量图.
5. 在时间轴上插值/重采样到 256 个 time bins (论文: 256 个 time bins).
6. 在频带维度上聚合(平均), 对每个通道得到长度 256 的向量.
"""

from typing import Tuple

import numpy as np
from configs.paths import FS_TARGET, ST_TIME_BINS, ST_FREQ_BINS


def stockwell_transform(x: np.ndarray,
                        fs: float = FS_TARGET) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    一维信号的 S-transform (更稳定的实现).

    相比之前版本，这里**不再**手动构造“正频 + 负频”的拼接，
    而是直接在完整频谱上乘以以 f_k 为中心的高斯窗，再做 IFFT。

    x: (n_samples,)
    返回:
        S:      复值矩阵 (n_pos_freqs, n_samples)
        freqs:  (n_pos_freqs,) 仅非负频率 (Hz)
        times:  (n_samples,)    时间点 (秒)
    """
    x = np.asarray(x, dtype=float)
    N = x.size

    # 全频谱 FFT 及其频率
    X_full = np.fft.fft(x)                         # (N,)
    freqs_full = np.fft.fftfreq(N, d=1.0 / fs)     # (N,)
    times = np.arange(N) / fs

    # 只保留非负频率对应的 f_k 列表
    pos_mask = freqs_full >= 0
    freqs_pos = freqs_full[pos_mask]               # (n_pos_freqs,)

    n_pos = freqs_pos.size
    S = np.zeros((n_pos, N), dtype=complex)

    for k in range(n_pos):
        f_k = freqs_pos[k]

        if f_k == 0:
            # 直流分量: 窗函数趋于常数，直接用平均值近似
            S[k, :] = np.mean(x)
            continue

        # 时间域高斯窗的标准差 sigma_t 与频率成反比
        sigma_t = 1.0 / (2.0 * np.pi * abs(f_k))

        # 在“完整频率轴 freqs_full”上构造高斯窗 (长度 N)
        gaussian_full = np.exp(
            -2.0 * (np.pi ** 2) * (sigma_t ** 2) * (freqs_full - f_k) ** 2
        )  # (N,)

        # 频域加窗
        windowed_spec = X_full * gaussian_full    # (N,)

        # IFFT 得到该频率 f_k 的时域局部化表示 S(k, t)
        S[k, :] = np.fft.ifft(windowed_spec)

    return S, freqs_pos, times


def s_transform_19x256(epoch: np.ndarray,
                       fs: float = FS_TARGET,
                       fmin: float = 0.5,
                       fmax: float = 70.0,
                       n_time_bins: int = ST_TIME_BINS,
                       n_freq_bins: int = ST_FREQ_BINS) -> np.ndarray:
    """
    对单个 epoch (n_channels, samples=2560) 做 S-transform, 并按论文压缩为 (n_channels, 256).

    返回:
        features: (n_channels, 256)
    """
    n_channels, n_samples = epoch.shape
    assert n_samples > 0, "epoch 样本长度必须 > 0"

    # 时间插值坐标 (方便统一压缩到 256 个 time bins)
    old_t = np.linspace(0.0, 1.0, n_samples)
    new_t = np.linspace(0.0, 1.0, n_time_bins)

    features = np.zeros((n_channels, n_time_bins), dtype=np.float32)

    for ch in range(n_channels):
        x = epoch[ch]

        # 1) S-transform
        S, freqs, _ = stockwell_transform(x, fs=fs)   # S: (n_pos_freqs, n_samples)

        # 2) 选取频率范围 fmin ~ fmax
        freq_mask = (freqs >= fmin) & (freqs <= fmax)
        S_sel = S[freq_mask]
        freqs_sel = freqs[freq_mask]

        if S_sel.size == 0:
            # 极端情况：如果频率点太少，直接退化成功率谱的常数（几乎不会发生）
            pooled_over_freq = np.abs(S).mean(axis=0)
        else:
            # 3) 频率轴等分成 n_freq_bins 个频带
            n_freqs = S_sel.shape[0]
            n_bins = min(n_freqs, n_freq_bins)
            band_powers = []
            # 每个频带大致包含 freqs_per_band 个频点
            freqs_per_band = max(1, n_freqs // n_bins)

            for b in range(n_bins):
                start = b * freqs_per_band
                end = (b + 1) * freqs_per_band if b < n_bins - 1 else n_freqs
                band = S_sel[start:end, :]           # (band_size, n_samples)
                power = np.abs(band) ** 2
                band_powers.append(power.mean(axis=0))  # (n_samples,)

            band_powers = np.stack(band_powers, axis=0)  # (n_bins, n_samples)

            # 4) 在频带维度上做 pooling（平均），得到单通道功率曲线 (n_samples,)
            pooled_over_freq = band_powers.mean(axis=0)

        # 5) 时间轴插值到固定 n_time_bins (=256)
        interp = np.interp(new_t, old_t, pooled_over_freq)
        features[ch] = interp.astype(np.float32)

    return features  # (n_channels, 256)
