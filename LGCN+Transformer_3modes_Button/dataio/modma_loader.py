from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample

from configs.paths import (
    MODMA_DEPRESSED_DIR,
    MODMA_HEALTHY_DIR,
    CHANNEL_NAMES_19,
    FS_TARGET,
    EPOCH_LENGTH_SECONDS,
    ST_TIME_BINS,
    ST_FREQ_BINS,
)
from preprocessing.filters import apply_filters, segment_eeg_10s, zscore_epoch
from preprocessing.s_transform import s_transform_19x256
from preprocessing.ica import run_ica_on_array


def _log_step(title: str) -> None:
    print(f"\n[MODMA][STEP] {title}")


# -----------------------------------------------------------------------------
# MODMA -> HUSM(19ch) channel mapping (CONFIRMED)
# -----------------------------------------------------------------------------
# MODMA MAT files contain 129 channels in EEG.data:
#   - 1..128  : HydroCel electrodes E1..E128
#   - 129th   : Cz reference channel (Ref)  -> eeg[128] in Python (0-based)
#
# The following mapping is provided by you (validated externally) and is the
# ONLY mapping used in this project.
#
# Values stored below are 0-based indices into the loaded array.
# -----------------------------------------------------------------------------

MODMA_TO_HUSM19: Dict[str, Tuple[str, int]] = {
    # HUSM 10-20 name : (MODMA source label, 0-based index)
    "Fp1": ("E22", 22 - 1),
    "Fp2": ("E9", 9 - 1),
    "F3": ("E24", 24 - 1),
    "F4": ("E124", 124 - 1),
    "F7": ("E33", 33 - 1),
    "F8": ("E122", 122 - 1),
    "Fz": ("E11", 11 - 1),

    "T3": ("E45", 45 - 1),
    "T4": ("E108", 108 - 1),
    "T5": ("E58", 58 - 1),
    "T6": ("E96", 96 - 1),

    "P3": ("E52", 52 - 1),
    "P4": ("E92", 92 - 1),
    "Pz": ("E62", 62 - 1),

    "O1": ("E70", 70 - 1),
    "O2": ("E83", 83 - 1),

    "C3": ("E36", 36 - 1),
    "C4": ("E104", 104 - 1),

    # Cz is the 129th channel in MODMA files: reference electrode (Ref)
    "Cz": ("REF(129)", 129 - 1),
}


def describe_modma_mapping(eeg_n_channels: int) -> None:
    """Print mapping table once to make 'mapping' explicit vs ICA/filtering."""
    print("\n" + "=" * 72)
    print("[MODMA] Channel Mapping (MODMA 129ch -> HUSM 19ch)")
    print(f"[MODMA] input_channels={eeg_n_channels} (expect 129)")
    print("-" * 72)
    for name in CHANNEL_NAMES_19:
        src, idx0 = MODMA_TO_HUSM19[name]
        print(f"  {name:>3}  <=  {src:<8} (index0={idx0})")
    print("=" * 72)


def map_modma_to_husm19(
    eeg_all: np.ndarray,
    *,
    verbose: bool = True,
) -> np.ndarray:
    """Explicit mapping step: EGI(129ch) -> 19 channels in HUSM order."""
    if eeg_all.ndim != 2:
        raise RuntimeError(f"Expected eeg_all 2D array [ch, samples], got shape={eeg_all.shape}")

    # The confirmed mapping uses REF(129) for Cz, so MODMA must provide 129 channels.
    if eeg_all.shape[0] < 129:
        raise RuntimeError(
            f"MODMA data has {eeg_all.shape[0]} channels, but mapping requires 129 (includes REF(129) for Cz). "
            f"Please verify your .mat file structure." 
        )

    indices: List[int] = [MODMA_TO_HUSM19[name][1] for name in CHANNEL_NAMES_19]
    if max(indices) >= eeg_all.shape[0]:
        raise RuntimeError(
            f"Mapping index out of range: eeg_all.shape={eeg_all.shape}, max_index={max(indices)}"
        )

    if verbose:
        describe_modma_mapping(eeg_n_channels=eeg_all.shape[0])

    return eeg_all[indices, :]


def _load_modma_mat(file_path: Path) -> Tuple[np.ndarray, float]:
    """Load MODMA .mat and return (eeg_all[channels, samples], fs_raw)."""
    mat = loadmat(str(file_path))

    ignore_keys = {"__header__", "__version__", "__globals__", "samplingRate", "Impedances_0"}
    candidate = None
    for k, v in mat.items():
        if k in ignore_keys:
            continue
        if isinstance(v, np.ndarray) and v.ndim == 2:
            candidate = v
            break

    if candidate is None:
        raise RuntimeError(f"未在 MODMA 文件中找到 EEG 主数据矩阵: {file_path}")

    data = np.array(candidate, dtype=np.float32)
    eeg = data if data.shape[0] < data.shape[1] else data.T

    fs_raw_arr = mat.get("samplingRate", None)
    if fs_raw_arr is None:
        raise RuntimeError(f"MODMA 文件缺少 samplingRate 字段: {file_path}")
    fs_raw = float(fs_raw_arr.squeeze())

    return eeg, fs_raw


def _preprocess_modma_subject(
    file_path: Path,
    *,
    use_ica: bool = True,
    verbose_mapping: bool = True,
    fs_target: float = FS_TARGET,
    bandpass_low: float = 0.5,
    bandpass_high: float = 70.0,
    bandpass_order: int = 4,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
) -> np.ndarray:
    eeg_all, fs_raw = _load_modma_mat(file_path)

    # 1) resample
    n_samples_raw = eeg_all.shape[1]
    n_samples_target = int(round(n_samples_raw * fs_target / fs_raw))
    eeg_resampled = resample(eeg_all, n_samples_target, axis=-1)

    # 2) channel mapping (explicit step) - print only once per preprocessing run
    do_print = (_printed_mapping_flag is not None) and (not _printed_mapping_flag[0])
    if do_print:
        _log_step("Channel Mapping (MODMA->HUSM19)")
    eeg_19 = map_modma_to_husm19(eeg_resampled, verbose=(verbose_mapping and do_print))
    if _printed_mapping_flag is not None and do_print:
        _printed_mapping_flag[0] = True

    # 3) filtering
    eeg_19 = apply_filters(
        eeg_19,
        fs=fs_target,
        bandpass_low=bandpass_low,
        bandpass_high=bandpass_high,
        bandpass_order=bandpass_order,
        notch_freq=notch_freq,
        notch_q=notch_q,
    )

    # 4) ICA (optional)
    if use_ica:
        eeg_19 = run_ica_on_array(eeg_19, fs=fs_target, ch_names=CHANNEL_NAMES_19)

    return eeg_19


def preprocess_modma(
    use_ica: bool = True,
    *,
    verbose_mapping: bool = True,
    fs_target: float = FS_TARGET,
    epoch_length_sec: float = EPOCH_LENGTH_SECONDS,
    bandpass_low: float = 0.5,
    bandpass_high: float = 70.0,
    bandpass_order: int = 4,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
    st_fmin: float = 0.5,
    st_fmax: float = 70.0,
    st_time_bins: int = ST_TIME_BINS,
    st_freq_bins: int = ST_FREQ_BINS,
) -> Tuple[np.ndarray, np.ndarray]:
    """MODMA 数据的完整预处理（独立于 HUSM）。"""

    _log_step("Dataset scan")

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    # Print the mapping table only once during a preprocessing run.
    printed_mapping = [False]

    for label, directory in [(1, MODMA_DEPRESSED_DIR), (0, MODMA_HEALTHY_DIR)]:
        mat_files = list(Path(directory).glob("*.mat"))
        print(f"[MODMA] label={label}, MAT 文件数={len(mat_files)} | dir={directory}")

        for fpath in mat_files:
            eeg_19 = _preprocess_modma_subject(
                fpath,
                use_ica=use_ica,
                verbose_mapping=verbose_mapping,
                _printed_mapping_flag=printed_mapping,
            )

            # 5) segmentation + feature extraction
            epochs = segment_eeg_10s(
                eeg_19,
                fs=fs_target,
                epoch_length_sec=epoch_length_sec,
            )
            for ep in epochs:
                ep_z = zscore_epoch(ep)
                tf_feat = s_transform_19x256(
                    ep_z,
                    fs=fs_target,
                    fmin=st_fmin,
                    fmax=st_fmax,
                    n_time_bins=st_time_bins,
                    n_freq_bins=st_freq_bins,
                )
                X_list.append(tf_feat)
                y_list.append(label)

    if not X_list:
        raise RuntimeError("MODMA 预处理结果为空，请检查路径或文件。")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    return X, y
