from pathlib import Path
from typing import Tuple, List

import numpy as np
import mne

from configs.paths import (
    HUSM_HC_EC_DIR,
    HUSM_MDD_EC_DIR,
    CHANNEL_NAMES_19,
    FS_TARGET,
    EPOCH_LENGTH_SECONDS,
    ST_TIME_BINS,
    ST_FREQ_BINS,
)
from preprocessing.filters import apply_filters, segment_eeg_10s, zscore_epoch
from preprocessing.s_transform import s_transform_19x256
from preprocessing.ica import run_ica_on_array


def _map_19_channels_in_edf(raw: mne.io.BaseRaw) -> List[str]:
    available = raw.ch_names
    mapping = {}

    for name in CHANNEL_NAMES_19:
        target_full = f"EEG {name}-LE"
        if target_full in available:
            mapping[name] = target_full
            continue
        for ch in available:
            base = ch.replace("EEG", "").replace("-LE", "").strip()
            if base.upper() == name.upper():
                mapping[name] = ch
                break

    missing = [ch for ch in CHANNEL_NAMES_19 if ch not in mapping]
    if missing:
        raise RuntimeError(f"HUSM EDF 缺少以下 10-20 通道: {missing}")

    return [mapping[name] for name in CHANNEL_NAMES_19]


def _load_husm_subject_edf(
    file_path: Path,
    *,
    use_ica: bool = True,
    fs_target: float = FS_TARGET,
    # filter knobs
    bandpass_low: float = 0.5,
    bandpass_high: float = 70.0,
    bandpass_order: int = 4,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
) -> np.ndarray:
    raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose=False)
    fs = float(raw.info["sfreq"])

    edf_names_19 = _map_19_channels_in_edf(raw)
    raw.pick_channels(edf_names_19)

    if abs(fs - fs_target) > 1e-3:
        raw.resample(fs_target)
        fs = fs_target

    eeg = raw.get_data()

    eeg = apply_filters(
        eeg,
        fs=fs,
        bandpass_low=bandpass_low,
        bandpass_high=bandpass_high,
        bandpass_order=bandpass_order,
        notch_freq=notch_freq,
        notch_q=notch_q,
    )

    if use_ica:
        eeg = run_ica_on_array(eeg, fs=fs, ch_names=CHANNEL_NAMES_19)

    return eeg


def preprocess_husm_ec(
    use_ica: bool = True,
    *,
    fs_target: float = FS_TARGET,
    epoch_length_sec: float = EPOCH_LENGTH_SECONDS,
    # filter knobs
    bandpass_low: float = 0.5,
    bandpass_high: float = 70.0,
    bandpass_order: int = 4,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
    # S-transform knobs
    st_fmin: float = 0.5,
    st_fmax: float = 70.0,
    st_time_bins: int = ST_TIME_BINS,
    st_freq_bins: int = ST_FREQ_BINS,
) -> Tuple[np.ndarray, np.ndarray]:
    """HUSM EC 数据的完整预处理。"""
    X_list = []
    y_list = []

    for label, directory in [(0, HUSM_HC_EC_DIR), (1, HUSM_MDD_EC_DIR)]:
        edf_files = list(Path(directory).glob("*.edf"))
        print(f"[HUSM EC] label={label}, EDF 文件数={len(edf_files)}")

        for edf_path in edf_files:
            eeg_19 = _load_husm_subject_edf(
                edf_path,
                use_ica=use_ica,
                fs_target=fs_target,
                bandpass_low=bandpass_low,
                bandpass_high=bandpass_high,
                bandpass_order=bandpass_order,
                notch_freq=notch_freq,
                notch_q=notch_q,
            )

            epochs = segment_eeg_10s(eeg_19, fs=fs_target, epoch_length_sec=epoch_length_sec)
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
        raise RuntimeError("HUSM EC 预处理结果为空，请检查路径。")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    return X, y
