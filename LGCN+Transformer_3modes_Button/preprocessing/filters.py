import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

from configs.paths import FS_TARGET


def butter_bandpass_filter(
    data: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 70.0,
    fs: float = FS_TARGET,
    order: int = 4,
) -> np.ndarray:
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=-1)


def notch_filter(
    data: np.ndarray,
    notch_freq: float = 50.0,
    fs: float = FS_TARGET,
    Q: float = 30.0,
) -> np.ndarray:
    nyq = 0.5 * fs
    w0 = notch_freq / nyq
    b, a = iirnotch(w0, Q)
    return filtfilt(b, a, data, axis=-1)


def apply_filters(
    eeg: np.ndarray,
    *,
    fs: float = FS_TARGET,
    bandpass_low: float = 0.5,
    bandpass_high: float = 70.0,
    bandpass_order: int = 4,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
) -> np.ndarray:
    """Bandpass + notch filtering with configurable parameters."""
    x = butter_bandpass_filter(
        eeg, lowcut=bandpass_low, highcut=bandpass_high, fs=fs, order=bandpass_order
    )
    x = notch_filter(x, notch_freq=notch_freq, fs=fs, Q=notch_q)
    return x


def zscore_epoch(epoch: np.ndarray) -> np.ndarray:
    mean = epoch.mean(axis=-1, keepdims=True)
    std = epoch.std(axis=-1, keepdims=True) + 1e-6
    return (epoch - mean) / std


def segment_eeg_10s(
    eeg: np.ndarray,
    fs: float = FS_TARGET,
    epoch_length_sec: float = 10.0,
) -> np.ndarray:
    n_channels, n_samples = eeg.shape
    epoch_len = int(epoch_length_sec * fs)
    n_epochs = n_samples // epoch_len
    if n_epochs == 0:
        return np.empty((0, n_channels, epoch_len), dtype=eeg.dtype)

    eeg = eeg[:, :n_epochs * epoch_len]
    eeg = eeg.reshape(n_channels, n_epochs, epoch_len)
    eeg = np.transpose(eeg, (1, 0, 2))
    return eeg
