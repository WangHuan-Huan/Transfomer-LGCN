from typing import List

import numpy as np
import mne
from mne.preprocessing import ICA
from scipy.stats import kurtosis

from configs.paths import FS_TARGET

def run_ica_on_array(eeg: np.ndarray,
                     fs: float = FS_TARGET,
                     ch_names: List[str] = None,
                     n_components: int = None,
                     kurtosis_thresh: float = 10.0) -> np.ndarray:
    n_channels = eeg.shape[0]
    if ch_names is None:
        ch_names = [f"EEG{i+1}" for i in range(n_channels)]

    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types="eeg")
    raw = mne.io.RawArray(eeg, info, verbose=False)

    ica = ICA(n_components=n_components or (n_channels - 1),
              random_state=97,
              max_iter="auto")
    ica.fit(raw)

    sources = ica.get_sources(raw).get_data()
    k = kurtosis(sources, axis=1, fisher=False)
    bad_idx = np.where(k > kurtosis_thresh)[0]
    ica.exclude = list(bad_idx)

    cleaned = ica.apply(raw.copy()).get_data()
    return cleaned
