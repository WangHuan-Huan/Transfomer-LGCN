from pathlib import Path

# Project & data roots
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODMA_ROOT = Path(r"D:\EEG\Database\MODMA\EEG_128channels_resting_lanzhou_2015")
MODMA_DEPRESSED_DIR = MODMA_ROOT / "depressed"
MODMA_HEALTHY_DIR = MODMA_ROOT / "healthy"

HUSM_ROOT = Path(r"D:\EEG\Database\HUSM")
HUSM_HC_EC_DIR = HUSM_ROOT / "HC" / "EC"
HUSM_MDD_EC_DIR = HUSM_ROOT / "MDD" / "EC"

# ==========================
# 预处理后数据缓存目录
# ==========================

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

HUSM_CACHE_PATH = PROCESSED_DIR / "husm_ec.npz"
MODMA_CACHE_PATH = PROCESSED_DIR / "modma.npz"

# Channel names and sampling config (match the paper)
CHANNEL_NAMES_19 = [
    "Fp1", "Fp2",
    "F3", "F4", "F7", "F8", "Fz",
    "T3", "T4", "T5", "T6",
    "P3", "P4", "Pz",
    "O1", "O2",
    "C3", "C4", "Cz",
]

FS_TARGET = 256.0
EPOCH_LENGTH_SECONDS = 10.0

ST_TIME_BINS = 256
ST_FREQ_BINS = 19
