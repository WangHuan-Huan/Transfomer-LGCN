# SLiTRANet EEG Depression Detection (HUSM + MODMA)

## 1) Install

```bash
pip install -r requirements.txt
```

## 2) Set dataset paths

Update dataset roots in `configs/paths.py` to match your machine.

## 3) Preprocess (datasets are **independent**)

We keep preprocessing entrypoints separate to avoid accidental mixing.

```bash
# HUSM only
python preprocess_husm.py

# MODMA only (prints an explicit channel-mapping table once)
python preprocess_modma.py
```

Common flags:

```bash
--force-recompute   # rebuild cache even if exists
--no-cache          # do not read/write cache
--no-ica            # skip ICA
--quiet-mapping     # (MODMA) do not print the mapping table
```

Caches are saved to:

- `data/processed/husm_ec.npz`
- `data/processed/modma.npz`

## 4) Train

```bash
# train/val/test on HUSM only
python train_husm.py

# train/val/test on MODMA only
python train_modma.py

# mixed training (concatenate then split)
python train_mix.py
```

The legacy entrypoint is still available:

```bash
python main_train.py --no-modma  # HUSM only
python main_train.py --no-husm   # MODMA only
python main_train.py             # mixed
```

## 5) MODMA → HUSM19 channel mapping

Mapping is implemented in `dataio/modma_loader.py` and printed as a dedicated preprocessing STEP.

- Cz is always the **reference channel** in MODMA `.mat` (the 129th signal: `eeg[128]` in Python).
