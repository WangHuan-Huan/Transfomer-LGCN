from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # ======================
    # Training / optimization
    # ======================
    batch_size: int = 128
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 5e-4

    # optional training knobs (need small code support in runner.py if you enable them)
    grad_clip_norm: float = 0.0  # 0 disables
    label_smoothing: float = 0.0  # 0 disables

    # ======================
    # Loss (WFBH)
    # ======================
    alpha_pos: float = 0.25
    alpha_neg: float = 0.75
    focal_gamma: float = 2.0
    wfbh_beta: float = 0.5

    # ======================
    # Graph construction knobs
    # ======================
    adj_abs: bool = True              # abs(corr) or signed corr
    adj_thresh: float = 0          # threshold after abs/sign
    adj_topk: int = 0                 # 0 disables; if >0 keep topk neighbors per node
    adj_self_loop: float = 1.0        # self-loop weight added to diagonal
    adj_norm: str = "sym"             # "sym" (D^-1/2 A D^-1/2) | "row" (D^-1 A)
    adj_eps: float = 1e-6             # numerical stability

    # ======================
    # Preprocessing knobs (only effective when force_recompute=True or cache is bypassed)
    # ======================
    fs_target: float = 256.0
    epoch_length_sec: float = 10.0

    # filtering
    bandpass_low: float = 0.5
    bandpass_high: float = 70.0
    bandpass_order: int = 4
    notch_freq: float = 50.0
    notch_q: float = 30.0

    # S-transform feature compression
    st_fmin: float = 0.5
    st_fmax: float = 70.0
    st_time_bins: int = 256
    st_freq_bins: int = 19

    # ======================
    # Model knobs
    # ======================
    # LGCN
    lgcn_in_features: int = 256  # should match st_time_bins
    lgcn_hidden1: int = 128
    lgcn_hidden2: int = 64
    lgcn_activation: str = "relu"       # relu|gelu|elu|leakyrelu|none
    lgcn_dropout: float = 0.0
    lgcn_norm: str = "none"             # none|layer|batch
    lgcn_residual: bool = False

    # Transformer
    d_model: int = 32
    num_heads: int = 4
    num_layers: int = 6
    
    dropout: float = 0.5            # used in transformer + head (unless overridden below)
    ff_mult: int = 4                   # d_ff = d_model * ff_mult (set 0 to use d_ff directly)
    d_ff: int = 128                    # used only if ff_mult==0

    # Tokenization knobs (how to reshape LGCN features -> Transformer tokens)
    token_groups: int = 6              # must satisfy (lgcn_hidden1+lgcn_hidden2) == token_groups * d_model
    pooling: str = "mean"              # mean|max|cls|attn

    # Classifier head
    mlp_hidden: int = 64
    num_classes: int = 2

    # ======================
    # Data split / reproducibility
    # ======================
    random_state: int = 42
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2
    seed: int = 42

    # ======================
    # Dataset / caching
    # ======================
    use_husm: bool = True
    use_modma: bool = True
    use_cache: bool = True
    force_recompute: bool = False  # set True to refresh cache when changing preprocessing knobs
    use_ica: bool = True

    # ======================
    # Runtime
    # ======================
    device: str = "auto"  # auto|cuda|cpu
    gpu_id: int = 0
    num_workers: int = 0  # DataLoader workers; 0 is safest on Windows
    pin_memory: bool = True
    amp: bool = False  # Automatic Mixed Precision (CUDA only)


cfg = TrainingConfig()
