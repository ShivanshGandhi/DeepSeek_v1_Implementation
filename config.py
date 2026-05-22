from dataclasses import dataclass

@dataclass
class DeepSeekConfig:
    hidden_dim  : int   = 384
    max_seq_len : int   = 1024
    n_heads     : int   = 12
    n_layers    : int   = 10
    vocab_size  : int   = 100277
    
    # training
    batch_size       : int   = 4
    grad_accum_steps : int   = 4
    lr               : float = 3e-4
    weight_decay     : float = 0.1
    grad_clip        : float = 1.0
    warmup_steps     : int   = 200       # ~3% of max_steps
    max_steps        : int   = 3000      # 3.8B / 524288
    val_every        : int   = 500
    save_every       : int   = 500