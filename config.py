from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class PathsConfig:
    dataset_root: str = "/export/kellywang/dataset/E-GMD/e-gmd-v1.0.0-big/e-gmd-v1.0.0"
    checkpoints_dir: str = "checkpoints"
    meta: str = "/export/kellywang/dataset/E-GMD/e-gmd-v1.0.0-big/e-gmd-v1.0.0/e-gmd-v1.0.0.csv"


@dataclass
class FeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 160
    n_mels: int = 80
    top_db: int = 80
    normalize: bool = True


@dataclass
class ModelConfig:
    num_classes: int = 9
    d_model: int = 256
    n_heads: int = 4
    num_layers: int = 6
    depthwise_conv_kernel_size: int = 31
    dropout: float = 0.2


@dataclass
class TrainConfig:
    batch_size: int = 128
    num_workers: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 60
    warmup_steps: int = 2000
    max_steps: int = 100000
    grad_clip_norm: float = 1.0
    window_seconds: float = 5.0
    mixed_precision: bool = True

@dataclass
class EvalConfig:
    batch_size: int = 32
    num_workers: int = 16


@dataclass
class AugmentConfig:
    enabled: bool = True
    train_only: bool = True
    wave_prob: float = 0.7
    spec_prob: float = 0.9
    gain_db_min: float = -6.0
    gain_db_max: float = 6.0
    noise_snr_min: float = 15.0
    noise_snr_max: float = 30.0
    freq_mask_param: int = 12
    time_mask_param: int = 20
    num_freq_masks: int = 2
    num_time_masks: int = 2

@dataclass
class ClassesConfig:
    classes: List[str] = field(default_factory=lambda: [
        'kick', 
        'snare', 
        'high_tom', 
        'low_mid_tom', 
        'high_floor_tom', 
        'hh_open', 
        'hh_closed', 
        'hh_pedal', 
        'crash', 
        'ride'
    ])
    midi_mapping: Dict[str, List[int]] = field(default_factory=lambda: {
        "kick": [36],
        "snare": [37, 38, 40],
        "high_tom": [48, 50],
        "low_mid_tom": [45, 47],
        "high_floor_tom": [43, 58],
        "hh_open": [26, 46],
        "hh_closed": [22, 42, 44],
        "hh_pedal": [44],
        "crash": [49, 55, 57, 52],
        "ride": [51, 53, 59],
    })


@dataclass
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    classes: ClassesConfig = field(default_factory=ClassesConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)