"""Text LM optimizer crucible package (QK-norm + FP32 attention logits + byte-level memmap + resumable GPU-preserving sweep)."""

from .data import ByteMemmapDataset, prepare_byte_dataset
from .model import LM_PRESETS, RMSNorm, RotaryEmbedding, TextLM, TextLMConfig, build_text_lm, get_lm_config
from .runner import (
    ArmSpec,
    SweepConfig,
    default_optimizer_arms,
    evaluate_lm,
    run_optimizer_sweep,
    run_parity_probe,
    run_single_arm,
)

__all__ = [
    "ByteMemmapDataset",
    "prepare_byte_dataset",
    "LM_PRESETS",
    "TextLMConfig",
    "TextLM",
    "RMSNorm",
    "RotaryEmbedding",
    "get_lm_config",
    "build_text_lm",
    "ArmSpec",
    "SweepConfig",
    "default_optimizer_arms",
    "evaluate_lm",
    "run_parity_probe",
    "run_single_arm",
    "run_optimizer_sweep",
]
