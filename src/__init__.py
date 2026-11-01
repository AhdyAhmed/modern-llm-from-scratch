"""
gpt-from-scratch: Pure-Python Progressive GPT Decoder-Only Transformer Framework (src/__init__.py)
"""

from src.config import (
    ModelConfig,
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)
from src.model.transformer import GPTBlock, GPTModel
from src.training.train import Trainer, run_phase_experiment

__all__ = [
    "ModelConfig",
    "get_era1_gpt2_config",
    "get_era3_modern_config",
    "get_era4_moe_config",
    "get_tiny_test_config",
    "GPTBlock",
    "GPTModel",
    "Trainer",
    "run_phase_experiment",
]
