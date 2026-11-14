"""
Unified Model Configuration & Era Presets (src/config.py)

Central configuration entry point. Delegates to modular per-phase configuration
factories in `configs/` while maintaining 100% backward compatibility for all imports.
"""

from configs.base import ModelConfig, get_tiny_test_config
from configs.phase2 import get_era1_gpt2_config, get_phase2_config
from configs.phase3 import get_phase3_config
from configs.phase4 import get_era3_modern_config, get_phase4_config
from configs.phase6 import get_era4_moe_config, get_phase6_config

__all__ = [
    "ModelConfig",
    "get_era1_gpt2_config",
    "get_phase2_config",
    "get_phase3_config",
    "get_era3_modern_config",
    "get_phase4_config",
    "get_era4_moe_config",
    "get_phase6_config",
    "get_tiny_test_config",
]
