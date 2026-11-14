"""
Project Configurations Package (configs/__init__.py)

Exposes base configuration classes and phase-specific architecture factories:
- Phase 1: configs.phase1
- Phase 2: configs.phase2 (get_phase2_config, get_era1_gpt2_config)
- Phase 3: configs.phase3 (get_phase3_config)
- Phase 4: configs.phase4 (get_phase4_config, get_era3_modern_config)
- Phase 5: configs.phase5 (Phase5InferenceConfig)
- Phase 6: configs.phase6 (get_phase6_config, get_era4_moe_config)
- Phase 7: configs.phase7 (Phase7AlignmentConfig)
"""

from configs.base import ModelConfig, get_tiny_test_config
from configs.phase1 import Phase1DataConfig
from configs.phase2 import get_era1_gpt2_config, get_phase2_config
from configs.phase3 import get_phase3_config
from configs.phase4 import get_era3_modern_config, get_phase4_config
from configs.phase5 import Phase5InferenceConfig
from configs.phase6 import get_era4_moe_config, get_phase6_config
from configs.phase7 import Phase7AlignmentConfig

__all__ = [
    "ModelConfig",
    "get_tiny_test_config",
    "Phase1DataConfig",
    "get_phase2_config",
    "get_era1_gpt2_config",
    "get_phase3_config",
    "get_phase4_config",
    "get_era3_modern_config",
    "Phase5InferenceConfig",
    "get_phase6_config",
    "get_era4_moe_config",
    "Phase7AlignmentConfig",
]
