"""
Phase 7 Alignment & Post-Training Subsystem (src/alignment)

Exposes structured SFT datasets, assistant prompt loss masking, and trainer modules.
"""

from src.alignment.dataset import (
    PromptTemplate,
    SFTDataset,
    SFTExample,
    build_instruction_story_dataset,
    collate_sft_batch,
    get_hand_checked_sft_fixture,
    load_tinystories_instruct_dataset,
    prepare_sft_pair,
)
from src.alignment.trainer import SFTConfig, SFTTrainer, audit_moe_routing

__all__ = [
    "SFTExample",
    "PromptTemplate",
    "prepare_sft_pair",
    "get_hand_checked_sft_fixture",
    "SFTDataset",
    "collate_sft_batch",
    "build_instruction_story_dataset",
    "load_tinystories_instruct_dataset",
    "SFTConfig",
    "SFTTrainer",
    "audit_moe_routing",
]
