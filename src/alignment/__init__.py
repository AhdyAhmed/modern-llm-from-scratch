"""
Phase 7 Alignment & Post-Training Subsystem (src/alignment)

Exposes structured SFT datasets, assistant prompt loss masking,
Low-Rank Adaptation (LoRA), and trainer modules.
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
from src.alignment.lora import (
    LoRALinear,
    apply_lora_to_model,
    count_trainable_parameters,
    get_lora_state_dict,
    load_lora_adapter,
    merge_lora_weights,
    save_lora_adapter,
    unmerge_lora_weights,
)
from src.alignment.trainer import SFTConfig, SFTTrainer, audit_moe_routing
from configs.phase7_day33_lora import Phase7LoRAConfig, get_lora_sweep_configs
from configs.phase7_day34_dpo import Phase7DPOConfig
from src.alignment.dpo import (
    DPOExample,
    compute_completion_logps,
    dpo_loss,
    get_hand_checked_dpo_fixture,
)

__all__ = [
    # Day 32 SFT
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
    # Day 33 LoRA
    "LoRALinear",
    "Phase7LoRAConfig",
    "get_lora_sweep_configs",
    "apply_lora_to_model",
    "count_trainable_parameters",
    "get_lora_state_dict",
    "save_lora_adapter",
    "load_lora_adapter",
    "merge_lora_weights",
    "unmerge_lora_weights",
    # Day 34 DPO
    "Phase7DPOConfig",
    "DPOExample",
    "compute_completion_logps",
    "dpo_loss",
    "get_hand_checked_dpo_fixture",
]
