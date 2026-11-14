"""
Phase 7 Day 36 Configuration: Capstone Multi-Track Evaluation (configs/phase7_day36_capstone.py)

Defines configuration parameters for the Phase 7 Capstone Showdown and Multi-Track Handoff:
- Track 1: Fluency & Base Language Modeling (TinyStories test split -> NLL & PPL)
- Track 2: Supervised Instruction Following (TinyStoriesInstruct test split -> Assistant NLL)
- Track 3: Direct Preference Optimization (TinyStories_Preference test split -> Pairwise Accuracy & Margin)
- Track 4: Verifiable Mathematical Reasoning (GSM8K / SVAMP test split -> Regex Pass@1 & Format Reward)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Phase7CapstoneConfig:
    """Configuration for Phase 7 Day 36 Capstone multi-track evaluation."""

    # Evaluation tracks
    eval_tracks: Tuple[str, ...] = ("fluency", "sft", "dpo", "math")

    # Dataset targets per track
    dataset_targets: Dict[str, str] = field(
        default_factory=lambda: {
            "fluency": "roneneldan/TinyStories",
            "sft": "skeskinen/TinyStories-Instruct-hf",
            "dpo": "tanquangduong/TinyStories_Preference",
            "math": "openai/gsm8k",
            "math_svamp": "ChilleD/SVAMP",
        }
    )

    # Evaluation sample limits per track (held-out test split)
    max_eval_samples: Dict[str, int] = field(
        default_factory=lambda: {
            "fluency": 100,
            "sft": 100,
            "dpo": 100,
            "math": 100,
        }
    )

    # Hardware & Batching
    batch_size: int = 16
    device: str = "cuda"

    # Generation hyperparameters
    temperature: float = 0.7
    top_k: int = 40
    top_p: Optional[float] = None
    max_gen_tokens: int = 128
    min_gen_tokens: int = 14

    # Scoring constants
    beta_dpo: float = 0.1
    beta_grpo: float = 0.04
    clip_eps: float = 0.2
    group_size: int = 8

    # Output paths
    output_dir: str = "logs/observations"
    assets_dir: str = "docs/assets"

    def get_track_metric_name(self, track: str) -> str:
        """Returns the primary reporting metric name for each track."""
        mapping = {
            "fluency": "val_ppl",
            "sft": "assistant_nll",
            "dpo": "preference_accuracy",
            "math": "pass@1_accuracy",
        }
        return mapping.get(track, "unknown_metric")


def get_capstone_default_config() -> Phase7CapstoneConfig:
    """Returns default Phase 7 Day 36 Capstone configuration."""
    return Phase7CapstoneConfig()


def get_capstone_test_config() -> Phase7CapstoneConfig:
    """Returns lightweight configuration for rapid pre-flight test suites."""
    return Phase7CapstoneConfig(
        max_eval_samples={
            "fluency": 10,
            "sft": 10,
            "dpo": 10,
            "math": 10,
        },
        batch_size=4,
        device="cpu",
        max_gen_tokens=32,
        min_gen_tokens=4,
    )
