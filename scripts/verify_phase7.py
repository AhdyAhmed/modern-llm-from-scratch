"""
Phase 7 Unified Pre-Flight Verification Script (scripts/verify_phase7.py)

Dispatches pre-flight checks across Phase 7 days:
- Day 32: scripts/verify_phase7_day32.py (Structured SFT with Prompt Masking)
- Day 33: scripts/verify_phase7_day33.py (Low-Rank Adaptation / LoRA)
- Day 34: scripts/verify_phase7_day34.py (Direct Preference Optimization / DPO)
- Day 35: (Planned) scripts/verify_phase7_day35.py (GRPO / Reasoning)

Supports running individual days via `--day 32`, `--day 33`, or `--day 34`, or all active days by default.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_phase7_day32 import Phase7Day32Verifier
from scripts.verify_phase7_day33 import Phase7Day33Verifier
from scripts.verify_phase7_day34 import Phase7Day34Verifier

# Backward compatibility alias
Phase7Verifier = Phase7Day32Verifier


def run_phase7_checks(day: Optional[int] = None) -> bool:
    all_passed = True
    
    if day == 32 or day is None:
        v32 = Phase7Day32Verifier()
        p32 = v32.verify_all()
        all_passed = all_passed and p32

    if day == 33 or day is None:
        v33 = Phase7Day33Verifier()
        p33 = v33.verify_all()
        all_passed = all_passed and p33

    if day == 34 or day is None:
        v34 = Phase7Day34Verifier()
        p34 = v34.verify_all()
        all_passed = all_passed and p34

    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 7 Pre-Flight Verification Suite")
    parser.add_argument("--day", type=int, choices=[32, 33, 34], default=None, help="Specific Day to verify (32, 33, or 34)")
    args = parser.parse_args()

    success = run_phase7_checks(args.day)
    sys.exit(0 if success else 1)
