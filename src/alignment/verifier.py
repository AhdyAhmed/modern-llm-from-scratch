"""
Deterministic Math Answer Verifier & Normalization Subsystem (src/alignment/verifier.py)

Exposes robust deterministic mathematical answer extraction and verification utilities:
- clean_numeric_string: Normalizes LaTeX, signs, currency, commas, and whitespace
- extract_answer: Regex and delimiter parser extracting final answers without eval()
- verify_numeric_answer: Exact integer and floating-point tolerance comparator
"""

from src.alignment.grpo import (
    _extract_latex_boxed,
    clean_numeric_string,
    extract_answer,
    verify_numeric_answer,
)

__all__ = [
    "clean_numeric_string",
    "_extract_latex_boxed",
    "extract_answer",
    "verify_numeric_answer",
]
