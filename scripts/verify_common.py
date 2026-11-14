"""
Central Verification Infrastructure (scripts/verify_common.py)

Provides shared check execution, execution timing, error trapping,
and standardized terminal audit dashboard rendering across all pre-flight suites.
"""

import sys
import time
from pathlib import Path
from typing import Callable, List, Tuple

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def run_check(name: str, fn: Callable[[], str]) -> Tuple[str, bool, str, float]:
    """
    Executes an audit check function with high-precision timing and exception capture.
    Returns: (name, passed, details, elapsed_seconds)
    """
    t0 = time.perf_counter()
    try:
        details = fn()
        elapsed = time.perf_counter() - t0
        return name, True, details, elapsed
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return name, False, f"FAILED: {e}", elapsed


def execute_audit_suite(
    title: str,
    checks: List[Tuple[str, Callable[[], str]]],
    success_msg: str,
) -> bool:
    """
    Runs a list of audit checks and prints a standardized, readable dashboard.
    Returns True if all checks passed, False otherwise.
    """
    print("=" * 80)
    print(f"   {title}")
    print("=" * 80)

    results: List[Tuple[str, bool, str, float]] = []
    for name, fn in checks:
        res = run_check(name, fn)
        results.append(res)
        name_str, ok, details, elapsed = res
        status = "[ PASS ]" if ok else "[ FAIL ]"
        ms_str = f"({elapsed * 1000.0:6.1f}ms)"
        print(f"{status} | {name_str.ljust(45)} {ms_str}")
        for line in details.strip().split("\n"):
            print(f"         +-- {line}")

    all_passed = all(r[1] for r in results)
    pass_count = sum(1 for r in results if r[1])
    total_count = len(results)

    print("-" * 80)
    if all_passed:
        print(f"ALL {total_count} CHECKS PASSED SUCCESSFULLY! ({pass_count}/{total_count})")
        print(success_msg)
        print("=" * 80)
        return True
    else:
        print(f"AUDIT FAILED: {total_count - pass_count}/{total_count} checks failed.")
        print("=" * 80)
        return False
