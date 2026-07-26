from __future__ import annotations

import sys
from pathlib import Path

from kaggle_run_200_test import main as run_balanced_test


def _inject_defaults() -> None:
    """Use the 200-test runner with 2k-specific defaults unless overridden."""
    argv = sys.argv[1:]
    if "--questions" not in argv:
        argv.extend(["--questions", "2000"])
    if "--output-dir" not in argv:
        output = (
            Path("/kaggle/working/question_alignment_2k_test")
            if Path("/kaggle/working").exists()
            else Path("local_run_outputs/question_alignment_2k_test")
        )
        argv.extend(["--output-dir", str(output)])
    if "--subset-dir" not in argv:
        subset = (
            Path("/kaggle/working/question_alignment_2k_test_input")
            if Path("/kaggle/working").exists()
            else Path("local_run_outputs/question_alignment_2k_test_input")
        )
        argv.extend(["--subset-dir", str(subset)])
    if "--review-sample-size" not in argv:
        argv.extend(["--review-sample-size", "150"])
    sys.argv = [sys.argv[0], *argv]


if __name__ == "__main__":
    _inject_defaults()
    run_balanced_test()
