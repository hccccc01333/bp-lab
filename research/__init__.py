"""BP Research Lab for the kpl-bp-rl project.

This package is an *extension*, not a rename: the original ``src/kplbp``
runtime and deployment model stay exactly as they are.  The lab adds three
systems on top of them:

* **Algorithm Zoo** (``research/methods``): many algorithm families behind a
  small set of task-specific interfaces (``research.core.interfaces``).
* **BP Benchmark** (``research/benchmarks``): one fixed task, split, ruleset and
  candidate-policy protocol, so scores are comparable across algorithms.
* **Experiment Lab** (``research/experiments``): registration, preflight,
  execution, comparison, archiving, leaderboards and a findings library.

Everything is a measuring instrument.  A number in a leaderboard is a claim
only if its experiment record contains the dataset version, split version,
ruleset, candidate policy, seed, and the paired uncertainty against a baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ``kplbp`` uses a src/ layout.  Running the lab from the repository root with
# ``python -m research.cli`` must work without a manual PYTHONPATH; installed
# packages are unaffected because this path is only added when not already
# importable.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

#: Bumped when the benchmark protocol changes in a way that breaks comparability.
RESEARCH_LAB_VERSION = "kplbp-research-lab/0.1.0"

__all__ = ["RESEARCH_LAB_VERSION"]
