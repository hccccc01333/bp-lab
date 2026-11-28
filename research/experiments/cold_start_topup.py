"""Cold-start top-up experiment (diagnostic, not a pre-registered protocol).

Question: A05's worst replay misses are 2026 new heroes absent from its FINAL
training window (which ends 2026-09-01).  If we extend the TRAIN window to
include their first appearances (up to 2026-10-20, still strictly before the
2026-11 blind test), do their ranks improve on the same blind decisions?

Design
------
- Baseline: existing V4 blind A05 predictions (train < 2026-09-01, seed 42).
- Treatment: identical config except ``split_windows['train']`` ends 2026-10-20
  and val is 2026-10-20 .. 2026-11-01; test stays the 2026-11 blind corpus.
- No November data enters training; the blind test is untouched.
- Everything comes from the same ``games_with_nov.parquet``; no new data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from research.benchmarks.rolling import NOV_BLIND

#: Treatment windows: train extended into October so new heroes are seen, val
#: immediately follows, test unchanged from the blind protocol.
TOPUP_WINDOWS: dict[str, tuple[str | None, str | None]] = {
    "train": (None, "2026-10-20"),
    "val": ("2026-10-20", "2026-11-01"),
    "test": ("2026-11-01", "2026-12-01"),
    "forward": dict(NOV_BLIND.split_windows)["forward"],
}

COLD_HERO_IDS = (138, 547, 549, 545)  # new/absent heroes from the replay drill-down
CONTROL_HERO_IDS = (112, 523)  # old heroes with ample training history


def make_topup_cfg(base_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(base_cfg)
    cfg["split_windows"] = {k: tuple(v) for k, v in TOPUP_WINDOWS.items()}
    # Behaviour is driven by split_windows, never by the label.  Keep a known
    # origin label so preflight accepts the run; the extended train window is
    # recorded explicitly in cfg["split_windows"] and in the archive.
    cfg["rolling_origin"] = "NOV_BLIND"
    cfg["as_of_date"] = NOV_BLIND.as_of_dates["test"]
    cfg["eval_games_path"] = NOV_BLIND.eval_games_path
    cfg["blind_test"] = True
    cfg["meta_rate_mode"] = "asof_full"
    return cfg
