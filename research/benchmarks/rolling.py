"""Rolling origins and the November blind-test protocol.

An origin is a frozen (inclusive-start, exclusive-end) window triple plus the
as-of date of each split.  ``FINAL`` is the unchanged V2 window; ``R1``..``R3``
are strictly earlier, non-overlapping windows.  ``NOV_BLIND`` reuses the FINAL
training window but evaluates on the 2026-11 forward corpus supplied through
``eval_games_path``; it is selected by ``--blind-test`` in the CLI.

Nothing in this module mutates data.  Custom windows are passed to
:func:`research.benchmarks.build_benchmark`, which installs them for task
construction, validity auditing and (in the runner) leakage auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from kplbp.bench.tasks import DEFAULT_SPLIT_WINDOWS

from .coach_prediction.benchmark import BenchmarkBundle, build_benchmark

SplitWindow = tuple[str | None, str | None]


@dataclass(frozen=True)
class RollingOrigin:
    """One chronological, non-overlapping evaluation protocol."""

    name: str
    description: str
    split_windows: Mapping[str, SplitWindow]
    as_of_dates: Mapping[str, str]
    eval_games_path: str = ""


# Ordered: earliest first, FINAL last.  Train as-of is the last day before the
# train window ends; val/test as-of dates are the last day of their windows.
ROLLING_ORIGINS: dict[str, RollingOrigin] = {
    "R1": RollingOrigin(
        name="R1",
        description="Early spring: train before Apr 2026, val=Apr, test=May.",
        split_windows={
            "train": (None, "2026-04-01"),
            "val": ("2026-04-01", "2026-05-01"),
            "test": ("2026-05-01", "2026-06-01"),
            "forward": DEFAULT_SPLIT_WINDOWS["forward"],
        },
        as_of_dates={
            "train": "2026-03-31",
            "val": "2026-04-30",
            "test": "2026-05-31",
        },
    ),
    "R2": RollingOrigin(
        name="R2",
        description="Early summer: train before Jun 2026, val=Jun, test=Jul.",
        split_windows={
            "train": (None, "2026-06-01"),
            "val": ("2026-06-01", "2026-07-01"),
            "test": ("2026-07-01", "2026-08-01"),
            "forward": DEFAULT_SPLIT_WINDOWS["forward"],
        },
        as_of_dates={
            "train": "2026-05-31",
            "val": "2026-06-30",
            "test": "2026-07-31",
        },
    ),
    "R3": RollingOrigin(
        name="R3",
        description="Late summer: train before Aug 2026, val=Aug, test=Sep.",
        split_windows={
            "train": (None, "2026-08-01"),
            "val": ("2026-08-01", "2026-09-01"),
            "test": ("2026-09-01", "2026-10-01"),
            "forward": DEFAULT_SPLIT_WINDOWS["forward"],
        },
        as_of_dates={
            "train": "2026-07-31",
            "val": "2026-08-31",
            "test": "2026-09-30",
        },
    ),
    "FINAL": RollingOrigin(
        name="FINAL",
        description="V2 protocol: train before Sep 2026, val=Sep, test=Oct.",
        split_windows=dict(DEFAULT_SPLIT_WINDOWS),
        as_of_dates={
            "train": "2026-08-31",
            "val": "2026-09-30",
            "test": "2026-10-31",
        },
    ),
}

#: 2026-11 forward corpus; the primary split is read from this file, not from
#: the cleaned training corpus.  A second corpus is mandatory for a blind test.
DEFAULT_BLIND_GAMES_PATH = "data/processed/games_with_nov.parquet"

NOV_BLIND: RollingOrigin = RollingOrigin(
    name="NOV_BLIND",
    description=(
        "Blind forward test: FINAL train/val, 2026-11 test from games_with_nov, "
        "as_of 2026-11-30 (>= 2 day snapshot lag)."
    ),
    split_windows={
        "train": (None, "2026-09-01"),
        "val": ("2026-09-01", "2026-10-01"),
        "test": ("2026-11-01", "2026-12-01"),
        "forward": DEFAULT_SPLIT_WINDOWS["forward"],
    },
    as_of_dates={"train": "2026-08-31", "val": "2026-09-30", "test": "2026-11-30"},
    eval_games_path=DEFAULT_BLIND_GAMES_PATH,
)


def resolve_origin(name: str | RollingOrigin, *, blind_test: bool = False) -> RollingOrigin:
    """Resolve an origin name; ``--blind-test`` maps FINAL to ``NOV_BLIND``."""
    if isinstance(name, RollingOrigin):
        origin = name
    elif blind_test or str(name).upper() == NOV_BLIND.name:
        origin = NOV_BLIND
    elif name in ROLLING_ORIGINS:
        origin = ROLLING_ORIGINS[name]
    else:
        raise ValueError(
            f"unknown rolling origin {name!r}; "
            f"expected one of {list(ROLLING_ORIGINS)}"
        )
    return origin


def build_rolling_benchmark(origin: str | RollingOrigin, **kwargs: Any) -> BenchmarkBundle:
    """Build a bundle for a named origin, recording ``rolling_origin`` on it.

    Extra keyword arguments are forwarded to
    :func:`research.benchmarks.build_benchmark`.  The origin's windows and
    primary-split as-of date are applied unless the caller overrides them
    explicitly.  For ``NOV_BLIND`` (or ``blind_test=True``) the default eval
    corpus is used when the caller does not supply ``eval_games_path``.
    """
    resolved = resolve_origin(
        origin,
        blind_test=bool(kwargs.get("blind_test", False)),
    )
    if resolved.name == "NOV_BLIND":
        kwargs.setdefault("eval_games_path", resolved.eval_games_path)
        kwargs.setdefault("blind_test", True)
    kwargs.setdefault("split_windows", dict(resolved.split_windows))
    kwargs.setdefault("as_of_date", resolved.as_of_dates[kwargs.get("split", "test")])
    kwargs.setdefault("rolling_origin", resolved.name)
    return build_benchmark(**kwargs)
