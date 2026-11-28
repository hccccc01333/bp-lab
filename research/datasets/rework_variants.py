"""Registry and task-level plumbing for the 8 hero-rework data variants.

Why this module exists
----------------------
``game_level_bc_outcome`` prepared eight corpora under
``data/processed/hero_reworks/``.  BP Research Lab V1 can already consume the
whole-game filtered ones via ``validity`` + a games parquet.  The hero-level
ones (``games_hero_b`` / ``games_soft_b`` / their combinations) carry information
*outside* the standard DecisionTask channel:

* ``LEGACY=0`` placeholders in pick/ban lists -- feeding those files directly to
  ``TaskBuilder`` silently reorders labels (hero 0 is not in the action space,
  so ``TaskBuilder`` swaps it with the next legal hero), which is exactly the
  silent corruption the V1 docs forbid;
* ``sample_weight`` -- ignored by every A01-A06 fit.

This module keeps the *base* corpus as the task source, resolves each task back
to its corpus row (``battle_id``, stamped here because ``DecisionTask`` does not
carry it), and materialises ``hero_masks`` / ``sample_weights`` arrays that the
rework-aware runner passes explicitly to the carrier model's ``fit``.  Nothing
is guessed: if a task cannot be mapped uniquely, a loud ``NotImplementedError``
is raised and the experiment is archived as ``invalid``/``unsupported``.

The registry is intentionally a separate constant from
``validity.VALIDITY_POLICIES``: the latter is a frozen V1 contract, and its
exact membership is asserted by the test suite.  New policies live here and are
opted into by preflight / benchmark via this module.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from research.datasets.validity import (
    GAMES_ALL,
    REWORK_DIR,
    TASK_ROW_MAPPING_HINT,
    _hero_ids,
    hero_masks_for_tasks,
    resolve_games_path,
    sample_weights_for_tasks,
)

#: Additional validity policies understood by the rework-aware path only.
REWORK_VARIANT_POLICIES: frozenset[str] = frozenset(
    {
        "rework_hero_soft_b",
        "rework_global",
        "rework_global_strict_b",
        "rework_global_hero_soft_b",
    }
)

#: Policies whose signal is a per-decision adjustment rather than a corpus.
#: The standard V1 runner must reject these; only the rework-aware runner may
#: materialise and consume them.
TASK_ADJUSTMENT_POLICIES: frozenset[str] = frozenset(
    {
        "hero_mask_tier_b",
        "soft_tier_b",
        "rework_hero_soft_b",
        "rework_global_hero_soft_b",
    }
)

REWORK_RUNNER_TAG = "rework_runner_v1"
_PICK_BAN_COLS = ("picks_blue", "picks_red", "bans_blue", "bans_red")


@dataclass(frozen=True)
class ReworkVariant:
    """One of the eight ``game_level_bc_outcome`` data variants."""

    key: str
    validity: str
    games_path: Path
    adjustment: str  # none | hero_mask | sample_weight | both
    family: str  # base | global (variant sidecar family)
    description: str
    provenance: tuple[Path, ...] = ()

    @property
    def needs_task_adjustment(self) -> bool:
        return self.adjustment != "none"


VARIANTS: dict[str, ReworkVariant] = {
    v.key: v
    for v in (
        ReworkVariant(
            "tier_b", "rework_tier_b", REWORK_DIR / "games_valid_tier_b.parquet",
            "none", "base", "strict whole-game rework filter (tier_b), Lab default",
        ),
        ReworkVariant(
            "tier_a", "rework_tier_a", REWORK_DIR / "games_valid_tier_a.parquet",
            "none", "base", "broad whole-game rework filter (tier_a), 500 games",
        ),
        ReworkVariant(
            "hero_b", "hero_mask_tier_b", GAMES_ALL,
            "hero_mask", "base", "keep all games, mask stale heroes (LEGACY=0)",
            (REWORK_DIR / "games_hero_b.parquet",),
        ),
        ReworkVariant(
            "soft_b", "soft_tier_b", GAMES_ALL,
            "sample_weight", "base", "keep all games, soft down-weight stale games",
            (REWORK_DIR / "games_soft_b.parquet",),
        ),
        ReworkVariant(
            "hero_soft_b", "rework_hero_soft_b", GAMES_ALL,
            "both", "base", "LEGACY mask + per-decision sample_weight",
            (
                REWORK_DIR / "games_hero_b.parquet",
                REWORK_DIR / "games_soft_b.parquet",
                REWORK_DIR / "games_hero_soft_b.parquet",
            ),
        ),
        ReworkVariant(
            "global", "rework_global", REWORK_DIR / "games_global.parquet",
            "none", "global", "global version cut 2025-09-25 (V10x->V11x)",
        ),
        ReworkVariant(
            "global_strict_b", "rework_global_strict_b",
            REWORK_DIR / "games_global_strict_b.parquet",
            "none", "global", "global version cut + strict whole-game rework filter",
        ),
        ReworkVariant(
            "global_hero_soft_b", "rework_global_hero_soft_b",
            REWORK_DIR / "games_global.parquet",
            "both", "global", "global version cut + LEGACY mask + sample_weight",
            (
                REWORK_DIR / "games_global_hero_b.parquet",
                REWORK_DIR / "games_global_soft_b.parquet",
                REWORK_DIR / "games_global_hero_soft_b.parquet",
            ),
        ),
    )
}

BY_VALIDITY: dict[str, ReworkVariant] = {v.validity: v for v in VARIANTS.values()}


def resolve_variant_games_path(validity: str, games_path: str | Path | None = None) -> Path:
    """Resolve a variant validity to the corpus TaskBuilder must read.

    Explicit ``games_path`` always wins.  Per-decision adjustment variants map
    to their *base* corpus: their LEGACY/weight sidecars are consumed by
    :func:`variant_task_adjustments`, never by TaskBuilder.
    """
    if games_path is not None:
        path = Path(games_path)
        if not path.exists():
            raise FileNotFoundError(f"games_path does not exist: {path}")
        return path
    variant = BY_VALIDITY.get(validity)
    if variant is not None:
        path = variant.games_path
        if not path.exists():
            raise FileNotFoundError(f"rework variant {variant.key} requires {path}")
        return path
    return resolve_games_path(validity, None)


def stamp_battle_ids(tasks: Sequence[Any], games: pd.DataFrame) -> dict[str, Any]:
    """Attach the unique corpus ``battle_id`` to every task.

    ``DecisionTask`` has no ``battle_id``; the (series_id, game_index) fallback
    is ambiguous for 6 historical match_ids (14 rows).  We disambiguate by the
    expert hero set of each game: a task group must overlap exactly one corpus
    row's pick/ban set.  A tie or zero overlap raises ``NotImplementedError`` --
    no guess, no silent fallback.

    Returns an audit dict; each task receives a ``battle_id`` attribute that the
    V3 lookup tables prefer over the ambiguous key.
    """
    rows: dict[tuple[str, int], list[tuple[str, frozenset[int]]]] = defaultdict(list)
    for row in games.itertuples(index=False):
        heroes: set[int] = set()
        for col in _PICK_BAN_COLS:
            heroes.update(int(h) for h in _hero_ids(getattr(row, col, None)))
        key = (str(row.match_id), int(row.game_no))
        rows[key].append((str(row.battle_id), frozenset(heroes)))

    groups: dict[tuple[str, int], set[int]] = defaultdict(set)
    for task in tasks:
        groups[(str(task.series_id), int(getattr(task, "game_index", 0)))].add(
            int(getattr(task, "expert_hero_id", -1))
        )

    n_unique = n_disambiguated = 0
    for (series, game_no), task_heroes in groups.items():
        candidates = rows.get((series, game_no), [])
        if not candidates:
            raise ValueError(
                f"no games row for (match_id={series!r}, game_no={game_no}) in the variant corpus"
            )
        if len(candidates) == 1:
            chosen = candidates[0][0]
            n_unique += 1
        else:
            scores = [len(task_heroes & heroes) for _bid, heroes in candidates]
            best = max(scores)
            winners = [c for c, s in zip(candidates, scores) if s == best]
            if len(winners) != 1 or best <= 0:
                raise NotImplementedError(
                    "ambiguous task->games-row mapping for "
                    f"(series_id={series!r}, game_index={game_no}): "
                    f"overlap scores {scores}. {TASK_ROW_MAPPING_HINT}"
                )
            chosen = winners[0][0]
            n_disambiguated += 1
        for task in tasks:
            if (str(task.series_id), int(getattr(task, "game_index", 0))) == (series, game_no):
                prior = getattr(task, "battle_id", None)
                if prior is not None and str(prior) != chosen:
                    raise ValueError(
                        f"task {getattr(task, 'decision_id', '?')} already has battle_id "
                        f"{prior!r}, refusing to overwrite with {chosen!r}"
                    )
                task.battle_id = chosen
    return {
        "n_tasks": int(len(tasks)),
        "n_game_groups": int(len(groups)),
        "n_unique_key": int(n_unique),
        "n_disambiguated_by_hero_overlap": int(n_disambiguated),
    }


def variant_task_adjustments(
    validity: str,
    tasks: Sequence[Any],
    games: pd.DataFrame,
) -> dict[str, Any]:
    """Materialise the per-decision adjustments declared by ``validity``.

    Returns ``{"hero_masks": ndarray|None, "sample_weights": ndarray|None,
    "note": str, "audit": dict}``.  The arrays are aligned with ``tasks`` and
    must be passed to the carrier model's ``fit``; failing to do so is a bug,
    not a harmless omission.
    """
    variant = BY_VALIDITY.get(validity)
    if variant is None:
        raise ValueError(f"unknown rework variant validity: {validity!r}")
    if not variant.needs_task_adjustment:
        return {
            "hero_masks": None,
            "sample_weights": None,
            "note": f"validity={validity} is a whole-game corpus filter; no per-decision adjustment",
            "audit": {"adjustment": "none"},
        }
    if not len(tasks):
        return {
            "hero_masks": None,
            "sample_weights": None,
            "note": "no tasks to adjust",
            "audit": {"adjustment": variant.adjustment, "n_tasks": 0},
        }

    audit = stamp_battle_ids(tasks, games)
    audit["adjustment"] = variant.adjustment
    audit["family"] = variant.family
    masks = weights = None
    if variant.adjustment in ("hero_mask", "both"):
        masks = hero_masks_for_tasks(tasks, family=variant.family)
        audit["n_masked_decisions"] = int(
            sum(np.any(~m) for m in masks)  # type: ignore[union-attr]
        )
        audit["n_mask_slots"] = int(np.sum(~masks))  # type: ignore[operator]
    if variant.adjustment in ("sample_weight", "both"):
        weights = sample_weights_for_tasks(tasks, family=variant.family)
        audit["weight_min"] = float(np.min(weights))  # type: ignore[arg-type]
        audit["weight_max"] = float(np.max(weights))  # type: ignore[arg-type]
        audit["weight_mean"] = float(np.mean(weights))  # type: ignore[arg-type]
    note = (
        f"validity={validity}: adjustment={variant.adjustment} materialised from "
        f"{variant.family} sidecars via stamped battle_id; "
        "the rework-aware runner passes it to fit() explicitly"
    )
    return {
        "hero_masks": masks,
        "sample_weights": weights,
        "note": note,
        "audit": audit,
    }


def sha256_of(path: Path) -> str:
    """Short sha256 fingerprint for archived provenance."""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def provenance_for(validity: str, games_path: str | Path | None = None) -> dict[str, str]:
    """Map every corpus actually consumed by a variant to a short sha256."""
    variant = BY_VALIDITY.get(validity)
    paths: list[Path] = []
    if games_path is not None:
        paths.append(Path(games_path))
    elif variant is not None:
        paths.append(variant.games_path)
        paths.extend(p for p in variant.provenance if p.exists())
    out = {str(p): sha256_of(p) for p in paths if p.exists()}
    if variant is not None and variant.needs_task_adjustment:
        out["adjustment"] = variant.adjustment
        out["sidecar_family"] = variant.family
    return out
