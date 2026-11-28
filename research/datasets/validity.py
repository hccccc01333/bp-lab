"""Data-validity gate: hero reworks, patch drift and as-of feature leakage.

Why this module exists
----------------------
A historical BP decision is only evidence about *today's* policy if the heroes
involved still mean what they meant when the decision was made.  A hero rework
or a large balance change breaks that assumption; training on such decisions
can silently make every downstream comparison meaningless.  The project already
has a rework classifier (``src/kplbp/data/hero_reworks.py``,
``docs/hero_rework_filter.md``).  The research lab must expose it as an
explicit, versioned protocol axis instead of hoping a clean file was used.

Two distinct problems are tracked here:

1. **Stale heroes** — a hero in a game had a major mechanism change *after*
   the game date.  ``tier_b`` (conservative) uses 重做/重塑/玩法升级/定位调整
   keywords; ``tier_a`` additionally uses 机制/新增效果/移除效果.
2. **Unlagged meta rates** — ``heroes.parquet`` pick/ban rates are computed
   over the full corpus.  Any experiment using them at an as-of date has a
   future-information leak unless a lagged table is supplied.

V1 supports game-level filtering (``rework_tier_b`` / ``rework_tier_a``) and
records the unfiltered baseline as a sensitivity arm.  Hero-level masking
(``hero_mask_tier_b``) and soft down-weighting (``soft_tier_b``) have prepared
data files but are NOT wired into the V1 runner; they are reported as such.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kplbp.paths import PROCESSED_DIR

REWORK_DIR = PROCESSED_DIR / "hero_reworks"
GAMES_ALL = PROCESSED_DIR / "games.parquet"

#: Supported game-level validity policies.  Everything else must be rejected.
VALIDITY_POLICIES: tuple[str, ...] = (
    "unfiltered",
    "rework_tier_b",
    "rework_tier_a",
    "hero_mask_tier_b",
    "soft_tier_b",
)

#: Only these can be materialised as a games parquet for TaskBuilder.
GAME_LEVEL_POLICIES: tuple[str, ...] = ("unfiltered", "rework_tier_b", "rework_tier_a")

GAMES_BY_POLICY: dict[str, Path] = {
    "unfiltered": GAMES_ALL,
    "rework_tier_b": REWORK_DIR / "games_valid_tier_b.parquet",
    "rework_tier_a": REWORK_DIR / "games_valid_tier_a.parquet",
    "hero_mask_tier_b": REWORK_DIR / "games_hero_b.parquet",
    "soft_tier_b": REWORK_DIR / "games_soft_b.parquet",
}

#: Per-decision variant families. ``base`` is the full 9,857-game corpus;
#: ``global`` is the 2025-09-25 version-family cut (1,875 games).  Both have
#: matching ``hero_b`` (LEGACY=0) and ``soft_b`` (sample_weight) sidecars.
#: NOTE: the sidecars are never fed to TaskBuilder directly: LEGACY=0 is not in
#: the hero action space and TaskBuilder would silently reorder those labels.
VARIANT_FAMILY_PATHS: dict[str, tuple[Path, Path, Path]] = {
    "base": (
        GAMES_ALL,
        REWORK_DIR / "games_hero_b.parquet",
        REWORK_DIR / "games_soft_b.parquet",
    ),
    "global": (
        REWORK_DIR / "games_global.parquet",
        REWORK_DIR / "games_global_hero_b.parquet",
        REWORK_DIR / "games_global_soft_b.parquet",
    ),
}


def resolve_games_path(validity: str, games_path: str | Path | None = None) -> Path:
    """Resolve a validity policy to its corpus, or raise a clear error."""
    if validity not in VALIDITY_POLICIES:
        raise ValueError(
            f"unknown validity policy {validity!r}; expected one of {VALIDITY_POLICIES}"
        )
    if games_path is not None:
        p = Path(games_path)
        if not p.exists():
            raise FileNotFoundError(f"games_path does not exist: {p}")
        return p
    p = GAMES_BY_POLICY[validity]
    if not p.exists():
        raise FileNotFoundError(
            f"validity={validity} requires {p}; run scripts/analyze_hero_reworks.py "
            "and scripts/build_rework_variants.py to regenerate"
        )
    return p


def _hero_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        # Parquet round-trips sometimes leave list columns as "[105, 106]".
        try:
            return [int(x) for x in ast.literal_eval(value)]
        except (ValueError, SyntaxError):
            return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


def stale_hero_ids(
    row: Any,
    valid_from: dict[int, pd.Timestamp],
    *,
    cols: Sequence[str] = ("picks_blue", "picks_red", "bans_blue", "bans_red"),
) -> list[int]:
    """Heroes in this game whose major rework happened after the game date."""
    game_date = pd.Timestamp(str(row.date)[:10])
    ids: set[int] = set()
    for col in cols:
        ids.update(_hero_ids(getattr(row, col, None)))
    # Heroes with no recorded major change are treated as never reworked.
    return sorted(hid for hid in ids if valid_from.get(hid, pd.Timestamp.min) > game_date)


def audit_validity(
    games: pd.DataFrame,
    *,
    tier: str = "tier_b",
    split_windows: dict[str, tuple[str | None, str | None]] | None = None,
) -> dict[str, Any]:
    """Quantify stale-hero contamination of a games frame.

    Returns a JSON-serialisable dict with per-split stale rates, the leading
    stale heroes, and an explicit ``meta_rate_asof_leak`` flag (True unless a
    caller proves otherwise).  Pure audit: never mutates ``games``.
    """
    from kplbp.data.hero_reworks import load_valid_from

    if tier not in ("tier_a", "tier_b"):
        raise ValueError(f"unknown tier {tier}")
    valid_from = load_valid_from(tier)
    windows = split_windows or {
        "train": (None, "2026-09-01"),
        "val": ("2026-09-01", "2026-10-01"),
        "test": ("2026-10-01", "2026-11-01"),
        "forward": ("2026-11-01", None),
    }
    stale_counts: dict[str, int] = {}
    totals: dict[str, int] = {}
    affected: dict[int, int] = {}
    for row in games.itertuples(index=False):
        d = str(pd.Timestamp(str(row.date)[:10]).strftime("%Y-%m-%d"))
        split = next(
            (name for name, (lo, hi) in windows.items()
             if (lo is None or d >= lo) and (hi is None or d < hi)),
            "other",
        )
        totals[split] = totals.get(split, 0) + 1
        stale = stale_hero_ids(row, valid_from)
        if stale:
            stale_counts[split] = stale_counts.get(split, 0) + 1
            for hid in stale:
                affected[hid] = affected.get(hid, 0) + 1
    n_total = int(len(games))
    n_stale = int(sum(stale_counts.values()))
    top = sorted(affected.items(), key=lambda kv: -kv[1])[:10]
    return {
        "tier": tier,
        "n_games": n_total,
        "n_stale_games": n_stale,
        "stale_game_rate": (n_stale / n_total) if n_total else float("nan"),
        "by_split": {
            name: {
                "n": int(totals.get(name, 0)),
                "n_stale": int(stale_counts.get(name, 0)),
                "stale_rate": (
                    stale_counts.get(name, 0) / totals[name]
                    if totals.get(name, 0) else float("nan")
                ),
            }
            for name in windows
        },
        "top_stale_heroes": [
            {"hero_id": hid, "n_games": count} for hid, count in top
        ],
        "meta_rate_asof_leak": True,
        "meta_rate_note": (
            "heroes.parquet pick/ban rates span the whole corpus; experiments using them "
            "as as-of features need a lagged table (TODO: V2) or must be labelled leaked"
        ),
        "rework_source": "docs/hero_rework_filter.md (tianyuan adjustments, 3,644 records)",
    }


# ---------------------------------------------------------------------------
# V3: per-decision adjustments from the unwired hero_b / soft_b corpora
# ---------------------------------------------------------------------------

#: The only column that uniquely identifies a games.parquet row (9,857/9,857).
TASK_ROW_KEY_FIELD = "battle_id"

#: Concrete remediation for the missing task -> games-row key.
TASK_ROW_MAPPING_HINT = (
    "DecisionTask does not carry 'battle_id'. TaskBuilder.build() sets "
    "series_id=row.match_id and game_index=row.game_no, but (match_id, game_no) "
    "is duplicated for 6 historical match_ids (14 rows) and row.game_index "
    "differs from row.game_no on 24 rows. Propagate row.battle_id into "
    "DecisionTask (a `battle_id` attribute or meta['battle_id']) in "
    "src/kplbp/bench/tasks.py; until then the mapping is ambiguous for those rows."
)

_PICK_BAN_COLS = ("picks_blue", "picks_red", "bans_blue", "bans_red")


@dataclass(frozen=True)
class _VariantIndex:
    """Lookup tables built from the base corpus and its hero_b / soft_b variants."""

    stale_by_battle: dict[str, frozenset[int]]
    stale_by_match_game: dict[tuple[str, int], frozenset[int]]
    weight_by_battle: dict[str, float]
    weight_by_match_game: dict[tuple[str, int], float]
    ambiguous_match_game: frozenset[tuple[str, int]]
    n_rows: int


@lru_cache(maxsize=8)
def _load_variant_index(tier: str = "tier_b", family: str = "base") -> _VariantIndex:
    """Build (and cache) the task -> variant-row lookup tables.

    ``games_hero_b.parquet`` has no ``LEGACY`` column: stale heroes are encoded
    by replacing their hero id with the ``0`` sentinel in the pick/ban lists.
    Comparing the base corpus with the variant therefore recovers the exact set
    of stale hero ids. ``games_soft_b.parquet`` supplies ``sample_weight``.

    ``family`` selects the base (9,857 games) or global-cut (1,875 games)
    sidecar set.  Default ``base`` keeps the original V3 behaviour.
    """
    if tier != "tier_b":
        raise ValueError(
            f"only tier_b per-decision variants exist; got tier={tier!r}. "
            "Games-level tiers must use resolve_games_path() instead."
        )
    if family not in VARIANT_FAMILY_PATHS:
        raise ValueError(
            f"unknown variant family {family!r}; expected one of {list(VARIANT_FAMILY_PATHS)}"
        )
    paths = VARIANT_FAMILY_PATHS[family]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"V3 corpus missing: {path}; run scripts/build_rework_variants.py to regenerate"
            )
    base = pd.read_parquet(paths[0])
    hero = pd.read_parquet(paths[1])
    soft = pd.read_parquet(paths[2])
    if "sample_weight" not in soft.columns:
        raise ValueError(f"{paths[2]} has no 'sample_weight' column")
    base_by_battle = {str(row.battle_id): row for row in base.itertuples(index=False)}
    if len(base_by_battle) != len(base):
        raise ValueError(f"battle_id is not unique in {paths[0]}")

    stale_by_battle: dict[str, frozenset[int]] = {}
    stale_by_match_game: dict[tuple[str, int], frozenset[int]] = {}
    seen: dict[tuple[str, int], str] = {}
    ambiguous: set[tuple[str, int]] = set()
    for row in hero.itertuples(index=False):
        bid = str(row.battle_id)
        ref = base_by_battle.get(bid)
        if ref is None:
            raise ValueError(f"{paths[1]} has battle_id {bid!r} absent from {paths[0]}")
        original = set().union(*[_hero_ids(getattr(ref, col, None)) for col in _PICK_BAN_COLS])
        variant = set().union(*[_hero_ids(getattr(row, col, None)) for col in _PICK_BAN_COLS])
        stale_by_battle[bid] = frozenset(original - variant)
        key = (str(row.match_id), int(row.game_no))
        prior = seen.setdefault(key, bid)
        if prior != bid:
            ambiguous.add(key)
        stale_by_match_game[key] = frozenset(original - variant)

    weight_by_battle: dict[str, float] = {}
    weight_by_match_game: dict[tuple[str, int], float] = {}
    for row in soft.itertuples(index=False):
        bid = str(row.battle_id)
        if bid not in base_by_battle:
            raise ValueError(f"{paths[2]} has battle_id {bid!r} absent from {paths[0]}")
        weight = float(row.sample_weight)
        weight_by_battle[bid] = weight if np.isfinite(weight) else 1.0
        key = (str(row.match_id), int(row.game_no))
        weight_by_match_game[key] = weight_by_battle[bid]

    return _VariantIndex(
        stale_by_battle=stale_by_battle,
        stale_by_match_game=stale_by_match_game,
        weight_by_battle=weight_by_battle,
        weight_by_match_game=weight_by_match_game,
        ambiguous_match_game=frozenset(ambiguous),
        n_rows=int(len(base)),
    )


def _task_row_key(task: Any) -> tuple[str, Any]:
    """Return the best available corpus-row key for a ``DecisionTask``."""
    meta = getattr(task, "meta", None) or {}
    battle = getattr(task, TASK_ROW_KEY_FIELD, None) or meta.get(TASK_ROW_KEY_FIELD)
    if battle is not None:
        return (TASK_ROW_KEY_FIELD, str(battle))
    series_id = getattr(task, "series_id", None)
    if series_id is None:
        raise NotImplementedError(f"DecisionTask is missing 'series_id'; {TASK_ROW_MAPPING_HINT}")
    game_index = getattr(task, "game_index", None)
    if game_index is None:
        raise NotImplementedError(f"DecisionTask is missing 'game_index'; {TASK_ROW_MAPPING_HINT}")
    # TaskBuilder sets game_index=row.game_no (not row.game_index).
    return ("match_game_no", (str(series_id), int(game_index)))


def _index_lookup(index: _VariantIndex, task: Any, *, what: str) -> Any:
    kind, key = _task_row_key(task)
    if kind == TASK_ROW_KEY_FIELD:
        table = index.stale_by_battle if what == "masks" else index.weight_by_battle
    else:
        if key in index.ambiguous_match_game:
            raise NotImplementedError(
                f"ambiguous task->games-row mapping for (series_id={key[0]!r}, "
                f"game_index={key[1]}): two corpus rows share (match_id, game_no). "
                f"{TASK_ROW_MAPPING_HINT}"
            )
        table = index.stale_by_match_game if what == "masks" else index.weight_by_match_game
    if key not in table:
        raise ValueError(
            f"no games row for {kind}={key!r} in the V3 variant corpus "
            f"({index.n_rows} rows); synthetic or custom tasks cannot be adjusted"
        )
    return table[key]


def _task_hero_ids(task: Any) -> tuple[int, ...]:
    """Hero ids of the task's action space, in legal_mask column order."""
    table = getattr(getattr(task, "state", None), "hero_table", None)
    ids = getattr(table, "hero_ids", None)
    if ids is None:
        raise NotImplementedError(
            "DecisionTask.state.hero_table.hero_ids is missing; V3 masks need the "
            "action-space hero order (TaskBuilder already supplies HeroTable.hero_ids)"
        )
    return tuple(int(h) for h in ids)


def hero_masks_for_tasks(
    tasks: Sequence[Any], *, tier: str = "tier_b", family: str = "base"
) -> np.ndarray:
    """Per-decision legality masks with stale heroes removed.

    For each task the returned row is ``legal_mask AND not stale(game)``, where
    stale heroes are the ids replaced by ``LEGACY = 0`` in
    ``games_hero_b.parquet`` for the mapped games row. Shape is
    ``(n_tasks, n_heroes)`` with hero order from ``state.hero_table.hero_ids``.

    Raises
    ------
    NotImplementedError
        If the task lacks a unique corpus-row key (``battle_id`` preferred;
        ``series_id`` + ``game_index`` fallback is ambiguous for 14 historical
        rows) or lacks ``hero_table.hero_ids``. No all-True mask is fabricated.
    """
    # Keep the one-argument call for the default family: V3 tests monkeypatch
    # this loader with a single-argument stub.
    index = _load_variant_index(tier) if family == "base" else _load_variant_index(tier, family)
    if not len(tasks):
        return np.zeros((0, 0), dtype=bool)
    hero_ids = _task_hero_ids(tasks[0])
    pos = {hid: i for i, hid in enumerate(hero_ids)}
    out = np.empty((len(tasks), len(hero_ids)), dtype=bool)
    for i, task in enumerate(tasks):
        if _task_hero_ids(task) != hero_ids:
            raise ValueError("tasks use different hero_tables; cannot form a shared mask matrix")
        legal = np.asarray(task.legal_mask, dtype=bool)
        if legal.shape != (len(hero_ids),):
            raise ValueError(
                f"task {getattr(task, 'decision_id', i)!r}: legal_mask shape {legal.shape} "
                f"does not match {len(hero_ids)} heroes"
            )
        mask = legal.copy()
        for hid in _index_lookup(index, task, what="masks"):
            j = pos.get(int(hid))
            if j is not None:
                mask[j] = False
        out[i] = mask
    return out


def sample_weights_for_tasks(
    tasks: Sequence[Any], *, tier: str = "tier_b", family: str = "base"
) -> np.ndarray:
    """Per-decision ``sample_weight`` from ``games_soft_b.parquet``.

    Shape is ``(n_tasks,)``, dtype ``float64``. Non-finite stored weights are
    replaced by 1.0. Uses the same corpus-row key rules and the same loud
    :class:`NotImplementedError` as :func:`hero_masks_for_tasks`.
    """
    index = _load_variant_index(tier) if family == "base" else _load_variant_index(tier, family)
    return np.asarray([float(_index_lookup(index, task, what="weights")) for task in tasks],
                      dtype=np.float64)


def resolve_task_adjustments(validity: str, tasks: Sequence[Any]) -> dict[str, Any]:
    """Dispatcher giving the runner one call for all five validity policies.

    Returns ``{"hero_masks": ndarray | None, "sample_weights": ndarray | None,
    "note": str}``. Game-level policies need no per-decision adjustment and
    return both arrays as ``None`` with an explanatory note; the two unwired
    tier_b policies materialise masks / weights via the V3 corpus providers.
    """
    if validity not in VALIDITY_POLICIES:
        raise ValueError(
            f"unknown validity policy {validity!r}; expected one of {VALIDITY_POLICIES}"
        )
    if validity in GAME_LEVEL_POLICIES:
        return {
            "hero_masks": None,
            "sample_weights": None,
            "note": (
                f"validity={validity} is a game-level corpus policy: the corpus itself "
                "encodes the verdict, so no per-decision adjustment is needed"
            ),
        }
    if validity == "hero_mask_tier_b":
        return {
            "hero_masks": hero_masks_for_tasks(tasks, tier="tier_b"),
            "sample_weights": None,
            "note": (
                "validity=hero_mask_tier_b: mask = legal_mask AND not LEGACY=0/stale "
                "(games_hero_b.parquet), applied per decision"
            ),
        }
    return {
        "hero_masks": None,
        "sample_weights": sample_weights_for_tasks(tasks, tier="tier_b"),
        "note": (
            "validity=soft_tier_b: per-decision sample_weight = 1 - 0.5*n_stale/17 "
            "(games_soft_b.parquet), to be used in the BC loss"
        ),
    }
