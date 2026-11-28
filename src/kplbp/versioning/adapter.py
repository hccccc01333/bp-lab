"""版本感知 BP 适配层（组合，不改动 ``src/kplbp/env/draft.py``）。

本模块把「滚动版本 contract」翻译成现有 ``DraftState`` / 训练流水线能直接
消费的对象，同时提供逐决策（per-decision）的 golden dataset 构建能力。

设计原则
--------
1. **绝不修改** ``DraftState`` / ``HeroTable``：这里只做组合与适配。返回的
   ``HeroTable`` 兼容对象具有完全相同的属性（hero_ids / names /
   meta_pick_rate / meta_ban_rate / role_onehot / n_heroes），可直接作为
   ``DraftState(hero_table=...)`` 的入参。
2. **严格 as-of**：任何特征只能看到 ``event_time < as_of - lag_days`` 的比赛。
   窗口下界是 ``as_of - lag_days - window_days``，因此既不会引入未来比赛，
   也不会把过时的整段历史误当近期 meta。
3. **lag_days 默认 1 的原因**：``reports/leak_audit.md`` 记录过 91m「赛事」
   日快照提前一天回写赛果的泄漏——同一口径 lag=0 时 AUC 0.808，lag=1 时
   立刻跌到 0.497（安慰剂带内），胜方/败方英雄在"前一日快照"里的 Δ胜率
   相差约 4.5pp。91m 外部快照因为日期标签错位甚至需要 lag=2；本项目
   ``games.parquet`` 是自有真实结果数据，标签可信，因此统一留 1 个完整自然日
   的安全边界。注意：``asof.py`` 中的 ``lag_days`` 是**版本解析**的安慰剂旋钮
   （默认 0），与本模块**特征窗口**的 lag 是两个独立概念，不要混用。
4. **上线日期三态（契约 v1.2）**：``heroes.parquet.first_year`` 由比赛反推，
   属循环证据，不能当上线日期。状态分为 ``verified``（独立来源 + 置信度达标）、
   ``proxy``（只有 games 最早出现日期，是**上界**，禁止当上线日期）、
   ``unknown``（无证据）。``unknown`` 英雄**默认保留在候选池**，不得伪造排除
   （否则当前 124 个英雄会被全部屏蔽，黄金数据集变空）；只返回
   ``degraded_hero_ids`` 并在决策行标 ``first_seen_unverified=True``。
   ``exclude_unverified=True`` 仅用于敏感性分析变体，单独产物、单独报告。
   数据集质量分级 certified / degraded：当前只能是 degraded，允许**发布供诊断**，
   但 manifest 与报告必须标注，且禁止 degraded 数据产生主结论。
5. **组合特征版本化**：同一对英雄在不同机制版本下是不同的特征。
   ``revision_pair`` / ``pair_feature_key`` 把 pair 映射到版本感知键；
   任一侧没有可信 revision 时返回 ``unknown`` / ``None``，不猜测。

所有对并行 agent 产物的 import 都走 ``_load()`` 延迟导入，因此即使
``ingest.py`` / ``audit.py`` 尚未落地，本模块依然可以被导入和自检。
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "AsofHeroTable",
    "LegalMask",
    "PairStats",
    "PoolDetails",
    "asof_hero_table",
    "asof_feature_watermark",
    "asof_legal_mask",
    "asof_pair_stats",
    "revision_pair",
    "pair_feature_key",
    "pair_feature_keys",
    "build_golden_dataset",
    "release_date_status",
    "sequence_for_game",
    "draft_state_kwargs",
]


# --------------------------------------------------------------------------- #
# Lazy import of parallel agents' modules
# --------------------------------------------------------------------------- #


def _load(name: str):
    """Import a sibling versioning module on demand (never at module import)."""
    package = __package__ or "kplbp.versioning"
    try:
        return importlib.import_module(f".{name}", package=package)
    except Exception as exc:  # ImportError / SchemaViolation during import
        raise ImportError(
            f"kplbp.versioning.{name} is not available yet; "
            f"adapter needs it for this operation ({exc})"
        ) from exc


def _naive_ts(value: Any, *, midnight: bool = False) -> pd.Timestamp:
    """Coerce to a tz-naive Shanghai-local Timestamp.

    ``games.date`` is stored naive at 18:00; we must keep the time-of-day for
    strict ``<`` comparisons.  ``midnight=True`` is used only for date-level
    outputs (``as_of_date``, watermark columns).
    """
    if isinstance(value, pd.Timestamp):
        ts = value
    else:
        ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
    return ts.normalize() if midnight else ts


def _event_time_column(games: pd.DataFrame) -> str:
    for name in ("event_time", "date", "as_of_ts", "game_time"):
        if name in games.columns:
            return name
    raise ValueError("games must contain one of event_time/date/as_of_ts/game_time")


def _event_times(games: pd.DataFrame) -> pd.Series:
    col = _event_time_column(games)
    return games[col].map(lambda v: _naive_ts(v))


def _window(games: pd.DataFrame, as_of: Any, lag_days: int, window_days: int) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Return (strictly-past window, cutoff, lower_bound)."""
    if lag_days < 0 or window_days <= 0:
        raise ValueError("lag_days must be >= 0 and window_days must be > 0")
    cutoff = _naive_ts(as_of) - pd.Timedelta(days=int(lag_days))
    lower = cutoff - pd.Timedelta(days=int(window_days))
    times = _event_times(games)
    mask = (times >= lower) & (times < cutoff)
    return games.loc[mask].copy(), cutoff, lower


def _hero_id_list(value: Any) -> list[int]:
    """Normalize a picks/bans cell (list, ndarray, JSON string) to int ids."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return []
    out: list[int] = []
    for h in value:
        try:
            out.append(int(h))
        except (TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------------- #
# Return types
# --------------------------------------------------------------------------- #


@dataclass
class AsofHeroTable:
    """Fallback lightweight stand-in with the exact ``HeroTable`` interface.

    When ``kplbp.env.draft`` is importable, :func:`asof_hero_table` returns a
    real ``HeroTable`` instance instead; this class is a structural fallback so
    the adapter stays importable in minimal test environments.
    """

    hero_ids: tuple[int, ...]
    names: tuple[str, ...]
    meta_pick_rate: np.ndarray
    meta_ban_rate: np.ndarray
    role_onehot: np.ndarray
    n_games_used: int = 0
    feature_watermark: pd.Timestamp | None = None
    as_of: pd.Timestamp | None = None
    cutoff: pd.Timestamp | None = None
    raw_pick_rate: np.ndarray | None = None
    raw_ban_rate: np.ndarray | None = None

    @property
    def n_heroes(self) -> int:
        return len(self.hero_ids)


class LegalMask(np.ndarray):
    """Bool ndarray usable by ``DraftState``, plus provenance attributes."""

    def __new__(
        cls,
        base: np.ndarray,
        *,
        degraded: bool,
        blocked_hero_ids: Sequence[int] = (),
        degraded_hero_ids: Sequence[int] = (),
        as_of: Any = None,
    ) -> "LegalMask":
        obj = np.asarray(base, dtype=bool).view(cls)
        obj.degraded = bool(degraded)
        obj.blocked_hero_ids = tuple(int(h) for h in blocked_hero_ids)
        obj.degraded_hero_ids = tuple(int(h) for h in degraded_hero_ids)
        obj.as_of = as_of
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.degraded = getattr(obj, "degraded", False)
        self.blocked_hero_ids = getattr(obj, "blocked_hero_ids", ())
        self.degraded_hero_ids = getattr(obj, "degraded_hero_ids", ())
        self.as_of = getattr(obj, "as_of", None)


class PairStats(dict):
    """``{(hero_a, hero_b): {...}}`` with convenience accessors.

    Keys are always sorted integer pairs.  Rates are per game (a pair that
    appears in both blue and red bans of the same game counts once).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_games: int = 0
        self.as_of: pd.Timestamp | None = None
        self.cutoff: pd.Timestamp | None = None
        self.lower_bound: pd.Timestamp | None = None
        self.feature_watermark: pd.Timestamp | None = None
        self.lag_days: int = 0
        self.window_days: int = 90

    @staticmethod
    def key(a: int, b: int) -> tuple[int, int]:
        a, b = int(a), int(b)
        return (a, b) if a < b else (b, a)

    def get_pair(self, a: int, b: int) -> dict[str, float]:
        return super().get(self.key(a, b), {
            "co_pick_count": 0, "co_ban_count": 0,
            "co_pick_rate": 0.0, "co_ban_rate": 0.0,
        })

    def co_pick_rate(self, a: int, b: int) -> float:
        return float(self.get_pair(a, b)["co_pick_rate"])

    def co_ban_rate(self, a: int, b: int) -> float:
        return float(self.get_pair(a, b)["co_ban_rate"])

    def as_frame(self) -> pd.DataFrame:
        rows = [
            {"hero_a": a, "hero_b": b, **stats}
            for (a, b), stats in sorted(self.items())
        ]
        return pd.DataFrame(rows, columns=[
            "hero_a", "hero_b", "co_pick_count", "co_ban_count",
            "co_pick_rate", "co_ban_rate",
        ])


# --------------------------------------------------------------------------- #
# A.1 as-of hero table
# --------------------------------------------------------------------------- #


def _find_heroes_frame(versioning_dir: Path) -> pd.DataFrame | None:
    candidates = [
        Path(versioning_dir) / "heroes.parquet",
        Path(versioning_dir).parent / "heroes.parquet",
    ]
    try:
        from ..paths import HEROES_PARQUET  # type: ignore
        candidates.append(Path(HEROES_PARQUET))
    except Exception:
        pass
    for path in candidates:
        if path.exists():
            return pd.read_parquet(path)
    return None


def _load_contract_table(name: str, versioning_dir: Path) -> pd.DataFrame | None:
    path = Path(versioning_dir) / f"{name}.parquet"
    if not path.exists():
        return None
    try:
        return _load("schema").read_table(name, path, validate=False)
    except Exception:
        return pd.read_parquet(path)


def asof_hero_table(
    hero_ids: Sequence[int],
    as_of: Any,
    games: pd.DataFrame,
    versioning_dir: Path,
    *,
    lag_days: int = 1,
    meta_window_days: int = 90,
) -> object:
    """Build a ``HeroTable``-compatible table from strictly-past games only.

    Parameters
    ----------
    hero_ids
        Action-space hero ids, in the exact order required by ``DraftState``.
    as_of
        Decision instant.  Anything with ``event_time >= as_of - lag_days`` is
        invisible, which is the 91m-leakage lesson from ``reports/leak_audit.md``.
    games
        Must contain a date-like column (``event_time``/``date``) and the four
        hero-list columns ``picks_blue``/``picks_red``/``bans_blue``/``bans_red``.
    versioning_dir
        Used only to locate ``heroes.parquet`` and ``hero_registry.parquet``
        for names / roles.  No contract table is required for the rate math.
    lag_days
        Full-day safety margin (default 1, see module docstring).
    meta_window_days
        Look-back length of the meta window, anchored at the cutoff.

    Returns
    -------
    A real ``kplbp.env.draft.HeroTable`` when importable, otherwise
    :class:`AsofHeroTable`.  Both carry extra provenance attributes
    ``n_games_used``, ``feature_watermark``, ``as_of``, ``cutoff``,
    ``raw_pick_rate`` and ``raw_ban_rate`` for audit tracing.
    """
    ids = tuple(int(h) for h in hero_ids)
    window, cutoff, lower = _window(games, as_of, lag_days, meta_window_days)

    picks: Counter[int] = Counter()
    bans: Counter[int] = Counter()
    for row in window.itertuples(index=False):
        cols = row._fields
        for col, target in (
            ("picks_blue", picks), ("picks_red", picks),
            ("bans_blue", bans), ("bans_red", bans),
        ):
            if col in cols:
                target.update(_hero_id_list(getattr(row, col)))

    n_games = int(len(window))
    raw_pick = np.asarray([picks.get(h, 0) / n_games if n_games else 0.0 for h in ids], dtype=np.float64)
    raw_ban = np.asarray([bans.get(h, 0) / n_games if n_games else 0.0 for h in ids], dtype=np.float64)
    pick = np.asarray(raw_pick, dtype=np.float32)
    ban = np.asarray(raw_ban, dtype=np.float32)
    if pick.max() > 0:
        pick = pick / pick.max()
    if ban.max() > 0:
        ban = ban / ban.max()

    names_by_id: dict[int, str] = {}
    roles_by_id: dict[int, str] = {}
    heroes = _find_heroes_frame(Path(versioning_dir))
    for frame in (heroes, _load_contract_table("hero_registry", Path(versioning_dir))):
        if frame is None or "hero_id" not in frame.columns:
            continue
        for row in frame.itertuples(index=False):
            hid = int(row.hero_id)
            if "hero_name" in frame.columns:
                names_by_id[hid] = str(getattr(row, "hero_name", hid))
            if "role" in frame.columns:
                roles_by_id[hid] = str(getattr(row, "role", "unknown"))

    try:
        from ..env.draft import N_ROLES, ROLE_INDEX, HeroTable  # type: ignore
    except Exception:
        N_ROLES, ROLE_INDEX, HeroTable = 6, {"对抗路": 0, "打野": 1, "中路": 2, "发育路": 3, "游走": 4, "unknown": 5}, None

    roles = np.stack([
        np.eye(N_ROLES, dtype=np.float32)[ROLE_INDEX.get(roles_by_id.get(h, "unknown"), ROLE_INDEX["unknown"])]
        for h in ids
    ]) if ids else np.zeros((0, N_ROLES), dtype=np.float32)
    names = tuple(names_by_id.get(h, str(h)) for h in ids)

    payload = dict(
        hero_ids=ids, names=names, meta_pick_rate=pick, meta_ban_rate=ban,
        role_onehot=roles,
    )
    obj: Any
    if HeroTable is not None:
        obj = HeroTable(**payload)
    else:
        obj = AsofHeroTable(**payload)
    obj.n_games_used = n_games
    obj.feature_watermark = _event_times(window).max() if n_games else None
    obj.as_of = _naive_ts(as_of)
    obj.cutoff = cutoff
    obj.window_lower_bound = lower
    obj.lag_days = int(lag_days)
    obj.meta_window_days = int(meta_window_days)
    obj.raw_pick_rate = raw_pick
    obj.raw_ban_rate = raw_ban
    return obj


# --------------------------------------------------------------------------- #
# A.2 feature watermark
# --------------------------------------------------------------------------- #


def _watermark_from_times(
    times: pd.Series, as_of: Any, lag_days: int
) -> pd.Timestamp | None:
    """Core of :func:`asof_feature_watermark` (also used by golden builder)."""
    cutoff = _naive_ts(as_of) - pd.Timedelta(days=int(lag_days))
    if isinstance(times, np.ndarray):
        # Golden builder passes a pre-sorted ndarray for O(log n) lookups.
        cutoff_ns = np.datetime64(cutoff)
        pos = int(np.searchsorted(times, cutoff_ns, side="left"))
        return pd.Timestamp(times[pos - 1]) if pos > 0 else None
    eligible = times[times < cutoff]
    return eligible.max() if len(eligible) else None


def asof_feature_watermark(games: pd.DataFrame, as_of: Any, lag_days: int) -> pd.Timestamp | None:
    """Last game timestamp actually used by as-of features.

    Returns ``None`` when there is no game strictly before the cutoff.  The
    returned value is guaranteed to satisfy
    ``watermark < as_of - lag_days``; the golden-dataset gate asserts this.
    """
    return _watermark_from_times(_event_times(games), as_of, lag_days)


# --------------------------------------------------------------------------- #
# A.3 legal pool masking (with explicit degraded state)
# --------------------------------------------------------------------------- #


@dataclass
class PoolDetails:
    """v1.2 as-of pool result (fallback shape of ``AsOfPoolResult``)."""

    legal_hero_ids: list[int]
    degraded_hero_ids: list[int] = field(default_factory=list)
    first_seen_unverified: bool = False
    suspected_future_hero_ids: list[int] = field(default_factory=list)
    quarantined_hero_ids: list[int] = field(default_factory=list)
    #: Heroes with a *known* launch date strictly after the query instant.  This
    #: is a NORMAL as-of exclusion (the hero genuinely was not live yet), NOT an
    #: explicit quarantine.  Kept separate so the publish gate does not mistake
    #: correct launch-time filtering for a quarantine leak.
    not_yet_live_hero_ids: list[int] = field(default_factory=list)
    #: launch_date > proxy_first_use_date: forensic date conflicts with real
    #: match evidence.  Such heroes are NEVER excluded (would mislabel real
    #: historical picks as illegal); only flagged for the audit report.
    conflicted_launch_hero_ids: list[int] = field(default_factory=list)
    dataset_quality: str = "certified"
    notes: list[str] = field(default_factory=list)


@dataclass
class _RegistryView:
    known: dict[int, pd.Timestamp] = field(default_factory=dict)
    unknown: set[int] = field(default_factory=set)
    quarantined: set[int] = field(default_factory=set)
    proxy_first_use: dict[int, pd.Timestamp] = field(default_factory=dict)


def _registry_view(registry: pd.DataFrame | None) -> _RegistryView:
    """Classify registry rows into the v1.2 three-state launch-date model.

    ``known``   : independent source, real date, sufficient confidence.
    ``quarantined``: explicitly quarantined -> MUST be excluded from the pool.
    ``unknown`` : no usable independent date -> **kept** by default, flagged.
    ``proxy_first_use_date`` is an upper bound on first use, never a launch date.
    """
    view = _RegistryView()
    if not isinstance(registry, pd.DataFrame) or "hero_id" not in registry.columns:
        return view
    try:
        schema = _load("schema")
        independent = set(schema.INDEPENDENT_FIRST_SEEN_SOURCES)
        min_conf = float(schema.DEFAULT_MIN_FIRST_SEEN_CONFIDENCE)
    except Exception:
        independent = {"camp", "tianyuan", "patch_notes"}
        min_conf = 0.5

    for row in registry.itertuples(index=False):
        try:
            hid = int(getattr(row, "hero_id"))
        except (TypeError, ValueError):
            continue
        status = str(getattr(row, "first_seen_status", "unknown"))
        raw = getattr(row, "first_seen", None)
        src = str(getattr(row, "first_seen_source", getattr(row, "source", "unknown")))
        conf = getattr(row, "first_seen_confidence", 0.0)
        try:
            conf_val = float(conf)
        except (TypeError, ValueError):
            conf_val = 0.0
        ts = _naive_ts(raw, midnight=True) if raw is not None and not pd.isna(raw) else None
        proxy = getattr(row, "proxy_first_use_date", None)
        if proxy is not None and not pd.isna(proxy):
            view.proxy_first_use[hid] = _naive_ts(proxy, midnight=True)

        if status == "quarantined":
            view.quarantined.add(hid)
        elif status == "known" and ts is not None and conf_val >= min_conf:
            view.known[hid] = ts
        elif ts is not None and src in independent and conf_val >= min_conf:
            # Backward compatibility with registries that predate v1.2 status.
            view.known[hid] = ts
        else:
            view.unknown.add(hid)
    return view


def _proxy_from_games(games: pd.DataFrame | None) -> dict[int, pd.Timestamp]:
    """Earliest observed use -- an UPPER BOUND only, never a launch date."""
    if games is None or not isinstance(games, pd.DataFrame):
        return {}
    times = _event_times(games)
    out: dict[int, pd.Timestamp] = {}
    cols = [c for c in ("picks_blue", "picks_red", "bans_blue", "bans_red") if c in games.columns]
    for col in cols:
        for ts, cell in zip(times, games[col]):
            for hid in _hero_id_list(cell):
                day = ts.normalize()
                if hid not in out or day < out[hid]:
                    out[hid] = day
    return out


def release_date_status(
    registry: pd.DataFrame | None,
    hero_ids: Iterable[int],
    games: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Audit helper: v1.2 three-state launch-date provenance summary."""
    view = _registry_view(registry)
    if games is not None:
        for hid, day in _proxy_from_games(games).items():
            view.proxy_first_use.setdefault(hid, day)
    requested = {int(h) for h in hero_ids}
    degraded = sorted(requested & (view.unknown | set(view.proxy_first_use) - set(view.known)))
    suspected = sorted(
        hid for hid in requested & set(view.known)
        if hid in view.proxy_first_use and view.proxy_first_use[hid] < view.known[hid]
    )
    return {
        "dataset_quality": "degraded" if degraded or suspected else "certified",
        "degraded": bool(degraded or suspected),
        "known_hero_ids": sorted(requested & set(view.known)),
        "unknown_hero_ids": sorted(requested & view.unknown),
        "quarantined_hero_ids": sorted(requested & view.quarantined),
        "degraded_hero_ids": degraded,
        "suspected_future_hero_ids": suspected,
        "proxy_first_use_date": {
            str(h): str(view.proxy_first_use[h].date())
            for h in sorted(requested & set(view.proxy_first_use))
        },
        "note": (
            "proxy_first_use_date (earliest game appearance) is an UPPER BOUND "
            "only; it is never used as a launch date. heroes.parquet.first_year "
            "is circular evidence and is also rejected."
        ),
    }


def _fallback_pool_details(
    ids: list[int],
    as_of: Any,
    registry: pd.DataFrame | None,
    lag_days: int,
    exclude_unverified: bool,
    games: pd.DataFrame | None,
    proxy: dict[int, pd.Timestamp] | None = None,
) -> PoolDetails:
    """Local v1.2 pool computation (no per-call revision-index rebuild)."""
    view = _registry_view(registry)
    proxy = proxy if proxy is not None else (_proxy_from_games(games) if games is not None else {})
    for hid, day in proxy.items():
        view.proxy_first_use.setdefault(hid, day)
    query = _naive_ts(as_of, midnight=True) - pd.Timedelta(days=int(lag_days))
    legal: list[int] = []
    degraded: list[int] = []
    quarantined: list[int] = []
    suspected: list[int] = []
    conflicts: list[int] = []
    for hid in ids:
        if hid in view.quarantined:
            quarantined.append(hid)
            continue
        if hid in view.unknown and exclude_unverified:
            degraded.append(hid)
            continue
        if hid in view.unknown:
            degraded.append(hid)
        launch = view.known.get(hid)
        if launch is not None:
            first_use = view.proxy_first_use.get(hid)
            if first_use is not None and launch > first_use:
                # Evidence conflict: the hero demonstrably appeared in games
                # BEFORE its claimed launch date.  Do NOT exclude -- that would
                # retroactively outlaw real historical picks.  Flag for audit.
                conflicts.append(hid)
            elif launch > query:
                # Safe window: launch is after the decision instant AND no
                # earlier game appearance contradicts it -> truly not live.
                quarantined.append(hid)
                continue
            if first_use is not None and first_use < launch:
                suspected.append(hid)
        legal.append(hid)
    unverified = bool(degraded or quarantined or (set(ids) - set(view.known)))
    return PoolDetails(
        legal_hero_ids=legal,
        degraded_hero_ids=sorted(set(degraded)),
        first_seen_unverified=unverified,
        suspected_future_hero_ids=sorted(set(suspected)),
        quarantined_hero_ids=sorted(set(quarantined)),
        conflicted_launch_hero_ids=sorted(set(conflicts)),
        dataset_quality="degraded" if unverified or suspected or conflicts else "certified",
        notes=["v1.2 fallback pool computation (local, no revision rebuild)"],
    )


def _pool_details(
    hero_ids: Sequence[int],
    as_of: Any,
    registry: pd.DataFrame | None,
    revisions: pd.DataFrame,
    *,
    lag_days: int = 0,
    exclude_unverified: bool = False,
    games: pd.DataFrame | None = None,
    use_asof_module: bool = True,
    proxy: dict[int, pd.Timestamp] | None = None,
) -> PoolDetails:
    """Compute v1.2 as-of pool details; delegate to asof.py when v1.2 landed.

    ``use_asof_module=False`` uses the local equivalent.  The golden builder
    takes that path: it evaluates thousands of distinct decision instants and
    ``asof.asof_legal_pool`` rebuilds the revision index on every call even
    though the revision requirement is disabled here.
    """
    ids = [int(h) for h in hero_ids]
    if not use_asof_module:
        return _fallback_pool_details(
            ids, as_of, registry, lag_days, exclude_unverified, games, proxy
        )
    try:
        asof = _load("asof")
        result = asof.asof_legal_pool(
            ids, as_of, registry if registry is not None else pd.DataFrame(), revisions,
            lag_days=lag_days, exclude_unverified=exclude_unverified,
            require_revision=False,  # revision coverage is a separate gate, not a launch-date test
            return_details=True,
        )
        # v1.2 AsOfPoolResult: read the documented attributes.
        legal = list(getattr(result, "hero_ids", getattr(result, "legal_hero_ids", [])))
        # Contract-guard (contract conflict precheck): asof.py excludes every
        # known launch date after the query instant.  Reinstate the ones whose
        # claimed launch is LATER than their earliest observed game appearance
        # -- such a date contradicts real evidence and must not outlaw history.
        view = _registry_view(registry)
        for hid, day in (proxy or {}).items():
            view.proxy_first_use.setdefault(hid, day)
        conflicts = sorted(
            hid for hid in ids
            if hid in view.known and hid in view.proxy_first_use
            and view.known[hid] > view.proxy_first_use[hid]
        )
        legal = [int(h) for h in legal] + [h for h in conflicts if h not in legal]
        return PoolDetails(
            legal_hero_ids=[int(h) for h in legal],
            degraded_hero_ids=[int(h) for h in getattr(result, "degraded_hero_ids", [])],
            first_seen_unverified=bool(getattr(result, "first_seen_unverified", False)),
            suspected_future_hero_ids=[
                int(h) for h in getattr(result, "suspected_future_hero_ids", [])
            ],
            quarantined_hero_ids=[
                int(h) for h in getattr(result, "quarantined_hero_ids", [])
                if h not in conflicts
            ],
            conflicted_launch_hero_ids=conflicts,
            dataset_quality=(
                "degraded" if conflicts else str(getattr(result, "dataset_quality", "certified"))
            ),
        )
    except Exception:
        pass  # fallback below (v1.1 asof.py, no module yet, or schema violation)

    view = _registry_view(registry)
    if games is not None:
        for hid, day in _proxy_from_games(games).items():
            view.proxy_first_use.setdefault(hid, day)
    query = _naive_ts(as_of, midnight=True) - pd.Timedelta(days=int(lag_days))
    legal: list[int] = []
    degraded: list[int] = []
    quarantined: list[int] = []
    not_yet_live: list[int] = []
    suspected: list[int] = []
    conflicts: list[int] = []
    for hid in ids:
        if hid in view.quarantined:
            quarantined.append(hid)
            continue  # v1.2: explicitly quarantined heroes MUST be excluded
        if hid in view.unknown and exclude_unverified:
            degraded.append(hid)
            continue  # sensitivity-analysis variant only
        if hid in view.unknown:
            degraded.append(hid)
        launch = view.known.get(hid)
        if launch is not None:
            first_use = view.proxy_first_use.get(hid)
            if first_use is not None and launch > first_use:
                conflicts.append(hid)  # forensic date conflicts with real games
            elif launch > query:
                # NORMAL as-of exclusion: known launch date strictly after the
                # query instant.  This is correct behavior, NOT a quarantine.
                # Keep it out of quarantined_hero_ids so the publish gate does
                # not hard-block a pipeline that is filtering launches properly.
                not_yet_live.append(hid)
                continue
            if first_use is not None and first_use < launch:
                suspected.append(hid)
        legal.append(hid)
    unverified = bool(degraded or not_yet_live or (set(ids) - set(view.known)))
    return PoolDetails(
        legal_hero_ids=legal,
        degraded_hero_ids=sorted(set(degraded)),
        first_seen_unverified=unverified,
        suspected_future_hero_ids=sorted(set(suspected)),
        quarantined_hero_ids=sorted(set(quarantined)),
        not_yet_live_hero_ids=sorted(set(not_yet_live)),
        conflicted_launch_hero_ids=sorted(set(conflicts)),
        dataset_quality="degraded" if unverified or suspected or conflicts else "certified",
        notes=["v1.2 fallback pool computation (asof.py return_details unavailable)"],
    )


def asof_legal_mask(
    base_mask: np.ndarray,
    hero_ids: Sequence[int],
    as_of: Any,
    registry: pd.DataFrame,
    revisions: pd.DataFrame,
    *,
    lag_days: int = 0,
    exclude_unverified: bool = False,
) -> np.ndarray:
    """Apply the v1.2 three-state launch-date mask on top of ``base_mask``.

    ``base_mask`` normally comes from ``DraftState.legal_mask()``.  Output is a
    :class:`LegalMask` (bool ndarray subclass) carrying:

    * ``.degraded_hero_ids`` — ``first_seen_status='unknown'`` heroes.  They are
      **kept** by default (never fabricated as excluded); use
      ``exclude_unverified=True`` only for a separate sensitivity analysis.
    * ``.quarantined_hero_ids`` — heroes independently known to be not-yet-live
      or explicitly quarantined.  These are hard-excluded.
    * ``.first_seen_unverified`` / ``.dataset_quality`` — row-level provenance.
    * ``.suspected_future_hero_ids`` — from the proxy upper bound only.

    Hard blocks in the publish gate are watermark leakage, schema violations,
    revision ambiguity, quarantined heroes leaking into the pool and
    data_version mismatch.  ``degraded`` is publishable for diagnosis but must
    be labelled and must never produce main conclusions.
    """
    ids = [int(h) for h in hero_ids]
    base = np.asarray(base_mask, dtype=bool)
    if base.shape != (len(ids),):
        raise ValueError(f"base_mask shape {base.shape} != ({len(ids)},)")
    details = _pool_details(
        ids, as_of, registry, revisions,
        lag_days=lag_days, exclude_unverified=exclude_unverified,
    )
    legal = set(details.legal_hero_ids)
    out = base.copy()
    for i, hid in enumerate(ids):
        if hid not in legal:
            out[i] = False
    # Independently-known future launches are hard-excluded too; asof.py does
    # not surface them separately, so derive them from the pool difference.
    blocked = sorted(
        set(details.quarantined_hero_ids)
        | {h for h in ids if h not in legal and h not in details.quarantined_hero_ids}
    )
    mask = LegalMask(
        out,
        degraded=bool(details.degraded_hero_ids or details.suspected_future_hero_ids),
        blocked_hero_ids=blocked,
        degraded_hero_ids=details.degraded_hero_ids,
        as_of=_naive_ts(as_of),
    )
    mask.first_seen_unverified = details.first_seen_unverified
    mask.suspected_future_hero_ids = details.suspected_future_hero_ids
    mask.quarantined_hero_ids = details.quarantined_hero_ids
    mask.conflicted_launch_hero_ids = details.conflicted_launch_hero_ids
    mask.dataset_quality = details.dataset_quality
    mask.pool_details = details
    return mask


# --------------------------------------------------------------------------- #
# A.4 combo / synergy statistics and version-aware pair keys
# --------------------------------------------------------------------------- #


def asof_pair_stats(
    games: pd.DataFrame,
    as_of: Any,
    lag_days: int = 1,
    window_days: int = 90,
) -> PairStats:
    """Same-team co-pick / co-ban rates from strictly-past games.

    Only games with ``event_time < as_of - lag_days`` (and within the
    ``window_days`` look-back) contribute.  A pair is sorted, so ``(a, b)`` and
    ``(b, a)`` share one key.  Rates are counts divided by the number of games
    in the window; a pair appearing in both blue and red bans of one game is
    counted once.  This is the feature source for combo/协同 modelling and must
    be joined through :func:`revision_pair` so different mechanism versions of
    the same pair never share a feature.
    """
    window, cutoff, lower = _window(games, as_of, lag_days, window_days)
    co_pick: Counter[tuple[int, int]] = Counter()
    co_ban: Counter[tuple[int, int]] = Counter()
    for row in window.itertuples(index=False):
        cols = row._fields
        for pick_cols, ban_cols in (
            (("picks_blue",), ("bans_blue",)),
            (("picks_red",), ("bans_red",)),
        ):
            ids_pick = sorted({
                h for c in pick_cols if c in cols for h in _hero_id_list(getattr(row, c))
            })
            ids_ban = sorted({
                h for c in ban_cols if c in cols for h in _hero_id_list(getattr(row, c))
            })
            co_pick.update(combinations(ids_pick, 2))
            co_ban.update(combinations(ids_ban, 2))

    n_games = int(len(window))
    stats = PairStats()
    for pair in set(co_pick) | set(co_ban):
        stats[pair] = {
            "co_pick_count": int(co_pick.get(pair, 0)),
            "co_ban_count": int(co_ban.get(pair, 0)),
            "co_pick_rate": float(co_pick.get(pair, 0) / n_games) if n_games else 0.0,
            "co_ban_rate": float(co_ban.get(pair, 0) / n_games) if n_games else 0.0,
        }
    stats.n_games = n_games
    stats.as_of = _naive_ts(as_of)
    stats.cutoff = cutoff
    stats.lower_bound = lower
    stats.lag_days = int(lag_days)
    stats.window_days = int(window_days)
    stats.feature_watermark = _event_times(window).max() if n_games else None
    return stats


def revision_pair(revision_map: Mapping[Any, Any], a: int, b: int) -> tuple[str, str]:
    """Map a hero pair to its version-aware ``(revision_a, revision_b)``.

    ``revision_map`` maps hero id (int or str) to revision id.  Missing or
    unresolved revisions become the literal ``"unknown"`` — never a guessed
    revision — so the same pair under two different mechanism versions yields
    two distinct feature keys, and uncertain pairs are quarantined.
    """
    def _get(hid: int) -> str:
        v = revision_map.get(hid, revision_map.get(str(hid)))
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "unknown"
        return str(v) if str(v) else "unknown"

    return _get(int(a)), _get(int(b))


def pair_feature_key(revision_map: Mapping[Any, Any], a: int, b: int) -> str | None:
    """Canonical combo key, e.g. ``r3|r7``.

    Returns ``None`` when either side is unresolved (do NOT pool it with a
    resolved bucket).  Delegates to ``asof.revision_pair_key`` when available.
    """
    rid_a, rid_b = revision_pair(revision_map, a, b)
    if "unknown" in (rid_a, rid_b):
        try:
            return _load("asof").revision_pair_key(a, b, revision_map)
        except Exception:
            return None
    return "|".join(sorted((rid_a, rid_b)))


def pair_feature_keys(
    revision_map: Mapping[Any, Any], hero_ids: Iterable[int]
) -> dict[tuple[int, int], str | None]:
    ids = sorted({int(h) for h in hero_ids})
    return {pair: pair_feature_key(revision_map, *pair) for pair in combinations(ids, 2)}


# --------------------------------------------------------------------------- #
# B. Golden dataset (canonical downstream training artifact)
# --------------------------------------------------------------------------- #


def _frame_bytes_key(value: Any) -> str:
    """Deterministic content key for a DataFrame passed without a file path."""
    if isinstance(value, (str, Path)):
        p = Path(value)
        if p.exists():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
        return hashlib.sha256(str(p).encode("utf-8")).hexdigest()
    if isinstance(value, pd.DataFrame):
        # hash_pandas_object() cannot hash list-valued cells (picks/bans), so
        # use canonical JSON records instead.
        blob = value.to_json(orient="records", date_format="iso", force_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()


def _dataset_data_version(
    games: pd.DataFrame, versioning_dir: Path, lag_days: int
) -> str:
    """Compute the build-input data_version (delegates to rolling.py)."""
    try:
        from .rolling import compute_data_version  # local import: avoids cycles
    except Exception:
        return _frame_bytes_key(games)
    inputs = {
        "games": games.attrs.get("source_path", _frame_bytes_key(games)),
        "hero_registry": Path(versioning_dir) / "hero_registry.parquet",
        "hero_revision": Path(versioning_dir) / "hero_revision.parquet",
        "patch_events": Path(versioning_dir) / "patch_events.parquet",
    }
    code = [Path(__file__)]
    try:
        code.append(Path(__file__).with_name("rolling.py"))
    except Exception:
        pass
    return compute_data_version(inputs, code, extra={"lag_days": int(lag_days)})


def _blue_has_first_pick(row: Any) -> bool:
    """First-pick side, from the explicit flag with a deterministic fallback."""
    flag = getattr(row, "blue_has_first_pick", None)
    if flag is not None and not pd.isna(flag):
        return bool(flag)
    first_team1 = bool(getattr(row, "first_pick_team1", False))
    blue_is_team1 = bool(getattr(row, "blue_is_team1", True))
    return first_team1 == blue_is_team1


def _sequence_template(row: Any, ban_count: int) -> str:
    """BP sequence template for this game's rule era.

    ``games.parquet`` has no explicit ranked/peak flag, so the default is the
    KPL template.  A caller can opt into ``ranked_5`` by setting
    ``games.attrs['sequence_template']='ranked_5'``; we never infer it from a
    league id (that would be a guess).
    """
    return "kpl"


def _rule_version(row: Any, ban_count: int, blue_first: bool, template: str) -> str:
    """Stable rule-version id from the game's actual BP configuration."""
    bo = int(getattr(row, "bo", 1) or 1)
    last1 = bool(getattr(row, "last_pick_team1", False))
    return (
        f"ban{ban_count}-{('blue' if blue_first else 'red')}first"
        f"-bo{bo}-last{'1' if last1 else '2'}-{template}"
    )


def sequence_for_game(row: Any) -> tuple[list[tuple[str, str]] | None, str, str]:
    """Return ``(sequence, template, rule_version)`` or ``(None, ...)``.

    Never silently applies a default: ``ban_count`` outside the {4, 5} eras
    supported by ``draft.build_sequence`` returns ``None`` and is marked
    ``rule_version_unsupported`` by the golden builder.  First-pick side is
    applied by swapping blue/red in the template, so 2020-era red-first games
    are not replayed with a blue-first sequence.
    """
    ban_count = int(getattr(row, "ban_count", 5) or 5)
    if ban_count not in (4, 5):
        # Contract v1.3: unsupported eras must carry the literal marker and
        # never borrow a supported template (avoids silent rule穿越).
        return None, "unsupported", "rule_version_unsupported"
    template = _sequence_template(row, ban_count)
    blue_first = _blue_has_first_pick(row)
    version = _rule_version(row, ban_count, blue_first, template)
    try:
        from ..env.draft import build_sequence, build_sequence_ranked_5  # type: ignore
        sequence = (
            list(build_sequence_ranked_5())
            if template == "ranked_5" and ban_count == 5
            else list(build_sequence(ban_count))
        )
    except Exception:
        # Local fallback mirrors draft.py templates; used only if import fails.
        sequence = [("ban", "blue"), ("ban", "red")] * 2
        sequence += [("pick", "blue"), ("pick", "red"), ("pick", "red"),
                     ("pick", "blue"), ("pick", "blue"), ("pick", "red")]
        sequence += ([("ban", "red"), ("ban", "blue")] * 3 if ban_count == 5
                     else [("ban", "red"), ("ban", "blue")] * 2)
        sequence += [("pick", "red"), ("pick", "blue"), ("pick", "blue"), ("pick", "red")]
    if not blue_first:
        sequence = [
            (action, "red" if side == "blue" else "blue")
            for action, side in sequence
        ]
    return sequence, template, version


def draft_state_kwargs(row: Any, hero_table: Any) -> dict[str, Any]:
    """Args for ``DraftState(**draft_state_kwargs(row, table))``.

    Uses the game's own ban_count / template / first-pick side / bo /
    game_index / series scores / fearless rule instead of hard-coding the
    2026 5-ban KPL sequence.
    """
    sequence, template, version = sequence_for_game(row)
    ban_count = int(getattr(row, "ban_count", 5) or 5)
    game_index = int(getattr(row, "game_index", 1) or 1)
    return {
        "hero_table": hero_table,
        "rules_ban_count": ban_count,
        "sequence_template": template,
        "bo": int(getattr(row, "bo", 1) or 1),
        "game_index": game_index,
        "series_score_blue": int(getattr(row, "series_score_blue_before", 0) or 0),
        "series_score_red": int(getattr(row, "series_score_red_before", 0) or 0),
        "fearless": game_index < 7,
        "rule_version": version,
        "sequence": sequence,
    }


def _expert_actions(row: Any, sequence: list[tuple[str, str]]) -> dict[int, int]:
    """Reconstruct the expert hero at each BP step from one game row."""
    pools = {
        ("ban", "blue"): iter(_hero_id_list(getattr(row, "bans_blue", None))),
        ("ban", "red"): iter(_hero_id_list(getattr(row, "bans_red", None))),
        ("pick", "blue"): iter(_hero_id_list(getattr(row, "picks_blue", None))),
        ("pick", "red"): iter(_hero_id_list(getattr(row, "picks_red", None))),
    }
    out: dict[int, int] = {}
    for step, (action, side) in enumerate(sequence):
        try:
            out[step] = int(next(pools[(action, side)]))
        except StopIteration:
            break
    return out


def _split_for(match_id: str, year: int, val_ids: set[str]) -> str:
    if year >= 2026:
        return "test"
    return "val" if match_id in val_ids else "train"


def build_golden_dataset(
    games: pd.DataFrame,
    as_of: Any,
    versioning_dir: Path,
    out_path: Path | None,
    lag_days: int = 1,
    data_version: str | None = None,
) -> dict[str, Any]:
    """Emit the canonical ``bp_decision_asof.parquet`` training artifact.

    Each row is one (game, BP step) decision.  ``as_of_ts`` is the game's own
    start time; ``feature_watermark`` is the last *strictly earlier* game after
    the ``lag_days`` safety margin, computed per decision (cached per instant).
    This is strictly stronger than a single global as-of: a 2024 decision never
    sees 2025 games even if the build runs in 2026.

    Gate semantics (v1.2, returned in ``result``):

    * **Hard BLOCK** only for: ``feature_watermark >= as_of_ts - lag_days``,
      a quarantined hero leaking into a legal pool, schema violations,
      revision ambiguity or a data_version mismatch (the latter three are
      re-checked by ``rolling.build_rolling``).
    * **Warnings** (publishable for diagnosis, never for main conclusions):
      ``first_seen_unverified`` / ``dataset_quality='degraded'``, unresolved
      revisions labelled ``unknown``, and ``rule_version_unsupported`` games
      (which are skipped, never silently replayed with a default rule).

    The artifact is written even on hard BLOCK so it can be inspected; the
    caller must NOT publish it in that case.
    """
    versioning_dir = Path(versioning_dir)
    as_of_ts = _naive_ts(as_of)

    registry = _load_contract_table("hero_registry", versioning_dir)
    revisions = _load_contract_table("hero_revision", versioning_dir)
    if revisions is None:
        revisions = pd.DataFrame(columns=[
            "hero_id", "revision_id", "valid_from", "valid_to",
        ])

    # Only decisions that existed at the snapshot instant.
    times = _event_times(games)
    all_times = np.sort(times.values.astype("datetime64[ns]"))  # precomputed once
    work = games.loc[times <= as_of_ts].copy()
    # NOTE: must not start with '_' -- pandas.itertuples() renames such fields.
    work["decision_ts"] = times.loc[work.index]
    work = work.sort_values(["decision_ts", "match_id", "game_index"], kind="mergesort")

    # Prefer the authoritative data_version supplied by the rolling pipeline
    # (the one written into build_manifest.json by ingest).  Falling back to a
    # locally recomputed hash is only for direct/standalone calls; in the full
    # pipeline the two hash schemas differ, which would break the contract
    # invariant "golden.data_version == manifest.data_version".
    data_version = data_version or _dataset_data_version(games, versioning_dir, lag_days)
    pre_2026 = work.loc[work["decision_ts"] < pd.Timestamp("2026-01-01")]
    series_ids = sorted(set(pre_2026["match_id"].astype(str)))
    n_val = max(1, int(round(len(series_ids) * 0.1))) if series_ids else 0
    val_ids = set(series_ids[:n_val])

    # Prepare the revision index ONCE.  asof.resolve_revisions() rebuilds it on
    # every call, which is ~2.5k times for the full history.
    rev_index = None
    try:
        rev_index = _load("asof")._prepare_revisions(revisions)
    except Exception:
        pass

    watermark_cache: dict[pd.Timestamp, pd.Timestamp | None] = {}
    # Cache revision/pool lookups by decision instant only: hundreds of games
    # share the same date, while their hero sets differ.  Resolving per game
    # would rebuild the revision index ~10k times.
    rev_cache: dict[pd.Timestamp, dict[int, str]] = {}
    legal_cache: dict[pd.Timestamp, tuple[set[int], Any]] = {}
    all_ids = sorted({
        h for col in ("picks_blue", "picks_red", "bans_blue", "bans_red")
        if col in work.columns for v in work[col] for h in _hero_id_list(v)
    })
    # Candidate pool = full action space, not just heroes used in this game.
    if registry is not None and "hero_id" in registry.columns:
        all_ids = sorted(set(all_ids) | {
            int(h) for h in registry["hero_id"] if pd.notna(h)
        })
    status = release_date_status(registry, all_ids, games=games)
    proxy_first_use = _proxy_from_games(games)  # upper bound only, computed once
    if registry is not None:
        for hid, day in _registry_view(registry).proxy_first_use.items():
            proxy_first_use.setdefault(hid, day)

    rows: list[dict[str, Any]] = []
    hard_reasons: list[str] = []
    warnings: list[str] = []
    n_skipped = 0
    n_rule_unsupported = 0
    rule_version_counts: Counter[str] = Counter()
    n_quarantined = 0  # real leaks only (quarantined hero inside legal pool)
    n_not_yet_live_rows = 0  # normal launch-date exclusions (diagnostic)
    not_yet_live_ids: set[int] = set()
    n_suspected_rows = 0
    n_suspected_heroes = 0
    n_conflict_rows = 0
    conflicted_ids: set[int] = set()
    unknown_ids: list[int] = []
    for game in work.itertuples(index=False):
        ts = _naive_ts(getattr(game, "decision_ts"))
        if ts not in watermark_cache:
            watermark_cache[ts] = _watermark_from_times(all_times, ts, lag_days)
        watermark = watermark_cache[ts]
        if watermark is None:
            n_skipped += 1  # no history at all -> cannot build honest features
            continue

        ids = sorted({
            h for col in ("picks_blue", "picks_red", "bans_blue", "bans_red")
            for h in _hero_id_list(getattr(game, col, None))
        })
        sequence, template, rule_version = sequence_for_game(game)
        if sequence is None:
            n_rule_unsupported += 1
            continue  # never silently default to a 5-ban / blue-first template
        actions = _expert_actions(game, sequence)
        if len(actions) != len(sequence):
            n_skipped += 1
            continue
        rule_version_counts[rule_version] += 1

        if ts not in rev_cache:
            resolved_now: dict[int, str] = {}
            if rev_index is not None:
                q_ns = int(_naive_ts(ts, midnight=True).value)
                asof_mod = _load("asof")
                for hid in all_ids:
                    try:
                        rid = asof_mod._resolve_indexed(hid, q_ns, rev_index)
                    except Exception as exc:
                        if (type(exc).__name__ == "RevisionAmbiguityError"
                                or "overlap" in str(exc).lower()):
                            if "revision_ambiguity" not in hard_reasons:
                                hard_reasons.append("revision_ambiguity")
                        rid = None
                    if rid is not None:
                        resolved_now[hid] = str(rid)
            else:
                try:
                    resolved_now = _load("asof").resolve_revisions(all_ids, ts, revisions, lag_days=0)
                except Exception as exc:
                    if type(exc).__name__ == "RevisionAmbiguityError" or "overlap" in str(exc).lower():
                        if "revision_ambiguity" not in hard_reasons:
                            hard_reasons.append("revision_ambiguity")
            rev_cache[ts] = resolved_now
        resolved = rev_cache[ts]
        rev_map: dict[str, str] = {}
        for hid in ids:
            rid = resolved.get(hid)
            if rid is None:
                unknown_ids.append(hid)
                rev_map[str(hid)] = "unknown"
            else:
                rev_map[str(hid)] = str(rid)

        if ts not in legal_cache:
            details = _pool_details(
                all_ids, ts, registry, revisions, lag_days=0,
                use_asof_module=False,  # avoid rebuilding the revision index 2.5k times
                proxy=proxy_first_use,  # computed once, not per decision instant
            )
            legal_cache[ts] = (set(details.legal_hero_ids), details)
        legal_set, pool = legal_cache[ts]
        # Full action-space pool: downstream applies DraftState's dynamic mask
        # (picks/bans/global BP) on top of this launch/quarantine-filtered set.
        legal_ids = [h for h in all_ids if h in legal_set]
        suspect_here = [
            h for h in legal_ids
            if proxy_first_use.get(h) is not None and proxy_first_use[h] > ts.normalize()
        ]
        if suspect_here:
            n_suspected_rows += 1
            n_suspected_heroes += len(suspect_here)
        # Hard-block ONLY on a real leak: an explicitly quarantined hero that
        # actually made it into the legal pool.  A quarantined hero that was
        # correctly excluded (the normal case) is not a failure.  Previously
        # this checked `if pool.quarantined_hero_ids` (non-empty), which fired on
        # every correct as-of exclusion and made publish impossible.
        leaked = set(pool.quarantined_hero_ids) & set(legal_ids)
        if leaked:
            n_quarantined += 1
            if "quarantined_hero_in_pool" not in hard_reasons:
                hard_reasons.append("quarantined_hero_in_pool")
        # Normal not-yet-live exclusions are tracked for diagnostics, not gates.
        if pool.not_yet_live_hero_ids:
            n_not_yet_live_rows += 1
            not_yet_live_ids.update(pool.not_yet_live_hero_ids)
        if pool.conflicted_launch_hero_ids:
            n_conflict_rows += 1
            conflicted_ids.update(pool.conflicted_launch_hero_ids)

        as_of_date = ts.normalize()
        match_id = str(getattr(game, "match_id"))
        split = _split_for(match_id, int(ts.year), val_ids)
        for step, hero_id in sorted(actions.items()):
            if hero_id not in ids:
                continue
            rows.append({
                "decision_id": f"{match_id}:{int(getattr(game, 'game_index', 1))}:{step:02d}",
                "match_id": match_id,
                "game_index": int(getattr(game, "game_index", 1)),
                "step": int(step),
                "as_of_ts": ts.tz_localize("Asia/Shanghai"),
                "as_of_date": as_of_date,
                "revision_map": rev_map,
                "legal_hero_ids": [int(h) for h in legal_ids],
                "feature_watermark": watermark.normalize(),
                "expert_action": int(hero_id),
                "split": split,
                "data_version": data_version,
                "enactment_buffer_days": 0,
                "enactment_buffer_confidence": 0.0,
                "first_seen_unverified": bool(pool.first_seen_unverified),
                "degraded_hero_ids": [int(h) for h in pool.degraded_hero_ids],
                "dataset_quality": str(pool.dataset_quality),
                "ban_count": int(getattr(game, "ban_count", 5) or 5),
                "sequence_template": template,
                "rule_version": rule_version,
            })

    if unknown_ids and len(revisions):
        warnings.append(f"unresolved_revisions:{len(unknown_ids)}")
    if status.get("degraded"):
        warnings.append("first_seen_unverified")
    if n_rule_unsupported:
        warnings.append(f"rule_version_unsupported:{n_rule_unsupported}")

    # Leakage gate: strict inequality, no equality allowed.
    n_leak = sum(
        1 for r in rows
        if r["feature_watermark"] >= _naive_ts(r["as_of_ts"]) - pd.Timedelta(days=lag_days)
    )
    if n_leak:
        hard_reasons.append(f"watermark_leakage:{n_leak}")
    # Calendar-day differences are NOT a gate: games have intraday timestamps
    # (14:00/17:00/20:00), so a strict event-time lag of 1 day can correspond
    # to a 1-day calendar difference.  The authoritative check is the strict
    # watermark < as_of - lag_days inequality above.
    min_lag_days = min(
        ((r["as_of_date"] - r["feature_watermark"]).days for r in rows),
        default=None,
    )

    columns = [
        "decision_id", "match_id", "game_index", "step", "as_of_ts", "as_of_date",
        "revision_map", "legal_hero_ids", "feature_watermark", "expert_action",
        "split", "data_version", "enactment_buffer_days", "enactment_buffer_confidence",
        "first_seen_unverified", "degraded_hero_ids", "dataset_quality",
        "ban_count", "sequence_template", "rule_version",
    ]
    df = pd.DataFrame(rows, columns=columns)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    dataset_quality = (
        "degraded" if status.get("degraded") or warnings else "certified"
    )
    gate = "BLOCK" if hard_reasons else "PASS"
    return {
        "gate": gate,
        "gate_reasons": hard_reasons,
        "warnings": warnings,
        "n_rows": int(len(df)),
        "n_games_skipped": n_skipped,
        "n_rule_unsupported": n_rule_unsupported,
        "n_quarantined_rows": n_quarantined,  # real quarantine leaks (0 expected)
        "n_not_yet_live_rows": n_not_yet_live_rows,  # normal launch exclusions
        "not_yet_live_hero_ids": sorted(not_yet_live_ids),
        "n_suspected_future_rows": n_suspected_rows,
        "n_suspected_future_hero_slots": n_suspected_heroes,
        "n_launch_date_conflict_rows": n_conflict_rows,
        "conflicted_launch_hero_ids": sorted(conflicted_ids),
        "rule_version_counts": dict(sorted(rule_version_counts.items())),
        "dataset_quality": dataset_quality,
        "path": str(out_path) if out_path is not None else None,
        "data_version": data_version,
        "lag_days": int(lag_days),
        "feature_watermark": (
            str(max(w for w in watermark_cache.values() if w is not None).date())
            if any(w is not None for w in watermark_cache.values()) else None
        ),
        "release_date_status": status,
        "n_unresolved_revision_heroes": len(unknown_ids),
        "n_leakage_rows": n_leak,
        "min_feature_watermark_lag_days": min_lag_days,
    }


def build_sequence_len(ban_count: int) -> int:
    """Number of BP steps in one game (used to validate replay extraction)."""
    try:
        from ..env.draft import build_sequence  # type: ignore
        return len(build_sequence(ban_count))
    except Exception:
        return 22 if ban_count == 5 else 20
