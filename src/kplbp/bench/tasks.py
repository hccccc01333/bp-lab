"""Decision-task construction for the unified KPL BP benchmark.

Design goals
------------
* **Strict time splits.**  Every offline game is assigned to ``train`` / ``val``
  / ``test`` / ``forward`` by its *date*, never by a random row shuffle.  The
  configured holdouts are ``test = 2026-10`` and ``forward = 2026-11``.
  The default corpus ends 2026-10-27; the forward split is populated by
  ``scripts/build_november_games.py`` from the real chronological BP archives
  (44 games), passed via ``--games-path data/processed/games_with_nov.parquet``.
* **As-of / leakage discipline.**  A snapshot dated ``d`` (91m 赛事 style)
  contains the results of games played on ``d``.  Per
  ``reports/research_conclusions_202611.md`` §1, an as-of feature must use a
  snapshot with lag >= 2 days.  :func:`lagged_snapshot_date` and
  :func:`load_meta_prior_asof` enforce this; :func:`validate_tasks` re-checks
  every produced task.
* **Reuse, not reimplementation.**  Draft legality comes from
  :class:`kplbp.env.draft.DraftState` (and ``BlindPickState`` for game 7), the
  hero action space from ``heroes.parquet`` via ``HeroTable``.

Offline labels
--------------
The historical archive stores *final sets* of picks/bans; the project's own
``build_sequence`` template fixes the slot order (confirmed by the user to be
correct for KPL BP).  The 2026-11 forward archive instead contains true
chronological ``bp_list`` records, which the converter feeds in as ordered
per-side lists; TaskBuilder's queue-front pop then reproduces the real
coach actions verbatim.  All algorithms see the same labels within each split.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd

from kplbp.env.blind import BlindPickState
from kplbp.env.draft import (
    N_HERO_FEATURES,
    ROLE_NAMES,
    DraftObservation,
    DraftState,
    HeroTable,
    build_sequence,
)
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, PROCESSED_DIR

Split = Literal["train", "val", "test", "forward"]
InfoMode = Literal["full", "opponent_picks_hidden", "blind"]
Horizon = Literal["single_hand", "full_series"]

#: Snapshot lag required by reports/research_conclusions_202611.md §1.
SNAPSHOT_LAG_DAYS = 2

#: (inclusive start, exclusive end). ``None`` means open-ended.
DEFAULT_SPLIT_WINDOWS: dict[str, tuple[str | None, str | None]] = {
    "train": (None, "2026-09-01"),
    "val": ("2026-09-01", "2026-10-01"),
    "test": ("2026-10-01", "2026-11-01"),
    "forward": ("2026-11-01", None),
}

_OPPONENT_FEATURE_COLS = (2, 4, 6)  # opp_pick, opp_ban, opp_used in DraftObservation
_OPPONENT_GLOBAL_COLS = (14,)  # opp_picks_frac


# ---------------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """The condition under which a set of decisions is benchmarked."""

    name: str
    bo: int = 5  # 3 / 5 / 7; 0 = any
    ban_count: int = 5  # 4 / 5; 0 = any
    global_bp: bool = True
    blind_game7: bool = True
    info_mode: InfoMode = "full"
    horizon: Horizon = "single_hand"
    split: Split = "test"
    #: Optional explicit (inclusive start, exclusive end) override of the
    #: named split window.  Used by LOTO / forward-chain robustness runs
    #: where the evaluation window is defined by a fold, not a calendar atom.
    window: tuple[str | None, str | None] | None = None
    #: Provenance of per-hand order.  ``reconstructed_from_sets`` is the legacy
    #: KPL set-archive path; ``true_bp_list_forward`` marks the 2026-11 archive
    #: whose converter preserved chronological bp_list order in per-side lists.
    order_source: str = "reconstructed_from_sets"
    as_of_date: str = "2026-10-31"
    sample_limit: int | None = None
    #: Cap the number of games before task construction so full-series
    #: rollouts keep every hand of each included game.
    max_games: int | None = None
    seed: int = 42
    snapshot_lag_days: int = SNAPSHOT_LAG_DAYS
    recent_window_days: int = 60

    def __post_init__(self) -> None:
        if self.bo not in (0, 3, 5, 7):
            raise ValueError(f"bo must be 0/3/5/7, got {self.bo}")
        if self.ban_count not in (0, 4, 5):
            raise ValueError(f"ban_count must be 0/4/5, got {self.ban_count}")
        if self.info_mode not in ("full", "opponent_picks_hidden", "blind"):
            raise ValueError(f"unsupported info_mode: {self.info_mode}")
        if self.horizon not in ("single_hand", "full_series"):
            raise ValueError(f"unsupported horizon: {self.horizon}")
        if self.split not in DEFAULT_SPLIT_WINDOWS:
            raise ValueError(f"unsupported split: {self.split}")
        if self.snapshot_lag_days < SNAPSHOT_LAG_DAYS:
            raise ValueError(
                "snapshot_lag_days must be >= 2 (91m snapshot leakage, "
                "reports/research_conclusions_202611.md §1)"
            )


@dataclass
class DecisionTask:
    """One legal-action decision: state, mask, coach label, provenance."""

    spec: TaskSpec
    decision_id: str
    series_id: str
    league_id: str
    side: str
    phase: str  # "ban" | "pick"
    game_index: int
    hand_index: int
    bo: int
    ban_count: int
    as_of_date: str
    snapshot_date: str
    expert_hero_id: int
    expert_index: int
    legal_mask: np.ndarray
    state: DraftState | BlindPickState
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_actions(self) -> int:
        return int(self.legal_mask.sum())

    def observation(self) -> DraftObservation:
        """Observation under the task's information mode.

        The legal mask is *always* the true one: hiding information changes
        what the algorithm sees, not the rules of the draft.
        """
        obs = self.state.observe()
        if self.spec.info_mode == "full" or isinstance(self.state, BlindPickState):
            # BlindPickState.observe() already hides the opponent's picks.
            return obs
        feats = obs.hero_features.copy()
        for col in _OPPONENT_FEATURE_COLS:
            feats[:, col] = 0.0
        gf = obs.global_features.copy()
        for col in _OPPONENT_GLOBAL_COLS:
            if col < len(gf):
                gf[col] = 0.0
        return DraftObservation(
            hero_features=feats,
            global_features=gf,
            mask=obs.mask.copy(),
            action_type=obs.action_type,
            side=obs.side,
            action_index=obs.action_index,
        )


@dataclass
class BuildResult:
    """Tasks plus the bookkeeping needed by the manifest."""

    spec: TaskSpec
    tasks: list[DecisionTask]
    warnings: list[str] = field(default_factory=list)
    n_games_considered: int = 0
    n_games_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    data_cutoff: str = ""
    table: Any | None = None
    hero_ids: tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# as-of helpers
# ---------------------------------------------------------------------------


def lagged_snapshot_date(as_of_date: str | pd.Timestamp, lag_days: int = SNAPSHOT_LAG_DAYS) -> str:
    """Return the latest permissible snapshot date for an as-of decision."""
    if lag_days < SNAPSHOT_LAG_DAYS:
        raise ValueError(f"lag must be >= {SNAPSHOT_LAG_DAYS} days")
    d = pd.Timestamp(str(as_of_date)[:10]).normalize() - pd.Timedelta(days=int(lag_days))
    return d.strftime("%Y-%m-%d")


@lru_cache(maxsize=8)
def _load_91m_meta(path_str: str) -> tuple[tuple[str, ...], tuple[int, ...], np.ndarray]:
    """Load ``data/processed/91m/meta_prior.npz`` (read-only, cached)."""
    state = np.load(path_str, allow_pickle=False)
    dates = tuple(str(x)[:10] for x in state["dates"])
    ids = tuple(int(x) for x in state["hero_ids"])
    return dates, ids, np.asarray(state["prior"], dtype=np.float64)


def meta_prior_vector(
    hero_ids: Sequence[int], as_of_date: str, *, lag_days: int = SNAPSHOT_LAG_DAYS,
    path: str | Path | None = None,
) -> tuple[np.ndarray, str]:
    """91m meta-prior vector aligned to ``hero_ids``, strictly lagged.

    The returned snapshot date is guaranteed to satisfy
    ``snapshot_date <= as_of_date - lag_days``.  A missing hero gets 0.
    """
    p = Path(path) if path is not None else PROCESSED_DIR / "91m" / "meta_prior.npz"
    if not p.exists():
        return np.zeros(len(hero_ids), dtype=np.float64), lagged_snapshot_date(as_of_date, lag_days)
    dates, ids, matrix = _load_91m_meta(str(p))
    cutoff = lagged_snapshot_date(as_of_date, lag_days)
    # searchsorted is on sorted date strings; fall back to the first snapshot
    # if the decision predates the archive.
    idx = int(np.searchsorted(np.asarray(dates), cutoff, side="right")) - 1
    if idx < 0:
        return np.zeros(len(hero_ids), dtype=np.float64), dates[0] if dates else cutoff
    vec = np.zeros(len(hero_ids), dtype=np.float64)
    pos = {int(h): i for i, h in enumerate(ids)}
    row = matrix[idx]
    for i, hid in enumerate(hero_ids):
        j = pos.get(int(hid))
        if j is not None:
            vec[i] = float(row[j])
    return vec, dates[idx]


def validate_tasks(tasks: Iterable[DecisionTask], lag_days: int = SNAPSHOT_LAG_DAYS) -> list[str]:
    """Check as-of discipline and legal-action integrity; return violations."""
    problems: list[str] = []
    for t in tasks:
        as_of = pd.Timestamp(t.as_of_date[:10])
        snap = pd.Timestamp(t.snapshot_date[:10])
        if (as_of - snap).days < lag_days:
            problems.append(f"{t.decision_id}: snapshot lag < {lag_days}d")
        if t.expert_index < 0 or t.expert_index >= len(t.legal_mask):
            problems.append(f"{t.decision_id}: expert index out of range")
        elif not bool(t.legal_mask[t.expert_index]):
            problems.append(f"{t.decision_id}: expert action is illegal")
        if t.n_actions < 2:
            problems.append(f"{t.decision_id}: fewer than 2 legal actions")
    return problems


# ---------------------------------------------------------------------------
# offline builder
# ---------------------------------------------------------------------------


def _hero_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


def _in_window(date_str: str, window: tuple[str | None, str | None]) -> bool:
    lo, hi = window
    if lo is not None and date_str[:10] < lo:
        return False
    if hi is not None and date_str[:10] >= hi:
        return False
    return True


class TaskBuilder:
    """Build decision tasks from the processed offline corpus."""

    def __init__(
        self,
        games_path: str | Path | None = None,
        heroes_path: str | Path | None = None,
    ) -> None:
        self.games_path = Path(games_path) if games_path else GAMES_PARQUET
        self.heroes_path = Path(heroes_path) if heroes_path else HEROES_PARQUET
        self.games = pd.read_parquet(self.games_path)
        self.heroes = pd.read_parquet(self.heroes_path)
        # NB: itertuples() renames columns starting with "_", so use a plain name.
        self.games["date_str"] = pd.to_datetime(self.games["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        self.games = self.games.dropna(subset=["date_str"])
        self.hero_ids: tuple[int, ...] = tuple(int(h) for h in sorted(self.heroes["hero_id"]))
        self._pos = {int(h): i for i, h in enumerate(self.hero_ids)}
        self.table = HeroTable.from_frame(self.heroes, self.hero_ids)
        self.data_cutoff = str(self.games["date_str"].max())

    # -- date-indexed frequency tables (used by the recent-window algorithm) --
    def frequency_cube(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Cumulative per-day pick/ban counts; shape (n_days+1, n_heroes).

        Dates are sorted explicitly so :meth:`AlgorithmContext.window_counts`
        can use a strict half-open search even if a caller reorders game rows.
        """
        dates = sorted(str(d)[:10] for d in self.games["date_str"].unique())
        dpos = {d: i + 1 for i, d in enumerate(dates)}
        cubes = [np.zeros((len(dates) + 1, len(self.hero_ids)), dtype=np.float64) for _ in range(2)]
        # ~10k rows x 4 columns; a plain loop is fast enough and easy to audit.
        for col, cube_idx in (("picks_blue", 0), ("picks_red", 0), ("bans_blue", 1), ("bans_red", 1)):
            for d, value in zip(self.games["date_str"], self.games[col]):
                di = dpos.get(str(d)[:10])
                if di is None:
                    continue
                for hid in _hero_list(value):
                    j = self._pos.get(int(hid))
                    if j is not None:
                        cubes[cube_idx][di, j] += 1.0
        cubes[0] = np.cumsum(cubes[0], axis=0)
        cubes[1] = np.cumsum(cubes[1], axis=0)
        return cubes[0], cubes[1], dates

    # -- main entry point ----------------------------------------------------
    def build(self, spec: TaskSpec) -> BuildResult:
        window = spec.window if spec.window is not None else DEFAULT_SPLIT_WINDOWS[spec.split]
        df = self.games[self.games["date_str"].map(lambda d: _in_window(d, window))].copy()
        if spec.bo:
            df = df[df["bo"] == spec.bo]
        if spec.ban_count:
            df = df[df["ban_count"] == spec.ban_count]
        df = df.sort_values(["date_str", "match_id", "game_no", "game_index"], kind="stable")
        if spec.max_games is not None and spec.max_games > 0:
            keep = set(df["match_id"].drop_duplicates().head(spec.max_games))
            df = df[df["match_id"].isin(keep)]

        result = BuildResult(
            spec=spec, tasks=[], n_games_considered=len(df), data_cutoff=self.data_cutoff,
            table=self.table, hero_ids=self.hero_ids,
        )
        if df.empty:
            result.warnings.append(
                f"split={spec.split} bo={spec.bo} ban_count={spec.ban_count} has no games in "
                f"{self.games_path.name} (cutoff {self.data_cutoff}); use --synthetic for a pipeline check."
            )
            return result

        rng = np.random.default_rng(spec.seed)
        for match_id, group in df.groupby("match_id", sort=False):
            # Global-BP pools belong to TEAMS, and sides swap between games.
            used_by_team: dict[str, set[int]] = {}
            for row in group.itertuples(index=False):
                pb, pr = _hero_list(row.picks_blue), _hero_list(row.picks_red)
                bb, br = _hero_list(row.bans_blue), _hero_list(row.bans_red)
                if len(pb) != 5 or len(pr) != 5:
                    result.n_games_skipped += 1
                    result.skip_reasons["bad_pick_count"] = result.skip_reasons.get("bad_pick_count", 0) + 1
                    continue
                ban_count = int(row.ban_count) if int(row.ban_count) in (4, 5) else spec.ban_count or 5
                if spec.ban_count and ban_count != spec.ban_count:
                    result.n_games_skipped += 1
                    key = "ban_count_mismatch"
                    result.skip_reasons[key] = result.skip_reasons.get(key, 0) + 1
                    continue
                try:
                    blue_team, red_team = str(row.blue_team_id), str(row.red_team_id)
                    state = DraftState(
                        hero_table=self.table,
                        rules_ban_count=ban_count,
                        fearless=spec.global_bp,
                        bo=int(row.bo),
                        game_index=int(row.game_no),
                        blue_used=set(used_by_team.get(blue_team, set())),
                        red_used=set(used_by_team.get(red_team, set())),
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    result.warnings.append(f"{match_id}: DraftState init failed: {exc}")
                    result.n_games_skipped += 1
                    continue
                queues = {
                    ("pick", "blue"): list(pb), ("pick", "red"): list(pr),
                    ("ban", "blue"): list(bb), ("ban", "red"): list(br),
                }
                if any(len(queues[k]) != (5 if k[0] == "pick" else ban_count) for k in queues):
                    # Historical ban lists are occasionally incomplete; keep the
                    # game but accept that reconstructed ban order is approximate.
                    result.warnings.append(f"{match_id} g{row.game_no}: incomplete ban list")
                game_tasks: list[DecisionTask] = []
                ok = True
                for _ in range(state.n_steps):
                    key = (state.current_action, state.current_side)
                    if not queues[key]:
                        ok = False
                        break
                    hid = queues[key][0]
                    if not state.is_legal_hero_id(hid):
                        # Reorder within the same (action, side) set: the archive
                        # only fixes the set, so this preserves the label's meaning.
                        swap = next(
                            (j for j, h2 in enumerate(queues[key]) if state.is_legal_hero_id(h2)),
                            None,
                        )
                        if swap is None:
                            ok = False
                            break
                        queues[key][0], queues[key][swap] = queues[key][swap], queues[key][0]
                        hid = queues[key][0]
                    expert_index = self._pos[int(hid)]
                    as_of = str(row.date_str)[:10]
                    game_tasks.append(
                        DecisionTask(
                            spec=spec,
                            decision_id=f"{match_id}-g{int(row.game_no)}-s{state.step:02d}-{state.current_side}-{state.current_action}",
                            series_id=str(match_id),
                            league_id=str(row.league_id),
                            side=state.current_side,
                            phase=state.current_action,
                            game_index=int(row.game_no),
                            hand_index=state.step,
                            bo=int(row.bo),
                            ban_count=ban_count,
                            as_of_date=as_of,
                            snapshot_date=lagged_snapshot_date(as_of, spec.snapshot_lag_days),
                            expert_hero_id=int(hid),
                            expert_index=expert_index,
                            legal_mask=state.legal_mask().copy(),
                            state=state.clone(),
                            meta={
                                "global_bp": spec.global_bp,
                                "order": spec.order_source,
                                "blind": False,
                            },
                        )
                    )
                    state.apply_hero_id(hid)
                    queues[key].pop(0)
                if not ok:
                    result.n_games_skipped += 1
                    key = "replay_conflict"
                    result.skip_reasons[key] = result.skip_reasons.get(key, 0) + 1
                    continue
                result.tasks.extend(game_tasks)
                used_by_team.setdefault(blue_team, set()).update(pb)
                used_by_team.setdefault(red_team, set()).update(pr)

        if spec.blind_game7:
            result.warnings.append(
                "blind_game7=True but the offline corpus has no usable 3-3 game-7 records "
                "(only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise "
                "the BlindPickState path."
            )
        if spec.sample_limit is not None and len(result.tasks) > spec.sample_limit:
            n_before = len(result.tasks)
            idx = np.sort(rng.choice(n_before, size=spec.sample_limit, replace=False))
            result.tasks = [result.tasks[int(i)] for i in idx]
            result.warnings.append(
                f"sampled {spec.sample_limit}/{n_before} decisions with seed={spec.seed}"
            )
        result.warnings.extend(validate_tasks(result.tasks, spec.snapshot_lag_days))
        return result


# ---------------------------------------------------------------------------
# synthetic / smoke mode
# ---------------------------------------------------------------------------


def _synthetic_table(n_heroes: int, seed: int) -> HeroTable:
    rng = np.random.default_rng(seed + 1)
    ids = tuple(1000 + i for i in range(n_heroes))
    names = tuple(f"synth_hero_{h}" for h in ids)
    roles = [ROLE_NAMES[i % 5] for i in range(n_heroes)]
    role_onehot = np.zeros((n_heroes, len(ROLE_NAMES)), dtype=np.float32)
    for i, r in enumerate(roles):
        role_onehot[i, ROLE_NAMES.index(r)] = 1.0
    return HeroTable(
        hero_ids=ids,
        names=names,
        meta_pick_rate=rng.beta(1.2, 6.0, n_heroes).astype(np.float32),
        meta_ban_rate=rng.beta(1.0, 9.0, n_heroes).astype(np.float32),
        role_onehot=role_onehot,
    )


def build_synthetic_tasks(
    n_decisions: int,
    seed: int,
    spec: TaskSpec | None = None,
    *,
    n_heroes: int = 100,
    blind_fraction: float = 0.1,
) -> BuildResult:
    """Deterministic synthetic decisions for CPU pipeline smoke tests.

    The "coach" is a known synthetic policy (softmax over the synthetic meta
    prior with a role-complement term).  Nothing here is real KPL data and no
    scientific conclusion may be drawn from it.
    """
    spec = spec or TaskSpec(name="synthetic", split="test", seed=seed, sample_limit=n_decisions)
    rng = np.random.default_rng(seed)
    table = _synthetic_table(n_heroes, seed)
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    tasks: list[DecisionTask] = []
    per_series = 20
    made = 0
    series_no = 0
    while made < n_decisions:
        series_id = f"synth-series-{series_no:04d}"
        series_no += 1
        used: dict[str, set[int]] = {"blue": set(), "red": set()}
        n_games = 3 if series_no % 3 else 5
        for gi in range(1, n_games + 1):
            blind = (
                spec.blind_game7 and gi == 7
            ) or (blind_fraction > 0 and rng.random() < blind_fraction and gi >= 2)
            if blind:
                state: DraftState | BlindPickState = BlindPickState(
                    hero_table=table, bo=7, game_index=7,
                    series_score_blue=3, series_score_red=3,
                )
            else:
                state = DraftState(
                    hero_table=table,
                    rules_ban_count=spec.ban_count or 5,
                    fearless=spec.global_bp,
                    bo=spec.bo or 5,
                    game_index=gi,
                    blue_used=set(used["blue"]),
                    red_used=set(used["red"]),
                )
            own_picks: dict[str, list[int]] = {"blue": [], "red": []}
            for _ in range(state.n_steps):
                mask = state.legal_mask().copy()
                legal = np.flatnonzero(mask)
                if len(legal) < 2:
                    break
                action = state.current_action
                side = state.current_side
                base = table.meta_ban_rate if action == "ban" else table.meta_pick_rate
                score = base[legal].astype(np.float64) + 0.15 * rng.random(len(legal))
                # Synthetic coach prefers heroes that fill a missing role.
                for j, idx in enumerate(legal):
                    role_idx = int(np.argmax(table.role_onehot[idx]))
                    have = sum(
                        1 for h in own_picks[side] if int(np.argmax(table.role_onehot[pos[h]])) == role_idx
                    )
                    if action == "pick" and have == 0:
                        score[j] += 0.25
                p = np.exp(score - score.max())
                p /= p.sum()
                expert = int(rng.choice(legal, p=p))
                as_of = "2026-10-15"
                tasks.append(
                    DecisionTask(
                        spec=spec,
                        decision_id=f"{series_id}-g{gi}-s{state.step:02d}-{side}-{action}",
                        series_id=series_id,
                        league_id=f"synth-league-{series_no % 3}",
                        side=side,
                        phase=action,
                        game_index=gi,
                        hand_index=state.step,
                        bo=state.bo if hasattr(state, "bo") else 7,
                        ban_count=state.rules_ban_count if hasattr(state, "rules_ban_count") else 0,
                        as_of_date=as_of,
                        snapshot_date=lagged_snapshot_date(as_of, spec.snapshot_lag_days),
                        expert_hero_id=int(table.hero_ids[expert]),
                        expert_index=expert,
                        legal_mask=mask,
                        state=state.clone(),
                        meta={"order": "synthetic", "blind": isinstance(state, BlindPickState)},
                    )
                )
                state.apply(expert)
                if action == "pick":
                    own_picks[side].append(int(table.hero_ids[expert]))
                    used[side].add(int(table.hero_ids[expert]))
                made += 1
                if made >= n_decisions:
                    break
            if made >= n_decisions:
                break
    result = BuildResult(
        spec=spec, tasks=tasks, data_cutoff="2026-10-15 (synthetic)",
        warnings=["synthetic data: no scientific conclusion may be drawn"],
        table=table, hero_ids=tuple(table.hero_ids),
    )
    result.warnings.extend(validate_tasks(tasks, spec.snapshot_lag_days))
    return result
