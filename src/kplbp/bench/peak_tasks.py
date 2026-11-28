"""Chronological peak-rank BP task builder for HoKDraftBench v0 T10.

The peak archive stores a true ``global_order`` (0..19) per game, so unlike the
KPL set-archive path no template reconstruction is needed.  Order is real
player/coach behaviour from the 2000-2500 ranked segment (`masterScore`),
which lives in the private store; this module reads the local derived parquet
only and reports internal behavioural-fidelity numbers.  Release status stays
`TBD / 需确认`.

To keep the benchmark contract intact the same ``DecisionTask`` / algorithm
registry is reused; only the state template is the ranked 5-ban sequence
(6 bans, 6 picks, 4 bans, 4 picks) instead of the KPL template.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kplbp.bench.tasks import (
    SNAPSHOT_LAG_DAYS,
    BuildResult,
    DecisionTask,
    TaskSpec,
    _hero_list,
    lagged_snapshot_date,
)
from kplbp.env.draft import DraftState, HeroTable
from kplbp.paths import HEROES_PARQUET, PROCESSED_DIR

PEAK_PARQUET = PROCESSED_DIR.parent.parent / "dapan_bp" / "data" / "processed" / "player_bp_peak.parquet"


class PeakTaskBuilder:
    """Build strictly ordered peak BP decisions from the local derived parquet."""

    def __init__(
        self,
        peak_path: str | Path | None = None,
        heroes_path: str | Path | None = None,
    ) -> None:
        self.peak_path = Path(peak_path) if peak_path else PEAK_PARQUET
        heroes_path = Path(heroes_path) if heroes_path else HEROES_PARQUET
        raw = pd.read_parquet(self.peak_path)
        raw = raw.dropna(subset=["hero_id", "global_order", "battle_time"])
        raw["hero_id"] = raw["hero_id"].astype(int)
        raw["global_order"] = raw["global_order"].astype(int)
        # A game can be reported independently by two player views with
        # different source_user_id but an IDENTICAL ordered BP sequence.  Keep
        # one view per (game, hand) so duplicate reports are not mistaken for
        # extra hands (which would produce fake repeated bans / 40-hand games).
        dedup_cols = ["gameSvr", "gameSeq", "battle_index", "global_order",
                      "team", "kind", "hero_id"]
        if all(c in raw.columns for c in dedup_cols):
            n_before = len(raw)
            raw = raw.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
            self.n_duplicate_reports_dropped = n_before - len(raw)
        else:
            self.n_duplicate_reports_dropped = 0
        raw["date_str"] = pd.to_datetime(
            raw["battle_time"], errors="coerce", utc=True
        ).dt.strftime("%Y-%m-%d")
        raw = raw.dropna(subset=["date_str"])
        raw["game_key"] = (
            raw["gameSvr"].astype(str) + "-" + raw["gameSeq"].astype(str)
            + "-" + raw["battle_index"].astype(str)
        )
        self.raw = raw
        self.heroes = pd.read_parquet(heroes_path)
        self.hero_ids: tuple[int, ...] = tuple(int(h) for h in sorted(self.heroes["hero_id"]))
        self._pos = {int(h): i for i, h in enumerate(self.hero_ids)}
        self.table = HeroTable.from_frame(self.heroes, self.hero_ids)
        self.data_cutoff = str(self.raw["date_str"].max())
        # A KPL-schema view for the shared imitation/window helpers.  Order is
        # irrelevant there (only sets are counted), so the true ordered lists
        # are safe to expose as final picks/bans.
        frames: list[dict[str, Any]] = []
        for game_key, group in self.raw.groupby("game_key", sort=False):
            row = group.iloc[0]
            def heroes_of(kind: str, team: str) -> list[int]:
                sub = group[(group["kind"] == kind) & (group["team"] == team)]
                return [int(h) for h in sub.sort_values("global_order")["hero_id"]]
            frames.append({
                "date_str": str(row.date_str)[:10],
                "game_no": 1,
                "picks_blue": heroes_of("pick", "blue"),
                "picks_red": heroes_of("pick", "red"),
                "bans_blue": heroes_of("ban", "blue"),
                "bans_red": heroes_of("ban", "red"),
            })
        self.games = pd.DataFrame(frames)

    def frequency_cube(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Cumulative per-day pick/ban counts for the peak corpus (as-of safe)."""
        dates = sorted(str(d)[:10] for d in self.raw["date_str"].unique())
        dpos = {d: i + 1 for i, d in enumerate(dates)}
        cubes = [np.zeros((len(dates) + 1, len(self.hero_ids)), dtype=np.float64) for _ in range(2)]
        for d, kind, hid in zip(self.raw["date_str"], self.raw["kind"], self.raw["hero_id"]):
            di = dpos.get(str(d)[:10])
            j = self._pos.get(int(hid))
            if di is None or j is None:
                continue
            cubes[0 if str(kind) == "pick" else 1][di, j] += 1.0
        cubes[0] = np.cumsum(cubes[0], axis=0)
        cubes[1] = np.cumsum(cubes[1], axis=0)
        return cubes[0], cubes[1], dates

    def build(self, spec: TaskSpec) -> BuildResult:
        from kplbp.bench.tasks import _in_window

        window = spec.window if spec.window is not None else ("2026-10-18", None)
        df = self.raw[self.raw["date_str"].map(lambda d: _in_window(d, window))].copy()
        result = BuildResult(
            spec=spec, tasks=[], n_games_considered=df["game_key"].nunique(),
            data_cutoff=self.data_cutoff, table=self.table, hero_ids=self.hero_ids,
        )
        if df.empty:
            result.warnings.append("no peak games in requested window")
            return result

        for game_key, group in df.groupby("game_key", sort=False):
            group = group.sort_values("global_order", kind="stable")
            state = DraftState(
                hero_table=self.table, rules_ban_count=5, fearless=False,
                sequence_template="ranked_5", bo=1, game_index=1,
            )
            game_tasks: list[DecisionTask] = []
            ok = True
            for row in group.itertuples(index=False):
                if state.done:
                    break
                hid = int(row.hero_id)
                if not state.is_legal_hero_id(hid):
                    result.n_games_skipped += 1
                    result.skip_reasons["peak_illegal_order"] = (
                        result.skip_reasons.get("peak_illegal_order", 0) + 1
                    )
                    ok = False
                    break
                expert_index = int(state._hero_pos[hid])
                as_of = str(row.date_str)[:10]
                game_tasks.append(DecisionTask(
                    spec=spec,
                    decision_id=f"{game_key}-s{state.step:02d}-{state.current_side}-{state.current_action}",
                    series_id=str(game_key),
                    league_id="peak_2000_2500",
                    side=state.current_side,
                    phase=state.current_action,
                    game_index=1,
                    hand_index=state.step,
                    bo=1,
                    ban_count=5,
                    as_of_date=as_of,
                    snapshot_date=lagged_snapshot_date(as_of, spec.snapshot_lag_days),
                    expert_hero_id=hid,
                    expert_index=expert_index,
                    legal_mask=state.legal_mask().copy(),
                    state=state.clone(),
                    meta={
                        "order": "true_global_order",
                        "source": "player_bp_peak.parquet",
                        "master_score": float(getattr(row, "masterScore", 0) or 0),
                        "blind": False,
                    },
                ))
                state.apply_hero_id(hid)
            if ok and game_tasks:
                result.tasks.extend(game_tasks)

        if spec.sample_limit is not None and len(result.tasks) > spec.sample_limit:
            rng = np.random.default_rng(spec.seed)
            idx = np.sort(rng.choice(len(result.tasks), size=spec.sample_limit, replace=False))
            result.tasks = [result.tasks[int(i)] for i in idx]
            result.warnings.append(f"sampled {spec.sample_limit}/{len(result.tasks)} peak decisions")
        return result
