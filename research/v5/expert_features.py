"""Expert structural features g(s, h) for V5 F1 residual fusion.

Every feature is computed from (a) the pre-action state visible to the coach
and (b) VERIFIED static knowledge (hero_relation_decision_priors_v1.jsonl,
hero_capabilities_133.csv, lagged meta rates in the HeroTable).  No LLM score,
no post-match outcome, no coach label is used -- so g cannot leak the answer.

Feature list (per candidate hero h), aligned to the user's framework:
  carry_threat       - h's 切入/爆发 vs own backline carry existence
  combo_completion   - h completes an own-side combo (relation先验, own picks)
  combo_denial       - h breaks an opponent combo (relation先验, enemy picks)
  role_gap_fill      - h fills a missing own lane
  role_scarcity      - h is scarce among remaining legal heroes for its lane
  strength           - lagged meta pick/ban rate (version strength proxy)
  own_used_deny      - game>=2: h already used by own team (cross-game lock)
  opp_used_available - h used by opponent earlier (deny them re-pick)
  ban_budget_pressure- fraction of ban slots consumed
  mechanism_counter  - h is a verified mechanism counter to enemy picks
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATIONS = Path("data/kb/hero_relation_decision_priors_v1.jsonl")
CAPS = Path("data/kb/hero_capabilities_133.csv")

FEATURE_NAMES = (
    "carry_threat", "combo_completion", "combo_denial", "role_gap_fill",
    "role_scarcity", "strength", "own_used_deny", "opp_used_available",
    "ban_budget_pressure", "mechanism_counter",
)
N_FEATURES = len(FEATURE_NAMES)


class ExpertFeatureProvider:
    def __init__(self, hero_ids: tuple[int, ...]) -> None:
        self.hero_ids = tuple(int(h) for h in hero_ids)
        self.pos = {h: i for i, h in enumerate(self.hero_ids)}
        self.n = len(self.hero_ids)

        caps = pd.read_csv(CAPS)
        self.cap = {int(r.hero_id): r for r in caps.itertuples()}
        # role one-hot from capabilities default_role
        self.role = {int(r.hero_id): str(getattr(r, "default_role", "")) for r in caps.itertuples()}

        # relation lookup: (source, other) -> set of relations
        self.rel: dict[tuple[int, int], set[str]] = {}
        for line in RELATIONS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (int(r["source_hero_id"]), int(r["other_hero_id"]))
            self.rel.setdefault(key, set()).add(str(r["relation"]))

    def _caps(self, hid: int, col: str) -> float:
        r = self.cap.get(int(hid))
        if r is None:
            return 0.0
        v = getattr(r, col, 0)
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    def _related(self, a: int, b: int) -> set[str]:
        return self.rel.get((int(a), int(b)), set()) | {
            r.replace("_by", "") for r in self.rel.get((int(b), int(a)), set())
        }

    def features(self, task) -> np.ndarray:
        """Return (n_heroes, N_FEATURES) for ALL heroes; illegal rows zeroed later."""
        F = np.zeros((self.n, N_FEATURES), dtype=np.float64)
        s = task.state
        table = s.hero_table
        meta_pick = np.asarray(table.meta_pick_rate, dtype=np.float64)
        meta_ban = np.asarray(table.meta_ban_rate, dtype=np.float64)
        own_picks = list(s.blue_picks) if s.current_side == "blue" else list(s.red_picks)
        opp_picks = list(s.red_picks) if s.current_side == "blue" else list(s.blue_picks)
        side_bans = s.blue_bans if s.current_side == "blue" else s.red_bans
        opp_bans = s.red_bans if s.current_side == "blue" else s.blue_bans
        own_used = s.used(s.current_side)
        opp_used = s.used("red" if s.current_side == "blue" else "blue")
        game_idx = int(s.game_index)
        n_bans = int(s.rules_ban_count)
        ban_progress = min(1.0, (len(s.blue_bans) + len(s.red_bans)) / max(1, 2 * n_bans))

        # own backline carries (high 持续输出/爆发, low 前排)
        has_backline = any(
            self._caps(h, "持续输出") >= 1 or self._caps(h, "爆发") >= 1
            for h in own_picks
        )
        own_roles = {self.role.get(int(h), "") for h in own_picks}
        opp_roles = {self.role.get(int(h), "") for h in opp_picks}
        all_roles = {r for r in own_roles | opp_roles if r}
        scarcity_roles = {"打野", "中路", "对抗路", "发育路", "游走"} - all_roles

        for h in self.hero_ids:
            i = self.pos[int(h)]
            cut = self._caps(h, "切入")
            burst = self._caps(h, "爆发")
            # carry_threat: only meaningful if own side has a backline to protect
            F[i, 0] = (cut + burst) / 2.0 * float(has_backline)
            # combo with own picks / denial of opponent picks
            F[i, 1] = sum(
                1.0 for op in own_picks
                if any(x in ("partner", "combo", "synergy", "combo_with", "protect", "combination")
                       for x in self._related(int(h), int(op)))
            )
            F[i, 2] = sum(
                1.0 for op in opp_picks
                if any(x in ("counter", "countered_by", "counter_pick", "break")
                       for x in self._related(int(h), int(op)))
            )
            # gap fill / scarcity
            hr = self.role.get(int(h), "")
            F[i, 3] = float(bool(hr) and hr in scarcity_roles)
            F[i, 4] = float(hr in scarcity_roles) / max(1, len(scarcity_roles))
            # strength proxy (lagged meta rates)
            F[i, 5] = float(meta_pick[i]) + float(meta_ban[i])
            # cross-game deny / availability
            F[i, 6] = float(game_idx >= 2 and int(h) in own_used)
            F[i, 7] = float(int(h) in opp_used)
            F[i, 8] = ban_progress
            # mechanism counter to opponent picks (tags not blank)
            F[i, 9] = sum(
                1.0 for op in opp_picks
                if self.rel.get((int(h), int(op))) or self.rel.get((int(op), int(h)))
            )
        return F
