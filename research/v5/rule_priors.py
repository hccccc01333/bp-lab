"""Stage-aware RULE PRIORS for V5: inject coach logic the Transformer didn't learn.

User's insight (2026-11-25): A05 already learned 体系点封锁 (system-point denial
= combo guessing in first bans), but did NOT learn:
  - 堵缺口 (gap-block): from the tri-ban (step10-15), ban what the OPPONENT lacks;
  - 押宝优先级 (carry-priority): during pick1 (step4-9), priority differs by side.
These are GOOD rules to inject (unlike 左右脚辩证 / deep game theory which is hard).
Approach: encode as deterministic stage-gated priors added to A05 logits at
inference time -- NOT learned linear weights (F1 failed) -- so the rule is
"植入" first, then the model can learn to rely on it.

Stage map (20 hands, 5-ban era):
  step0-3   ban1  体系点/跨局封锁 (A05 already good here -> no injection)
  step4-9   pick1 押宝优先级 (side-dependent)
  step10-15 ban2  堵缺口 + 拆组合 (A05 blind spot -> inject)
  step16-19 pick2 补位

Rule priors (all computed from PRE-action state + verified knowledge; no label leak):
  GAP_BLOCK (ban2): opponent missing lanes -> boost high-value heroes in those lanes
  COMBO_BREAK (ban2): opponent's picked heroes -> boost their verified partners
  CARRY_PRIORITY (pick1): role priority by side (blue first-pick grabs core; red
    responds), boost high-priority roles when own side is on the clock
  ROLE_FILL (pick2): boost heroes filling own remaining empty lanes
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATIONS = Path("data/kb/hero_relation_decision_priors_v1.jsonl")
ROLES = Path("data/kb/hero_roles_133.csv")
LANES = Path("data/kb/hero_lanes_143.csv")

# Priority: higher = grab earlier.  User: 打野(野核) > 对抗/发育 > 中路 > 辅助.
ROLE_PRIORITY = {"打野": 4, "对抗路": 3, "发育路": 3, "中路": 2, "游走": 1}
# Side-dependent twist (user: "不同方的优先级思维不一样"):
#   blue (first pick) grabs the highest-priority core;
#   red (responding) prioritizes counter/fill to deny blue's combo.
SIDE_PRIORITY_SHIFT = {"blue": 0.0, "red": -0.5}


class RulePrior:
    def __init__(self, hero_ids: tuple[int, ...]) -> None:
        self.hero_ids = tuple(int(h) for h in hero_ids)
        self.pos = {h: i for i, h in enumerate(self.hero_ids)}
        roles = pd.read_csv(ROLES)
        self.role = {int(r.hero_id): str(getattr(r, "kpl_role", "") or getattr(r, "default_role", ""))
                     for r in roles.itertuples()}
        # combos: hero -> set of partner ids (verified relations)
        self.partners: dict[int, set[int]] = {}
        for line in RELATIONS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r["relation"]) == "partner":
                a, b = int(r["source_hero_id"]), int(r["other_hero_id"])
                self.partners.setdefault(a, set()).add(b)
                self.partners.setdefault(b, set()).add(a)

    def _pri(self, hid: int) -> float:
        r = self.role.get(int(hid), "")
        return float(ROLE_PRIORITY.get(r, 0.5)) + SIDE_PRIORITY_SHIFT.get("", 0.0)

    def priors(self, task) -> np.ndarray:
        """Return rule bonus vector over hero space (NOT a probability)."""
        out = np.zeros(len(self.hero_ids), dtype=np.float64)
        s = task.state
        step = int(s.step)
        side = s.current_side
        own_picks = list(s.blue_picks) if side == "blue" else list(s.red_picks)
        opp_picks = list(s.red_picks) if side == "blue" else list(s.blue_picks)
        own_roles = {self.role.get(int(h)) for h in own_picks}
        opp_roles = {self.role.get(int(h)) for h in opp_picks}
        all_lanes = {"打野", "对抗路", "发育路", "中路", "游走"}

        for h in self.hero_ids:
            i = self.pos[int(h)]
            role = self.role.get(int(h), "")
            if 10 <= step <= 15:
                # --- 堵缺口: opponent lacks lanes -> boost those lanes' heroes
                missing = all_lanes - opp_roles
                if role in missing:
                    out[i] += 1.0
                # --- 拆组合: opponent picked X -> boost verified partners of X
                if any(int(h) in self.partners.get(int(op), set()) for op in opp_picks):
                    out[i] += 1.5
            elif 4 <= step <= 9:
                # --- 押宝优先级: boost high-priority roles; side shifts priority
                pri = ROLE_PRIORITY.get(role, 0.5) + SIDE_PRIORITY_SHIFT[side]
                if role not in own_roles:  # don't duplicate a role already filled
                    out[i] += max(0.0, pri) / 4.0
            elif step >= 16:
                # --- 补位: fill own missing lanes
                missing = all_lanes - own_roles
                if role in missing:
                    out[i] += 1.0
            # step0-3: NO injection (A05 already learned 体系点封锁)
        return out
