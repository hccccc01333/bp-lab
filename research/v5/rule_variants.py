"""Parameterized rule-prior engine for V5 rule-description variant search.

User: "how do you know the rule you injected is the best description? Try more
rounds, find rule variants -- if a variant gains more, the original description
was lacking and should be upgraded."

This module makes the FIRST rule description (rule_priors.py) configurable along
several dimensions.  All variants are deterministic, computed from pre-action
state + verified knowledge, no label leak, no LLM score.

Variant dimensions (one-at-a-time search in rule_variant_search.py):
  gap_mode:     'missing' (opponent lane empty) | 'weak' (also low-strength lane)
  gap_strength: False (uniform) | True (weight by lagged meta rate)
  combo_mode:   'partner' (verified partner rel) | 'partner+role' (+same-role strong)
  carry_table:  'base' | 'jungle_high' | 'adc_high' (priority table variants)
  component_w:  dict of weights for gap/combo/carry/fill
  fill_on:      bool (pick2 role-fill injection)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATIONS = Path("data/kb/hero_relation_decision_priors_v1.jsonl")
ROLES = Path("data/kb/hero_roles_133.csv")

ALL_LANES = {"打野", "对抗路", "发育路", "中路", "游走"}
CARRY_TABLES = {
    "base":       {"打野": 4, "对抗路": 3, "发育路": 3, "中路": 2, "游走": 1},
    "jungle_high":{"打野": 5, "对抗路": 3, "发育路": 3, "中路": 2, "游走": 1},
    "adc_high":   {"打野": 4, "对抗路": 3, "发育路": 4, "中路": 2, "游走": 1},
}
# red reacts differently: shifts priority toward countering blue's core
SIDE_SHIFT = {"blue": 0.0, "red": -0.5}


DEFAULT_CONFIG = {
    "gap_mode": "missing", "gap_strength": False,
    "combo_mode": "partner", "carry_table": "base",
    "w_gap": 1.0, "w_combo": 1.5, "w_carry": 1.0, "w_fill": 1.0,
    "fill_on": True,
}
# Exploratory upgrade CANDIDATE (variant search D3): broaden combo partner to
# partner + same-role strong heroes.  NOT the default -- needs independent blind
# recheck before adoption.  Use RulePriorV(hero_ids, UPGRADE_CANDIDATE_D3).
UPGRADE_CANDIDATE_D3 = {"combo_mode": "partner+role"}


class RulePriorV:
    def __init__(self, hero_ids: tuple[int, ...], config: dict | None = None) -> None:
        self.hero_ids = tuple(int(h) for h in hero_ids)
        self.pos = {h: i for i, h in enumerate(self.hero_ids)}
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        roles = pd.read_csv(ROLES)
        self.role = {int(r.hero_id): str(getattr(r, "kpl_role", "") or getattr(r, "default_role", ""))
                     for r in roles.itertuples()}
        self.partners: dict[int, set[int]] = {}
        for line in RELATIONS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r["relation"]) == "partner":
                a, b = int(r["source_hero_id"]), int(r["other_hero_id"])
                self.partners.setdefault(a, set()).add(b)
                self.partners.setdefault(b, set()).add(a)

    def priors(self, task) -> np.ndarray:
        out = np.zeros(len(self.hero_ids), dtype=np.float64)
        s = task.state
        step = int(s.step)
        side = s.current_side
        own_picks = list(s.blue_picks) if side == "blue" else list(s.red_picks)
        opp_picks = list(s.red_picks) if side == "blue" else list(s.blue_picks)
        own_roles = {self.role.get(int(h)) for h in own_picks}
        opp_roles = {self.role.get(int(h)) for h in opp_picks}
        table = s.hero_table
        meta = np.asarray(table.meta_pick_rate, dtype=np.float64) + np.asarray(table.meta_ban_rate, dtype=np.float64)
        meta = meta / max(1e-6, meta.max())
        carry = CARRY_TABLES[self.cfg["carry_table"]]

        for h in self.hero_ids:
            i = self.pos[int(h)]
            role = self.role.get(int(h), "")
            w = 1.0 + (meta[i] if self.cfg["gap_strength"] else 0.0)
            if 10 <= step <= 15:
                # gap-block: opponent lacks this lane
                gap_hit = role in (ALL_LANES - opp_roles)
                if not gap_hit and self.cfg["gap_mode"] == "weak":
                    # also treat a weakly-filled opponent lane as a gap
                    opp_in_lane = [op for op in opp_picks if self.role.get(int(op)) == role]
                    if opp_in_lane and all(meta[self.pos[int(op)]] < 0.4 for op in opp_in_lane):
                        gap_hit = True
                if gap_hit:
                    out[i] += self.cfg["w_gap"] * w
                # combo-break: verified partner of an opponent pick
                if any(int(h) in self.partners.get(int(op), set()) for op in opp_picks):
                    out[i] += self.cfg["w_combo"]
                elif self.cfg["combo_mode"] == "partner+role" and role in (ALL_LANES - opp_roles):
                    out[i] += self.cfg["w_combo"] * 0.5
            elif 4 <= step <= 9:
                if role not in own_roles:
                    pri = carry.get(role, 0.5) + SIDE_SHIFT[side]
                    out[i] += self.cfg["w_carry"] * max(0.0, pri) / 4.0
            elif step >= 16 and self.cfg["fill_on"]:
                if role in (ALL_LANES - own_roles):
                    out[i] += self.cfg["w_fill"]
            # step0-3: no injection (A05 already good)
        return out
