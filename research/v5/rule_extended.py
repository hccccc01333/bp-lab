"""Extended rule components from the expert framework audit (V5 rule search round 2).

Audit found only 4 rule types encoded (gap/combo/carry/fill) out of 20+
framework tenets.  This module adds NEW independently-testable rule components:

  R1 counter_right_lane  - 'counter位要放在能真正克制的位置': boost a counter
       hero only if it can actually counter an opponent lane (lane-match constraint),
       not unconditionally.  Uses verified relation 'counters' + same-lane check.
  R2 combo_bind           - '组合绑定约束: 小乔配钟馗不单出': if a hero is a hard
       combo piece (partner relation) and its partner is unavailable/on opponent,
       DOWN-rank it (can't be played solo).
  R3 delayed_strong       - '必拿点不早拿': in pick1, very high-strength heroes are
       NOT boosted in the first 2 picks (step4-7); only from step8+.  Opposite of
       naive 'grab strongest first'.
  R4 mechanism_counter    - '机制克制库: 海月->张飞/夏洛特 etc': boost specific
       verified counter heroes when the threat hero is on opponent side.
  R5 opposite_ban_blue    - '第1局蓝红ban目的相反': at game1 ban1, BLUE bans to
       keep heroes for itself / red bans to deny outflow -- encode as a small
       side-asymmetric prior (only game_index==1, step0-3).
  R6 crossgame_lock       - '跨局ban一致性: 强势点跨局不给': in game>=2 ban1,
       boost high-strength heroes used by ANY team in earlier games (deny re-use).

Each returns an ADDITIVE bonus vector over hero space.  Tested one-at-a-time on
top of the D3 baseline via leave-one-series-out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATIONS = Path("data/kb/hero_relation_decision_priors_v1.jsonl")
ROLES = Path("data/kb/hero_roles_133.csv")
ALL_LANES = {"打野", "对抗路", "发育路", "中路", "游走"}

# Verified mechanism counter library from docs/BP_THINKING_FRAMEWORK.md §8.
MECH_COUNTER = {
    "海月": ["张飞", "夏洛特", "太乙"],
    "盾山": ["杨戬", "司空震"],
}


class ExtendedRules:
    def __init__(self, hero_ids: tuple[int, ...]) -> None:
        self.hero_ids = tuple(int(h) for h in hero_ids)
        self.pos = {h: i for i, h in enumerate(self.hero_ids)}
        roles = pd.read_csv(ROLES)
        self.role = {int(r.hero_id): str(getattr(r, "kpl_role", "") or getattr(r, "default_role", ""))
                     for r in roles.itertuples()}
        self.name2id = {str(r.hero_name): int(r.hero_id) for r in roles.itertuples()}
        self.counters: dict[int, set[int]] = {}
        self.partners: dict[int, set[int]] = {}
        for line in RELATIONS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rel = str(r["relation"]); a = int(r["source_hero_id"]); b = int(r["other_hero_id"])
            if rel == "partner":
                self.partners.setdefault(a, set()).add(b); self.partners.setdefault(b, set()).add(a)
            if rel in ("counters", "countered_by"):
                self.counters.setdefault(a, set()).add(b); self.counters.setdefault(b, set()).add(a)

    def _meta(self, task):
        table = task.state.hero_table
        m = np.asarray(table.meta_pick_rate, dtype=np.float64) + np.asarray(table.meta_ban_rate, dtype=np.float64)
        return m / max(1e-6, m.max())

    def component(self, task, name: str) -> np.ndarray:
        out = np.zeros(len(self.hero_ids), dtype=np.float64)
        s = task.state
        step, side = int(s.step), s.current_side
        own_picks = list(s.blue_picks) if side == "blue" else list(s.red_picks)
        opp_picks = list(s.red_picks) if side == "blue" else list(s.blue_picks)
        opp_roles = {self.role.get(int(h)) for h in opp_picks}
        meta = self._meta(task)

        if name == "counter_right_lane":
            # boost counters of opponent picks ONLY if same-lane (can really counter)
            for op in opp_picks:
                op_role = self.role.get(int(op))
                for c in self.counters.get(int(op), set()):
                    if c in self.pos and self.role.get(c) == op_role:
                        out[self.pos[c]] += 1.5
        elif name == "combo_bind":
            # down-rank combo pieces whose verified partner is unavailable:
            # partner already picked/banned by either side, or is on opponent side.
            used_now = set(s.blue_picks) | set(s.red_picks) | set(s.blue_bans) | set(s.red_bans)
            for h in self.hero_ids:
                ps = self.partners.get(int(h), set())
                if ps and all(p in used_now or p in opp_picks for p in ps):
                    # every combo partner is gone -> bad solo pick
                    out[self.pos[int(h)]] -= 0.5
        elif name == "delayed_strong":
            # very-high-strength heroes NOT grabbed in first 2 picks (step4-7)
            if 4 <= step <= 7:
                strong = meta > 0.7
                out[strong] -= 1.0
        elif name == "mechanism_counter":
            for threat, counters in MECH_COUNTER.items():
                tid = self.name2id.get(threat)
                if tid is not None and tid in opp_picks:
                    for c in counters:
                        cid = self.name2id.get(c)
                        if cid in self.pos:
                            out[self.pos[cid]] += 1.5
        elif name == "opposite_ban_blue":
            # game1 ban1: blue bans to keep for self (boost own strong), red denies
            if int(s.game_index) == 1 and step <= 3:
                if side == "blue":
                    out += 0.5 * meta  # keep strong heroes available for own pick
                else:
                    out += 0.3 * meta  # deny outflow
        elif name == "crossgame_lock":
            if int(s.game_index) >= 2 and step <= 3:
                used = set(s.blue_used) | set(s.red_used)
                out += np.array([1.0 if h in used and meta[self.pos[h]] > 0.4 else 0.0
                                 for h in self.hero_ids])
        return out


NEW_COMPONENTS = ["counter_right_lane", "combo_bind", "delayed_strong",
                  "mechanism_counter", "opposite_ban_blue", "crossgame_lock"]
