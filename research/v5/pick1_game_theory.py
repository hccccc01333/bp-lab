"""V5 pick1 rules from the user's 2026-11-25 GAME-THEORY explanation.

The user corrected my static role-priority misunderstanding.  The REAL pick1
logic (step4-9) is information gameplay + 田忌赛马 lane-swap, by seat/turn:

  Blue 1F (step4):   grab a strong hero = 阵容奇点 (natural first-mover edge);
                     but it binds a combo -> 2-3F must reserve a combo slot.
  Red 1-2F (step5-6): seeing blue 1F, take advantage in TWO lanes at once.
  Blue 2-3F (step7-8): one slot is FIXED to blue-1F's combo partner; the other
                     slot is the only free one for lane-swap / 四六.
  Red 3F (step9):    place the '躲不开' slot -- respond to opponent's strong
                     lane with a playable/self-sustain/late-game hero.  It is
                     open information, so reveal it early.
  Red counter (16-19): HIDE key roles (jungle/core) here.  If red 3F revealed
                     jungle, blue's 2F would counter it -> all 3 floors countered
                     -> lose the mind game.  So before counter, DON'T expose core.

Two mechanisms:
  1) 换路/田忌赛马: opponent strong in lane X -> don't contest, switch to a lane
     where I can be strong; if unavoidable, pick slightly-weaker but playable /
     self-sustain / late-game (survive to late).
  2) 信息隐藏: open 'must-respond' slot early (3F); hide key role in counter slot.

Each component returns an additive bonus vector (133,), computed from PRE-action
state + verified knowledge.  No label leak, no LLM score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATIONS = Path("data/kb/hero_relation_decision_priors_v1.jsonl")
CAPS = Path("data/kb/hero_capabilities_133.csv")
ROLES = Path("data/kb/hero_roles_133.csv")
ALL_LANES = {"打野", "对抗路", "发育路", "中路", "游走"}


class Pick1GameTheory:
    def __init__(self, hero_ids: tuple[int, ...]) -> None:
        self.hero_ids = tuple(int(h) for h in hero_ids)
        self.pos = {h: i for i, h in enumerate(self.hero_ids)}
        roles = pd.read_csv(ROLES)
        self.role = {int(r.hero_id): str(getattr(r, "kpl_role", "") or getattr(r, "default_role", ""))
                     for r in roles.itertuples()}
        caps = pd.read_csv(CAPS).set_index("hero_id")
        self.caps = caps
        self.partners: dict[int, set[int]] = {}
        self.counters: dict[int, set[int]] = {}
        for line in RELATIONS.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            a, b = int(r["source_hero_id"]), int(r["other_hero_id"])
            if str(r["relation"]) == "partner":
                self.partners.setdefault(a, set()).add(b); self.partners.setdefault(b, set()).add(a)
            if str(r["relation"]) in ("counters", "countered_by"):
                self.counters.setdefault(a, set()).add(b); self.counters.setdefault(b, set()).add(a)

    def _meta(self, task):
        t = task.state.hero_table
        m = np.asarray(t.meta_pick_rate, dtype=np.float64) + np.asarray(t.meta_ban_rate, dtype=np.float64)
        return m / max(1e-6, m.max())

    def _self_sustain(self, hid):
        """后期自保: 保护/续航/持续输出 high, 爆发 low -> survive & scale."""
        if hid not in self.caps.index: return 0.0
        c = self.caps.loc[hid]
        return float(c.get("保护",0)) + float(c.get("续航",0)) + float(c.get("持续输出",0)) - 0.5*float(c.get("爆发",0))

    def _lane_strength(self, picks, meta):
        """dict lane -> max meta strength among opponent's picked heroes in lane."""
        d = {}
        for h in picks:
            lane = self.role.get(int(h))
            if lane in ALL_LANES:
                i = self.pos.get(int(h))
                if i is not None:
                    d[lane] = max(d.get(lane, 0.0), meta[i])
        return d

    def component(self, task, name: str) -> np.ndarray:
        out = np.zeros(len(self.hero_ids), dtype=np.float64)
        s = task.state
        step = int(s.step); side = s.current_side
        gidx = int(s.game_index)
        own_picks = list(s.blue_picks) if side == "blue" else list(s.red_picks)
        opp_picks = list(s.red_picks) if side == "blue" else list(s.blue_picks)
        meta = self._meta(task)
        own_roles = {self.role.get(int(h)) for h in own_picks}
        opp_lane_str = self._lane_strength(opp_picks, meta)
        strongest_opp_lane = max(opp_lane_str, key=opp_lane_str.get) if opp_lane_str else None

        for h in self.hero_ids:
            i = self.pos[int(h)]
            role = self.role.get(int(h), "")
            if name == "qidian_strength":
                # Blue 1F: grab high-meta hero that HAS verified combo partners
                if side == "blue" and step == 4:
                    if self.partners.get(int(h)):
                        out[i] += meta[i]
            elif name == "combo_bind_pick":
                # Blue 2-3F: reserve a slot for blue-1F's combo partner
                if side == "blue" and step in (7, 8) and own_picks:
                    b1 = own_picks[0]
                    if int(h) in self.partners.get(int(b1), set()):
                        out[i] += 1.5
            elif name == "lane_swap":
                # 田忌赛马换路 (user 2026-11-25, corrected): in the pick1 sequence
                # 1-2-2-1 (blue1 | red1-red2 | blue2-blue3 | red3), the MAIN goal is
                # to grab strong heroes; lane-collision avoidance is only a SOFT
                # tendency ("概率很低，不是绝对不选").  If opponent picked lane X,
                # I'd rather grab strength in a lane they left open -- but I won't
                # hard-ban lane X (that would drop strength and hurt, as bootstrap
                # showed with a -1.0 penalty).
                if 4 <= step <= 9:
                    opp_roles = {self.role.get(int(op)) for op in opp_picks}
                    if role not in own_roles:
                        out[i] += meta[i]          # main: grab strength in open lanes
                    if role in opp_roles:
                        out[i] -= 0.25             # soft: mildly avoid collision
            elif name == "unavoidable_late":
                # Red 3F: must respond to opponent's strong lane -> pick self-sustain
                # late-game hero in that lane (playable, survive to late).
                if side == "red" and step == 9 and strongest_opp_lane is not None:
                    if role == strongest_opp_lane:
                        out[i] += max(0.0, self._self_sustain(int(h))) / 3.0
            elif name == "hide_core_early":
                # Red 1-3F: don't expose jungle/core early -> down-rank jungle
                if side == "red" and 5 <= step <= 9 and role == "打野":
                    out[i] -= 0.5
            elif name == "counter_slot":
                # Red counter slot (16-19): NOW reveal the hidden core -> boost jungle
                if side == "red" and step >= 16 and role == "打野":
                    out[i] += meta[i]
        return out


NEW_PICK1 = ["qidian_strength", "combo_bind_pick", "lane_swap",
             "unavoidable_late", "hide_core_early", "counter_slot"]
