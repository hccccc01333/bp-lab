"""Per-hand explanation router for the BP decision aid.

Turns the visible draft prefix into a short, channel-attributed reason for a
candidate hero.  Channels and their intent routing come from
``docs/explain_channels.md``:

    win     -> strength / role-fill (P1 / P6)
    duo     -> combo completion (P2)
    counter -> counter-pick (P3)
    binding -> validated strong-binding pairs
    capsim  -> replacement of a banned core (P4)

The reason is computed ONLY from information visible at the current hand.
It is an explanation of the model's preference, not a win guarantee; the
intent weak labels were themselves built from these channels, so the routing
is a consistency check rather than independent evidence of coach cognition.

Usage (from the server)::

    router = ExplanationRouter(table)
    suggestion["reason"] = router.explain(state, hero_id)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import MODELS_DIR, PROJECT_ROOT, PROCESSED_DIR, REPORTS_DIR
from .rl.selector_runtime import load_capability_table, load_role_table

CAP_KEYS = ("前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")


class ExplanationRouter:
    """Attach a channel-attributed reason to each recommendation."""

    def __init__(self, table, root: Path | None = None):
        self.table = table
        self.root = Path(root) if root is not None else PROJECT_ROOT
        self.hero_ids = [int(h) for h in table.hero_ids]
        self.pos = {h: i for i, h in enumerate(self.hero_ids)}
        self.names = {int(h): str(table.names[i]) for i, h in enumerate(self.hero_ids)}

        # --- win channel: same D-1 event-segment signal as the lineup judge ---
        model = json.loads((MODELS_DIR / "lineup_win_model.json").read_text(encoding="utf-8"))
        self.k = float(model.get("shrink_k", 0.0))
        daily = pd.read_parquet(PROCESSED_DIR / "91m/hero_daily.parquet")
        sub = daily[daily.bracket == "赛事"]
        pw = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="last")
        pp = sub.pivot_table(index="date", columns="hero_id", values="pick_rate",
                             aggfunc="last").reindex(columns=pw.columns)
        self.dates = pd.to_datetime(pw.index).values.astype("datetime64[D]")
        self.col = {int(h): i for i, h in enumerate(pw.columns)}
        self.wr = pw.values
        self.pr = pp.values
        self.j = -1
        self.date: str | None = None
        self.set_date(pd.Timestamp.now().strftime("%Y-%m-%d"))

        # --- official relation matrices (counter/duo/trio) ---
        rel = np.load(PROCESSED_DIR / "camp_hero_relations_ui.npz", allow_pickle=True)
        rel_ids = [int(h) for h in rel["hero_ids"]]
        if rel_ids == self.hero_ids:
            self.counter = np.asarray(rel["counter"], dtype=float)
            self.duo = np.asarray(rel["duo"], dtype=float)
        else:
            ridx = {h: i for i, h in enumerate(rel_ids)}
            n = len(self.hero_ids)
            self.counter = np.zeros((n, n), dtype=float)
            self.duo = np.zeros((n, n), dtype=float)
            for i, h in enumerate(self.hero_ids):
                j = ridx.get(h)
                if j is None:
                    continue
                for k, g in enumerate(self.hero_ids):
                    l = ridx.get(g)
                    if l is None:
                        continue
                    self.counter[i, k] = rel["counter"][j, l]
                    self.duo[i, k] = rel["duo"][j, l]

        # --- validated strong-binding pairs ---
        pairs = json.loads((REPORTS_DIR / "binding_belief.json").read_text(encoding="utf-8"))["pairs"]
        heroes = pd.read_parquet(PROCESSED_DIR / "heroes.parquet")
        name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
        self.pairs = []
        for p in pairs:
            a, b = name_to_id.get(str(p["a"])), name_to_id.get(str(p["b"]))
            if a in self.pos and b in self.pos:
                self.pairs.append((self.pos[a], self.pos[b], float(p["lift"])))

        # --- capability similarity channel ---
        caps = load_capability_table(self.root / "data/kb/hero_capabilities_133.csv")
        roles = load_role_table(self.root / "data/kb/hero_roles_133.csv")
        self.capvec = {}
        for hid in self.hero_ids:
            c = caps.get(hid, {})
            self.capvec[hid] = np.asarray([float(c.get(k, 0.0)) for k in CAP_KEYS], dtype=float)
        self.roles = roles

    def set_date(self, date_str: str) -> None:
        d = np.datetime64(str(date_str)[:10]).astype("datetime64[D]")
        self.j = int(np.searchsorted(self.dates, np.array([d]), side="left")[0] - 1)

    def _gain(self, hid: int) -> float:
        if self.j < 0 or int(hid) not in self.col:
            return 0.0
        i = self.col[int(hid)]
        wr, pr = self.wr[self.j, i], self.pr[self.j, i]
        if not (np.isfinite(wr) and np.isfinite(pr)):
            return 0.0
        w = (wr * pr + 0.5 * self.k) / (pr + self.k) if (pr + self.k) > 0 else 0.5
        return float(w - 0.5)

    def _channel_maps(self, state) -> dict[str, dict[int, float]]:
        """Channel scores for every hero, from the visible prefix only."""
        side = state.current_side
        opp = "red" if side == "blue" else "blue"
        is_pick = state.current_action == "pick"
        own = [int(h) for h in state.picks(side)]
        enemy = [int(h) for h in state.picks(opp)]
        ref_syn = enemy if not is_pick else own   # ban: break enemy combo
        ref_ctr = own if not is_pick else enemy   # ban: protect our lineup
        syn_pos = [self.pos[h] for h in ref_syn if h in self.pos]
        ctr_pos = [self.pos[h] for h in ref_ctr if h in self.pos]

        opp_bans = [int(h) for h in state.bans(opp) if h in self.pos]
        banned_core = (max(opp_bans, key=lambda h: float(self.table.meta_pick_rate[self.pos[h]]))
                       if opp_bans else None)

        out: dict[str, dict[int, float]] = {c: {} for c in
                                            ("win", "duo", "counter", "binding", "capsim")}
        for hid in self.hero_ids:
            i = self.pos[hid]
            out["win"][hid] = self._gain(hid)
            out["duo"][hid] = float(self.duo[i, syn_pos].mean()) if syn_pos else 0.0
            out["counter"][hid] = float(self.counter[i, ctr_pos].mean()) if ctr_pos else 0.0
            out["binding"][hid] = max(
                [lift for x, y, lift in self.pairs
                 if (x == i and y in syn_pos) or (y == i and x in syn_pos)] or [0.0])
            out["capsim"][hid] = 0.0
            if is_pick and banned_core is not None:
                role_match = float(self.roles.get(hid, "") == self.roles.get(banned_core, "")
                                   and self.roles.get(hid, "") != "")
                a, b = self.capvec[hid], self.capvec[banned_core]
                sim = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)) \
                    if a.any() and b.any() else 0.0
                out["capsim"][hid] = 0.6 * role_match + 0.4 * sim
        return out

    def explain(self, state, hero_id: int) -> dict | None:
        if state is None or state.done:
            return None
        hid = int(hero_id)
        if hid not in self.pos:
            return None
        date = (getattr(state, "current_date", None) or self.date
                or pd.Timestamp.now().strftime("%Y-%m-%d"))
        self.set_date(str(date))
        maps = self._channel_maps(state)
        legal = [int(h) for h in state.legal_hero_ids() if h in self.pos]
        is_pick = state.current_action == "pick"
        channels = ("win", "duo", "counter", "binding", "capsim") if is_pick \
            else ("win", "duo", "binding", "counter")
        pct = {}
        for c in channels:
            vals = np.array([maps[c][h] for h in legal], dtype=float)
            pct[c] = float((vals < maps[c][hid]).mean()) if len(vals) else 0.0
        channel = max(channels, key=lambda c: pct[c])
        headline, detail = self._text(channel, hid, maps, pct, is_pick, state)
        return {
            "channel": channel,
            "headline": headline,
            "detail": detail,
            "scores": {c: round(maps[c][hid], 3) for c in channels},
            "percentiles": {c: round(pct[c], 3) for c in channels},
        }

    def _text(self, channel: str, hid: int, maps: dict[str, dict[int, float]],
              pct_map: dict[str, float], is_pick: bool, state) -> tuple[str, str]:
        name = self.names.get(hid, str(hid))
        score = maps[channel][hid]
        percentile = pct_map[channel]
        pct = round(percentile * 100)
        side = state.current_side
        own = [self.names.get(int(h), str(h)) for h in state.picks(side)]
        enemy = [self.names.get(int(h), str(h)) for h in
                 state.picks("red" if side == "blue" else "blue")]
        ctx = f"可见：我方 {('、'.join(own) or '—')}；敌方 {('、'.join(enemy) or '—')}。"
        if score <= 0:
            parts = f"胜率 {maps['win'][hid] * 100:+.1f}pp / 配合 {maps['duo'][hid]:.2f} / 克制 {maps['counter'][hid]:.2f}"
            head = f"综合优先：{name}（当前可见信息无单一通道突出；{parts}）"
            detail = ctx + "该手由策略综合评分给出，缺少可归因的单一通道证据；不强行套用版本/关系理由。"
            return head, detail
        if channel == "win":
            label = "版本强势" if is_pick else "版本封锁"
            head = f"{label}：{name} D-1 赛事胜率增益 {score * 100:+.1f}pp（高于 {pct}% 合法候选）"
            detail = ctx + "该手主要由当前版本赛事胜率解释（P1 强度 / P6 补位通道）。"
        elif channel == "duo":
            label = "体系补完" if is_pick else "拆对手配合"
            head = f"{label}：{name} 与{'我方' if is_pick else '敌方'}已选配合指数 {score:.2f}（高于 {pct}% 合法候选）"
            detail = ctx + "该手主要由官方配合指数解释（P2 体系通道）。"
        elif channel == "counter":
            label = "克制针对" if is_pick else "保护阵容"
            head = f"{label}：{name} 对{'敌方' if is_pick else '我方'}已选克制指数 {score:.2f}（高于 {pct}% 合法候选）"
            detail = ctx + "该手主要由官方克制指数解释（P3 克制通道，历史一致性 0.887）。"
        elif channel == "binding":
            partner, lift = "", 0.0
            syn = [int(h) for h in state.picks("red" if side == "blue" else "blue")] \
                if not is_pick else [int(h) for h in state.picks(side)]
            for x, y, l in self.pairs:
                hpos = self.pos[hid]
                if (hpos == x and y in [self.pos[h] for h in syn if h in self.pos]) or \
                   (hpos == y and x in [self.pos[h] for h in syn if h in self.pos]):
                    partner, lift = self.names.get(self.hero_ids[y if hpos == x else x], ""), l
                    break
            label = "强绑定" if is_pick else "拆强绑定"
            head = f"{label}：{name} 与 {partner or '已选英雄'} 构成已验证绑定对（lift {lift:.1f}）"
            detail = ctx + "该手由历史 lift≥4 的强绑定 pair 解释（稀疏加成，非通用理由）。"
        else:
            banned = [int(h) for h in state.bans("red" if side == "blue" else "blue")]
            core = max(banned, key=lambda h: float(self.table.meta_pick_rate[self.pos[h]])) \
                if banned and all(h in self.pos for h in banned) else None
            core_name = self.names.get(core, "对手封掉的核心") if core is not None else "对手封掉的核心"
            head = f"替补核心：{name} 与 {core_name} 同分路、能力相似 {score:.2f}"
            detail = ctx + "该手主要由「被 ban 核心的角色 + 能力相似度」解释（P4 替代通道）。"
        return head, detail
