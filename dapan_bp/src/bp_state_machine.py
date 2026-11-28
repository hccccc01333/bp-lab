# -*- coding: utf-8 -*-
"""
大盘 BP 状态机（纯 Python，无第三方依赖）。

两种顺序：
  PEAK_3_2          巅峰千强 3+2：数据 100% 验证（见 scripts/d6_order.py）
                    ban1 蓝先 3+3 → pick1 1-2-2-1(蓝先) → ban2 红先 2+2 → pick2 1-2-1(红先)
  RANKED_SIMUL_BAN5 排位 同时ban5：按 CONSTITUTION.md 规格实现，**未经数据验证**
                    （数据中无排位对局，pvpType/battleType 恒为巅峰）

合法掩码：用 Python int 位图表示英雄全集，bit i 对应 universe[i]；
legal_mask() 返回所有未被 ban/pick 的英雄位。O(1) 位运算判定。
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

class Mode(str, Enum):
    PEAK_3_2 = "peak_3_2"
    RANKED_SIMUL_BAN5 = "ranked_simul_ban5"

class IllegalAction(ValueError):
    """非法 BP 动作：英雄已用 / 不在全集 / 越权队伍 / 阶段不符。"""

@dataclass(frozen=True)
class Step:
    index: int
    phase: str        # ban1 / pick1 / ban2 / pick2 / ban_all
    team: str         # blue / red / both（同时 ban）
    kind: str         # ban / pick
    team_order: int   # 该队累计序号 0..4；-1=不适用


# ── 数据验证的巅峰 3+2 模板（global_order 0..19）──────────────────────────────
PEAK_TEMPLATE: tuple[Step, ...] = (
    Step(0,  "ban1",  "blue", "ban",  0),
    Step(1,  "ban1",  "red",  "ban",  0),
    Step(2,  "ban1",  "blue", "ban",  1),
    Step(3,  "ban1",  "red",  "ban",  1),
    Step(4,  "ban1",  "blue", "ban",  2),
    Step(5,  "ban1",  "red",  "ban",  2),
    Step(6,  "pick1", "blue", "pick", 0),
    Step(7,  "pick1", "red",  "pick", 0),
    Step(8,  "pick1", "red",  "pick", 1),
    Step(9,  "pick1", "blue", "pick", 1),
    Step(10, "pick1", "blue", "pick", 2),
    Step(11, "pick1", "red",  "pick", 2),
    Step(12, "ban2",  "red",  "ban",  3),   # 红先手（数据确认）
    Step(13, "ban2",  "blue", "ban",  3),
    Step(14, "ban2",  "red",  "ban",  4),
    Step(15, "ban2",  "blue", "ban",  4),
    Step(16, "pick2", "red",  "pick", 3),   # 红先手（数据确认）
    Step(17, "pick2", "blue", "pick", 3),
    Step(18, "pick2", "blue", "pick", 4),
    Step(19, "pick2", "red",  "pick", 4),
)

# ── 排位同时 ban5（规格实现，非数据验证）────────────────────────────────────────
# 一个批量 ban 步：双方各 5 个 ban 同时提交；之后沿用同样的 10 手 pick 结构。
RANKED_PICK_TEMPLATE: tuple[Step, ...] = tuple(
    Step(i + 1, p.phase, p.team, "pick", p.team_order)
    for i, p in enumerate(s for s in PEAK_TEMPLATE if s.kind == "pick")
)
RANKED_TEMPLATE: tuple[Step, ...] = (
    Step(0, "ban_all", "both", "ban", -1),
) + RANKED_PICK_TEMPLATE

TEMPLATES = {Mode.PEAK_3_2: PEAK_TEMPLATE, Mode.RANKED_SIMUL_BAN5: RANKED_TEMPLATE}


class BPStateMachine:
    """不可变步序 + 可变状态的 BP 状态机。"""

    def __init__(self, mode: Mode | str = Mode.PEAK_3_2,
                 hero_universe: Sequence[int] | None = None,
                 allow_duplicate_bans: bool = False):
        """
        allow_duplicate_bans: 真实数据里 2/2,978 局(0.07%)出现同一英雄被两队各 ban 一次
        （peak/fresh 两套数据一致）。默认 False 为 BP 语义严格模式；
        回放真实数据时设 True：ban 步允许重 ban 已 ban 英雄，但 pick 步仍禁止。
        """
        self.mode = Mode(mode)
        self.allow_duplicate_bans = bool(allow_duplicate_bans)
        self.template = TEMPLATES[self.mode]
        if hero_universe is None:
            hero_universe = range(105, 586)  # 数据中英雄 id 范围
        self.universe: tuple[int, ...] = tuple(sorted(set(int(h) for h in hero_universe)))
        if len(self.universe) != len(hero_universe):
            raise ValueError("hero_universe 含重复英雄")
        self.hero_bit = {h: 1 << i for i, h in enumerate(self.universe)}
        self.full_mask = (1 << len(self.universe)) - 1
        self.reset()

    # ── 状态 ────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.step_idx = 0
        self.used_mask = 0
        self.bans: dict[str, list[int]] = {"blue": [], "red": []}
        self.picks: dict[str, list[int]] = {"blue": [], "red": []}
        self.history: list[tuple[Step, tuple[int, ...] | int]] = []

    @property
    def current_step(self) -> Step | None:
        return self.template[self.step_idx] if self.step_idx < len(self.template) else None

    @property
    def done(self) -> bool:
        return self.step_idx >= len(self.template)

    def is_complete(self) -> bool:
        return self.done

    def legal_mask(self) -> int:
        """当前未被 ban/pick 的英雄位图；若已结束返回 0。"""
        return 0 if self.done else self.full_mask & ~self.used_mask

    def legal_heroes(self) -> list[int]:
        m = self.legal_mask()
        return [h for h in self.universe if m & self.hero_bit[h]]

    def is_legal(self, hero_id: int) -> bool:
        if self.done:
            return False
        bit = self.hero_bit.get(int(hero_id))
        if bit is None:
            return False
        if self.legal_mask() & bit:
            return True
        # 唯一例外：对手已 ban 的英雄，在允许重复 ban 的模式下的 ban 步
        s = self.current_step
        return bool(self.allow_duplicate_bans and s is not None and s.kind == "ban"
                    and int(hero_id) in self.bans["blue"] + self.bans["red"])

    def current_team(self) -> str | None:
        s = self.current_step
        return s.team if s else None

    # ── 动作 ────────────────────────────────────────────────────────────────
    def apply(self, hero_id: int, team: str | None = None) -> Step:
        """执行单手 ban/pick。返回被执行的 Step。team 若给出必须与当前步一致。"""
        s = self.current_step
        if s is None:
            raise IllegalAction("BP 已结束")
        if s.team == "both":
            raise IllegalAction("当前是同时 ban 步，请用 apply_simultaneous_bans()")
        if team is not None and team != s.team:
            raise IllegalAction(f"当前应由 {s.team} 行动，收到 {team}")
        bit = self.hero_bit.get(int(hero_id))
        if bit is None:
            raise IllegalAction(f"英雄 {hero_id} 不在全集")
        if self.used_mask & bit:
            # 真实数据存在极少数"同一英雄被两队各 ban 一次"，见 allow_duplicate_bans 注释
            if not (self.allow_duplicate_bans and s.kind == "ban"
                    and int(hero_id) in self.bans["blue"] + self.bans["red"]):
                raise IllegalAction(f"英雄 {hero_id} 已被 ban/pick")
        self.used_mask |= bit
        (self.bans if s.kind == "ban" else self.picks)[s.team].append(int(hero_id))
        self.history.append((s, int(hero_id)))
        self.step_idx += 1
        return s

    def apply_simultaneous_bans(self, bans_blue: Iterable[int], bans_red: Iterable[int]) -> Step:
        """排位同时 ban5：双方各提交 5 个 ban，无先后。"""
        s = self.current_step
        if s is None or s.team != "both" or s.kind != "ban":
            raise IllegalAction("当前不是同时 ban 阶段")
        bb = [int(h) for h in bans_blue]; br = [int(h) for h in bans_red]
        if len(bb) != 5 or len(br) != 5:
            raise IllegalAction("双方必须各 ban 5 个英雄")
        if len(set(bb)) != 5 or len(set(br)) != 5 or set(bb) & set(br):
            raise IllegalAction("ban 列表内不可重复，双方不可 ban 同一英雄")
        bits = [self.hero_bit.get(h) for h in bb + br]
        if any(b is None for b in bits):
            raise IllegalAction("有英雄不在全集")
        if any(self.used_mask & b for b in bits):
            raise IllegalAction("有英雄已被使用")
        for b in bits:
            self.used_mask |= b
        self.bans["blue"].extend(bb); self.bans["red"].extend(br)
        self.history.append((s, (tuple(bb), tuple(br))))
        self.step_idx += 1
        return s

    # ── 校验 ────────────────────────────────────────────────────────────────
    def summary(self) -> dict:
        return {
            "mode": self.mode.value,
            "steps_total": len(self.template),
            "steps_done": self.step_idx,
            "complete": self.done,
            "bans_blue": len(self.bans["blue"]), "bans_red": len(self.bans["red"]),
            "picks_blue": len(self.picks["blue"]), "picks_red": len(self.picks["red"]),
            "remaining_legal": len(self.legal_heroes()),
        }

    def __repr__(self) -> str:
        return f"BPStateMachine({self.mode.value}, step={self.step_idx}/{len(self.template)})"


def verify_template(mode: Mode | str, universe: Sequence[int] | None = None) -> dict:
    """用最简贪心走一遍模板，验证流程自洽（非法即抛异常）。"""
    sm = BPStateMachine(mode, universe)
    seq = [h for h in (sm.universe)]
    k = 0
    while not sm.done:
        s = sm.current_step
        if s.team == "both":
            sm.apply_simultaneous_bans(seq[k:k+5], seq[k+5:k+10]); k += 10
        else:
            sm.apply(seq[k]); k += 1
    return sm.summary()
