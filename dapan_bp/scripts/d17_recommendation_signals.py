"""D17 · 面向普通玩家的 BP 推荐：哪些约束是可观测、可优化的？

承接 D16：赛前胜率信号几乎为零（as-of AUC≈0.50），因此"推荐"不能承诺胜率收益。
本脚本检验三个**可优化约束**：分路完整性、英雄池遵循、池内熟悉度。

产物：dapan_bp/findings/D17_recommendation_signals.json
边界：描述性相关；不因果；不产品化。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "kb"
OUT = ROOT / "findings" / "D17_recommendation_signals.json"
RNG = np.random.default_rng(20261125)


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 4), round(float(c + h), 4)]


def main() -> None:
    out: dict = {"status": "D17_exploratory", "boundary": [
        "BP 数据无逐手执行者；执行数据无 BP 局 game_key，二者不互通",
        "玩家池只用本数据集内更早对局构造，绝大多数玩家只有 1 局 → 池子严重低估",
        "胜率差为描述性相关，受选择效应影响，不能当因果或推荐收益",
    ]}
    roles = pd.read_csv(KB / "hero_roles_133.csv")
    role_map = dict(zip(roles.hero_id.astype(int), roles.default_role.astype(str)))

    # ---- A. 分路完整性 vs 胜负（BP 局，双方各 5 pick）----
    f = pd.read_parquet(DATA / "peak_bp_fresh.parquet")
    picks = f[f.kind == "pick"]
    team = picks.groupby(["game_key", "team"]).hero_id.apply(list)
    role_n = team.apply(lambda hs: len({role_map.get(int(h), "unknown") for h in hs}))
    win = f.groupby("game_key").target_won.first()
    rows = []
    for gk, side in role_n.index:
        rows.append({"game_key": gk, "team": side, "role_n": int(role_n[(gk, side)]),
                     "won": int(win[gk])})
    t = pd.DataFrame(rows)
    cells = {}
    for rn, sub in t.groupby("role_n"):
        cells[str(rn)] = {"n": len(sub), "win": round(float(sub.won.mean()), 4),
                          "ci95": wilson(int(sub.won.sum()), len(sub))}
    out["A_role_completeness"] = {
        "by_distinct_roles": cells,
        "note": "队伍 pick 覆盖的分路数 vs 胜率；若 5 路 > 4 路，则补位是可优化约束",
    }

    # ---- B/C. 英雄池遵循 / 池内熟悉度 vs 胜负（执行数据，as-of）----
    r = pd.read_parquet(DATA / "camp_player_roles.parquet")
    r = r[r.groupby("game_key").game_key.transform("size") == 10].copy()
    r["ts"] = pd.to_datetime("2026-" + r.event_time.astype(str),
                             format="%Y-%m-%d %H:%M", errors="coerce")
    r = r.sort_values(["player_hash", "ts", "game_key"])
    g = r.groupby("player_hash")
    r["prior_n"] = g.cumcount()
    r["prior_heroes"] = g.hero_id.apply(lambda s: s.shift(1).tolist()).reset_index(level=0, drop=True)
    # 注意：groupby.apply 后 index 对齐，显式重排
    def _norm(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            return [int(v) for v in x if not pd.isna(v)]
        return []

    r["prior_heroes"] = [_norm(x) for x in r.prior_heroes.tolist()]
    r["in_pool"] = [int(h in set(ph)) for h, ph in zip(r.hero_id, r.prior_heroes)]
    r["hero_seen"] = [int(sum(1 for x in ph if x == h)) for h, ph in zip(r.hero_id, r.prior_heroes)]
    obs = r[r.prior_n >= 1].copy()

    def table(col: str) -> dict:
        res = {}
        for val, sub in obs.groupby(col):
            key = str(val)
            res[key] = {"n": len(sub), "win": round(float(sub.won.mean()), 4),
                        "ci95": wilson(int(sub.won.sum()), len(sub))}
        return res

    out["B_pool_adherence"] = {
        "observations_with_prior": len(obs),
        "in_pool_rate": round(float(obs.in_pool.mean()), 4),
        "by_in_pool": table("in_pool"),
        "by_hero_seen": table("hero_seen"),
        "note": "in_pool=当前英雄是否出现在该玩家更早的对局中；不是'本人熟练度'的完整测量",
    }

    # D. 池覆盖：若把玩家更早用过的英雄当作候选，能覆盖本局选择的比例
    out["D_top1_recommend_coverage"] = {
        "players_with_prior": int(obs.player_hash.nunique()),
        "coverage_of_actual_pick_by_prior_pool": round(
            float(obs.groupby("player_hash").in_pool.mean().mean()), 4),
        "note": "对有历史的玩家，'历史用过'能覆盖本局实际选择的比例；低=个人池不可只用历史",
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
