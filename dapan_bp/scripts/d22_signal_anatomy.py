"""D22 · 弱胜率信号的解剖 + 大众阵容的"核心+补位"结构 + 分段取数敏感性

A. 0.57 的 as-of 胜率信号来自哪里：分分段、shrink、去头部英雄、前3手、标签置换控制、十分位校准
B. 大众阵容是否"核心+补位"：Top-K 热度英雄覆盖、完整阵容重复率、Top 组合覆盖率
C. 目标分段取数敏感性：把前两手的 heat 换成各分段 as-of ban_rate，前向 Top3 对比

产物：dapan_bp/findings/D22_signal_anatomy.json
纯离线研究，不因果、不产品化。
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "kb"
DAILY = ROOT.parent / "data" / "processed" / "91m" / "hero_daily.parquet"
OUT = ROOT / "findings" / "D22_signal_anatomy.json"
RNG = np.random.default_rng(20261125)
BRACKETS = ["巅峰千强", "顶端排位", "全分段", "1350+", "赛事"]
TEST_FROM = pd.Timestamp("2026-11-12")
WIN_TEST_FROM = pd.Timestamp("2026-11-06")


def pair_counts(lineups):
    c = {}
    for lu in lineups:
        for a, b in combinations(sorted(set(lu)), 2):
            c[(a, b)] = c.get((a, b), 0) + 1
    return c


_CACHE = {}


def asof_table(sub, dt):
    key = (id(sub), str(dt))
    if key in _CACHE:
        return _CACHE[key]
    ds = sub.date.values
    pos = np.searchsorted(ds, np.datetime64(dt), side="left")
    h = sub.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
    _CACHE[key] = h[["win_rate", "pick_rate", "ban_rate", "heat"]].astype(float)
    return _CACHE[key]


def bootstrap_auc(y, s, n=500):
    y = np.asarray(y); s = np.asarray(s)
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, len(y), len(y))
        if len(set(y[idx])) > 1:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5])]


def main() -> None:
    out: dict = {"status": "D22_exploratory", "boundary": [
        "offline only; no randomization, no causal claim",
        "daily snapshot ends 2026-11-09; forward games use stale meta",
        "execution rows lack pick order; 'first3' uses first three rows per team",
    ]}
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily.date)
    by_br = {b: daily[daily.bracket == b].sort_values("date") for b in BRACKETS}
    roles = pd.read_csv(KB / "hero_roles_133.csv")
    role_map = dict(zip(roles.hero_id.astype(int), roles.default_role.astype(str)))

    # ---- A. 胜率信号解剖（执行数据 11-06 后）----
    r = pd.read_parquet(DATA / "camp_player_roles.parquet")
    r = r[r.groupby("game_key").game_key.transform("size") == 10].copy()
    r["date"] = pd.to_datetime("2026-" + r.event_time.astype(str).str[:10], errors="coerce")
    res = {b: {"raw": [], "shrunk": [], "no_top5": [], "first3": []} for b in BRACKETS}
    labels = []
    top5 = set()
    for g, sub in r.groupby("game_key"):
        dt = sub.date.iloc[0]
        if dt < WIN_TEST_FROM:
            continue
        b = sub[sub.team == "blue"].hero_id.astype(int).tolist()
        rr = sub[sub.team == "red"].hero_id.astype(int).tolist()
        y = int(sub[sub.team == "blue"].won.iloc[0])
        labels.append(y)
        for br in BRACKETS:
            h = asof_table(by_br[br], dt)
            wr, heat = h.win_rate.astype(float), h.heat.astype(float)
            raw = float(wr.reindex(b).fillna(0.5).sum() - wr.reindex(rr).fillna(0.5).sum())
            # shrink toward 0.5 by heat (proxy for sample size)
            w = heat.reindex(b + rr).fillna(0).to_numpy()
            w = 0.3 + 0.7 * w / (w.max() + 1e-9)
            sh = float(((wr.reindex(b).fillna(0.5).to_numpy() - 0.5) * w[:5]).sum()
                       - ((wr.reindex(rr).fillna(0.5).to_numpy() - 0.5) * w[5:]).sum())
            def ex(ids):
                return [x for x in ids if x not in top5]
            nt = float(wr.reindex(ex(b)).fillna(0.5).sum() - wr.reindex(ex(rr)).fillna(0.5).sum())
            f3 = float(wr.reindex(b[:3]).fillna(0.5).sum() - wr.reindex(rr[:3]).fillna(0.5).sum())
            res[br]["raw"].append(raw); res[br]["shrunk"].append(sh)
            res[br]["no_top5"].append(nt); res[br]["first3"].append(f3)
        if len(top5) == 0:
            top5 = set(asof_table(by_br["巅峰千强"], dt).heat.nlargest(5).index.astype(int))
    y = np.array(labels)
    out["A_win_signal"] = {
        "test_games": len(y),
        "by_bracket": {br: {k: {"auc": round(float(roc_auc_score(y, v)), 4),
                                 "ci95": bootstrap_auc(y, v)}
                            for k, v in d.items()} for br, d in res.items()},
    }
    # label-permutation negative control (shuffle team assignment of heroes within game)
    ctrl = []
    for g, sub in r.groupby("game_key"):
        dt = sub.date.iloc[0]
        if dt < WIN_TEST_FROM:
            continue
        ids = sub.hero_id.astype(int).tolist()
        h = asof_table(by_br["巅峰千强"], dt).win_rate.astype(float)
        perm = RNG.permutation(ids)
        ctrl.append(float(h.reindex(perm[:5]).fillna(0.5).sum()
                          - h.reindex(perm[5:]).fillna(0.5).sum()))
    out["A_win_signal"]["negative_control_shuffled_teams_auc"] = round(
        float(roc_auc_score(y, ctrl)), 4)

    # ---- B. 大众阵容结构 ----
    f = pd.read_parquet(DATA / "peak_bp_fresh.parquet")
    f["date"] = pd.to_datetime(f.date)
    games = f.groupby("game_key").agg(date=("date", "first"))
    picks = f[f.kind == "pick"]
    teams = {(g, s): sub.hero_id.astype(int).tolist()
             for (g, s), sub in picks.groupby(["game_key", "team"])}
    lineups = list(teams.values())
    hs = {}
    for gk in games.index:
        hs[gk] = asof_table(by_br["巅峰千强"], games.loc[gk, "date"]).heat.astype(float)
    heroes = np.array(sorted(asof_table(by_br["巅峰千强"], pd.Timestamp("2026-11-19")).index.astype(int)))
    topK = {k: set(hs[games.index[0]].nlargest(k).index.astype(int)) for k in (5, 10, 20)}
    cov = {k: [] for k in topK}
    set_count: dict[tuple, int] = {}
    for (gk, _), lu in teams.items():
        for k, s in topK.items():
            cov[k].append(len(set(lu) & s))
        key = tuple(sorted(lu))
        set_count[key] = set_count.get(key, 0) + 1
    n_lu = len(lineups)
    pc = pair_counts(lineups)
    top20p = sorted(pc, key=pc.get, reverse=True)[:20]
    out["B_lineup_structure"] = {
        "n_lineups": n_lu,
        "mean_topK_heroes_per_lineup": {f"top{k}": round(float(np.mean(v)), 3)
                                        for k, v in cov.items()},
        "random_expectation": {f"top{k}": round(5 * k / len(heroes), 3) for k in topK},
        "distinct_lineups": len(set_count),
        "lineups_repeated_ge2": sum(1 for c in set_count.values() if c >= 2),
        "max_lineup_repeat": max(set_count.values()),
        "pct_games_with_repeated_lineup": round(
            sum(c for c in set_count.values() if c >= 2) / n_lu, 4),
        "pct_lineups_with_top20_pair": round(
            float(np.mean([any((min(a, b), max(a, b)) in top20p
                               for a, b in combinations(lu, 2)) for lu in lineups])), 4),
    }

    # ---- C. 分段取数敏感性：前两手用各分段 ban_rate 代替 heat（前向）----
    test_keys = [g for g in games.index if games.loc[g, "date"] >= TEST_FROM]
    pair_tr = pair_counts([v for (g, _), v in teams.items()
                           if games.loc[g, "date"] < TEST_FROM])
    sens = {b: [0, 0] for b in BRACKETS + ["heat_global"]}
    for gk in test_keys:
        dt = games.loc[gk, "date"]
        tables = {b: asof_table(by_br[b], dt) for b in BRACKETS}
        heroes_g = np.array(sorted(tables["巅峰千强"].index.astype(int)))
        for side in ("blue", "red"):
            v = teams.get((gk, side))
            if not v or len(v) != 5:
                continue
            used = set(f[(f.game_key == gk) & (f.kind == "ban")].hero_id.astype(int))
            for i, actual in enumerate(v[:2]):  # 只看前两手
                pool = np.array([h for h in heroes_g if h not in used])
                for br in BRACKETS + ["heat_global"]:
                    s = (tables[br].reindex(pool).ban_rate.fillna(0).to_numpy()
                         if br != "heat_global"
                         else tables["巅峰千强"].reindex(pool).heat.fillna(0).to_numpy())
                    order = pool[np.argsort(-s, kind="stable")]
                    sens[br][0] += int(actual in order[:3]); sens[br][1] += 1
                used.add(actual)
    out["C_bracket_sensitivity_first2_top3"] = {
        br: round(v[0] / v[1], 4) for br, v in sens.items()}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
