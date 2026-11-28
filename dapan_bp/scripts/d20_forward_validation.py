"""D20 · V3 阵容推荐的真·前向留白验证

测试段：peak_bp_fresh 2026-11-12～11-19（1,3xx 局）；训练段：更早。
对照：纯热度 vs V3 分阶段（前2手热度 / 第3手热度+分路 / 后2手分路+大盘组合）
      以及 pair_all / role_all / kpl_pair / hybrid。
统计：按局配对 bootstrap（2000 次）给出 Δ(V3-heat) 的 95%CI。
附带：大盘 pick/ban 漂移；执行数据上的弱胜负信号前向复现（11-06 切分）。

产物：dapan_bp/findings/D20_forward_validation.json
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
OUT = ROOT / "findings" / "D20_forward_validation.json"
RNG = np.random.default_rng(20261125)
TEST_FROM = pd.Timestamp("2026-11-12")
WIN_TEST_FROM = pd.Timestamp("2026-11-06")


def pair_counts(lineups: list[list[int]]) -> dict[tuple[int, int], int]:
    c: dict[tuple[int, int], int] = {}
    for lu in lineups:
        for a, b in combinations(sorted(set(lu)), 2):
            c[(a, b)] = c.get((a, b), 0) + 1
    return c


def main() -> None:
    out: dict = {"status": "D20_forward", "split": {
        "bp_train": "<2026-11-12", "bp_test": "2026-11-12..11-19",
        "win_train": "<2026-11-06", "win_test": "2026-11-06..11-10"},
        "boundary": [
            "daily snapshot ends 2026-11-09; test games 11-12..11-19 use a 3-10 day stale meta",
            "KPL pair table uses all 2026 games (weak transfer, not as-of)",
            "row order within game used as pick-order proxy",
            "descriptive only; no win-rate claim",
        ]}

    roles = pd.read_csv(KB / "hero_roles_133.csv")
    role_map = dict(zip(roles.hero_id.astype(int), roles.default_role.astype(str)))
    f = pd.read_parquet(DATA / "peak_bp_fresh.parquet")
    f["date"] = pd.to_datetime(f.date)
    games = f.groupby("game_key").agg(date=("date", "first"), win=("target_won", "first"))
    picks = f[f.kind == "pick"]
    teams = {(g, s): sub.hero_id.astype(int).tolist()
             for (g, s), sub in picks.groupby(["game_key", "team"])}
    ban_by_game = {g: set(sub.hero_id.astype(int))
                   for g, sub in f[f.kind == "ban"].groupby("game_key")}
    train_keys = [g for g in games.index if games.loc[g, "date"] < TEST_FROM]
    test_keys = [g for g in games.index if games.loc[g, "date"] >= TEST_FROM]
    pair_tr = pair_counts([v for (g, _), v in teams.items() if g in train_keys])

    kpl = pd.read_parquet(DATA / "games.parquet")
    kpl = kpl[kpl.date.astype(str).str.startswith("2026")]
    kpl_lu = [list(map(int, lst)) for c in ("picks_blue", "picks_red") for lst in kpl[c]]
    pair_kpl = pair_counts(kpl_lu)

    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily.date)
    peak = daily[daily.bracket == "巅峰千强"].sort_values("date")
    ds = peak.date.values
    dates = sorted(games.date.unique())
    asof = {}
    for dt in dates:
        pos = np.searchsorted(ds, np.datetime64(dt), side="left")
        h = peak.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
        asof[dt] = h[["heat", "win_rate", "ban_rate"]].astype(float)
    heroes = np.array(sorted(asof[dates[0]].index.astype(int)))

    strategies = ["heat", "stage_v3", "pair_all", "role_all", "kpl_pair", "hybrid"]
    agg = {s: {"top1": 0, "top3": 0, "n": 0, "r5": 0, "r10": 0, "n2": 0} for s in strategies}
    per_pos = {s: {i: [0, 0] for i in range(5)} for s in strategies}
    per_game = {s: {} for s in strategies}

    for gk in test_keys:
        h = asof[games.loc[gk, "date"]].reindex(heroes)
        heat_all = h.heat.fillna(0).to_numpy()
        ban_all = h.ban_rate.fillna(0).to_numpy()
        bs = ban_by_game.get(gk, set())
        pgt = {s: 0 for s in strategies}
        cnt = 0
        for side in ("blue", "red"):
            v = teams.get((gk, side))
            if not v or len(v) != 5:
                continue
            used = set(bs)
            for i, actual in enumerate(v):
                cnt += 1
                pool = np.array([x for x in heroes if x not in used])
                hv = h.reindex(pool)
                heat = hv.heat.fillna(0).to_numpy()
                ban = hv.ban_rate.fillna(0).to_numpy()
                mc = np.array([sum(pair_tr.get((min(a, x), max(a, x)), 0)
                                   for a in used if a in bs or a in v[:i]) for x in pool],
                              dtype=float)
                kpc = np.array([sum(pair_kpl.get((min(a, x), max(a, x)), 0)
                                    for a in used if a in bs or a in v[:i]) for x in pool],
                               dtype=float)
                known_roles = {role_map.get(int(a), "unknown") for a in used if a not in bs}
                need = np.array([int(role_map.get(int(x), "unknown") not in known_roles)
                                 for x in pool])
                hn = heat / (heat.max() + 1e-9)
                mn = np.log1p(mc) / (np.log1p(mc).max() + 1e-9)
                kn = np.log1p(kpc) / (np.log1p(kpc).max() + 1e-9)
                def z(a):
                    sd = a.std()
                    return (a - a.mean()) / sd if sd > 0 else np.zeros_like(a)
                sc = {
                    "heat": heat,
                    "stage_v3": hn if i < 2 else (hn + need if i == 2 else (need + mn)),
                    "pair_all": mn,
                    "role_all": need + hn,
                    "kpl_pair": kn,
                    "hybrid": z(heat) + z(ban) + z(mn) + need,
                }
                for s, vals in sc.items():
                    order = pool[np.argsort(-vals, kind="stable")]
                    a = agg[s]
                    a["top1"] += int(actual == order[0])
                    a["top3"] += int(actual in order[:3])
                    a["n"] += 1
                    pp = per_pos[s][i]
                    pp[0] += int(actual in order[:3]); pp[1] += 1
                    pgt[s] += int(actual in order[:3])
                if i == 2:
                    target = set(v[3:])
                    for s, vals in sc.items():
                        order = pool[np.argsort(-vals, kind="stable")]
                        agg[s]["r5"] += int(target <= set(order[:5].tolist()))
                        agg[s]["r10"] += int(target <= set(order[:10].tolist()))
                        agg[s]["n2"] += 1
                used.add(actual)
        for s in strategies:
            per_game[s][gk] = pgt[s] / max(1, cnt)  # top-3 命中率(0-1)

    n = agg["heat"]["n"]
    out["A_forward_agreement"] = {
        "test_games": len(test_keys), "decisions": n,
        "top1": {s: round(agg[s]["top1"] / agg[s]["n"], 4) for s in strategies},
        "top3": {s: round(agg[s]["top3"] / agg[s]["n"], 4) for s in strategies},
        "set_recall5_last2": {s: round(agg[s]["r5"] / agg[s]["n2"], 4) for s in strategies},
        "set_recall10_last2": {s: round(agg[s]["r10"] / agg[s]["n2"], 4) for s in strategies},
        "top3_by_position": {s: {f"pick_{i+1}": round(per_pos[s][i][0] / per_pos[s][i][1], 4)
                                 for i in range(5)} for s in strategies},
    }
    # paired bootstrap by game: V3 - heat
    games_arr = np.array(test_keys, dtype=object)
    d = np.array([per_game["stage_v3"][g] - per_game["heat"][g] for g in games_arr])
    boots = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    out["A_forward_agreement"]["paired_delta_v3_minus_heat_top3"] = {
        "mean": round(float(d.mean()), 4),
        "ci95": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])],
        "pct_games_better": round(float((d > 0).mean()), 4)}

    # drift train vs test (observed pick/ban frequencies)
    def freq(keys, kind):
        sub = f[(f.game_key.isin(keys)) & (f.kind == kind)]
        return sub.hero_id.value_counts()
    pt, pte = freq(train_keys, "pick"), freq(test_keys, "pick")
    bt, bte = freq(train_keys, "ban"), freq(test_keys, "ban")
    common_p = sorted(set(pt.index) & set(pte.index))
    common_b = sorted(set(bt.index) & set(bte.index))
    out["B_drift"] = {
        "pick_spearman": round(float(pt.reindex(common_p).corr(pte.reindex(common_p),
                                                               method="spearman")), 4),
        "ban_spearman": round(float(bt.reindex(common_b).corr(bte.reindex(common_b),
                                                              method="spearman")), 4),
        "pick_top20_jaccard": round(len(set(pt.head(20).index) & set(pte.head(20).index)) / 20, 4),
        "ban_top20_jaccard": round(len(set(bt.head(20).index) & set(bte.head(20).index)) / 20, 4),
        "test_days_meta_stale": "daily ranking ends 11-09; test 11-12..11-19",
    }

    # win signal forward check (execution data, 11-06 split)
    r = pd.read_parquet(DATA / "camp_player_roles.parquet")
    r = r[r.groupby("game_key").game_key.transform("size") == 10].copy()
    r["date"] = pd.to_datetime("2026-" + r.event_time.astype(str).str[:10], errors="coerce")
    scores, labels = [], []
    for g, sub in r.groupby("game_key"):
        if sub.date.iloc[0] < WIN_TEST_FROM:
            continue
        pos = np.searchsorted(ds, np.datetime64(sub.date.iloc[0]), side="left")
        tbl = peak.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
        wr = tbl.win_rate.astype(float)
        b = sub[sub.team == "blue"].hero_id.astype(int).tolist()
        rr = sub[sub.team == "red"].hero_id.astype(int).tolist()
        scores.append(float(wr.reindex(b).fillna(0.5).sum() - wr.reindex(rr).fillna(0.5).sum()))
        labels.append(int(sub[sub.team == "blue"].won.iloc[0]))
    if len(set(labels)) > 1:
        y = np.array(labels)
        a = roc_auc_score(y, scores)
        bs = []
        for _ in range(1000):
            idx = RNG.integers(0, len(y), len(y))
            if len(set(y[idx])) < 2:
                continue
            bs.append(roc_auc_score(y[idx], np.array(scores)[idx]))
        out["C_win_signal_forward"] = {
            "test_games": len(labels), "auc": round(float(a), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
            "verdict": "CI跨0.5=未复现；CI不跨=弱假设获前向支持（仍不可宣称胜率收益）"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
