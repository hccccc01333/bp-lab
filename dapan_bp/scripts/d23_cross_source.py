"""D23 · 跨数据源 / 跨分段检查（只做研究）

A. 用 player_bp_peak 的真实 global_order 验证"行序=BP手序"的假设，并在该独立抓包上重跑 V3 vs 热度
B. 用 tyzy_public_games（589 局、11-14～11-19 独立来源）验证后两手补全策略的跨源泛化
C. 用 camp_hero_rank_app 的 4 个分段榜单量化"巅峰共识"迁移到其它分段的程度

产物：dapan_bp/findings/D23_cross_source.json
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DATA_ROOT = Path(__file__).resolve().parents[2].parent / "data" / "processed"
KB = ROOT / "data" / "kb"
DAILY = ROOT.parent / "data" / "processed" / "91m" / "hero_daily.parquet"
OUT = ROOT / "findings" / "D23_cross_source.json"
RNG = np.random.default_rng(20261125)


def pair_counts(lineups):
    c = {}
    for lu in lineups:
        for a, b in combinations(sorted(set(int(x) for x in lu)), 2):
            c[(a, b)] = c.get((a, b), 0) + 1
    return c


def asof_table(sub, dt):
    ds = sub.date.values
    pos = np.searchsorted(ds, np.datetime64(dt), side="left")
    h = sub.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
    return h[["heat", "ban_rate", "win_rate"]].astype(float)


def jac(a, b):
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 4) if a or b else 0.0


def main() -> None:
    out: dict = {"status": "D23_exploratory", "boundary": [
        "player_bp_peak and tyzy_public_games are independent captures but still peak games",
        "tyzy data has no bans and no explicit pick order; row order used",
        "camp_hero_rank_app is a 2026-11-07 snapshot with n_obs=1; descriptive only",
        "no non-peak game-level data exists in repo; cross-segment transfer cannot be validated on outcomes",
    ]}
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily.date)
    peak = daily[daily.bracket == "巅峰千强"].sort_values("date")
    ds = peak.date.values
    roles = pd.read_csv(KB / "hero_roles_133.csv")
    role_map = dict(zip(roles.hero_id.astype(int), roles.default_role.astype(str)))
    cache = {}

    def tbl(dt):
        k = str(dt)
        if k not in cache:
            cache[k] = asof_table(peak, dt)
        return cache[k]

    # ---- A. player_bp_peak：真实手序验证 + V3 vs heat ----
    p = pd.read_parquet(DATA / "player_bp_peak.parquet")
    p["date"] = pd.to_datetime(p.dtEventTime, unit="s")
    games = {}
    for (g, bi), sub in p.groupby(["gameSeq", "battle_index"]):
        s = sub.sort_values("global_order")
        games[(g, bi)] = {"date": s.date.iloc[0],
                          "picks": {(t, k): v.hero_id.astype(int).tolist()
                                    for (t, k), v in s[s.kind == "pick"].groupby(["team", "kind"])},
                          "bans": set(s[s.kind == "ban"].hero_id.astype(int))}
    mono = []
    for (g, bi), sub in p.groupby(["gameSeq", "battle_index"]):
        mono.append(bool(sub.sort_values("global_order").index.is_monotonic_increasing))
    out["A_true_order"] = {"games": len(games),
                           "file_rows_already_sorted_by_global_order": round(float(np.mean(mono)), 4)}
    # 巅峰赛手序模式：pick1 / pick2 的 global_order 分布
    pat = {}
    for (g, bi), sub in p.groupby(["gameSeq", "battle_index"]):
        pk = sub[sub.kind == "pick"]
        for side, s in pk.groupby("team"):
            pat[tuple(sorted(s.global_order.tolist()))] = pat.get(tuple(sorted(s.global_order.tolist())), 0) + 1
    out["A_true_order"]["pick_global_order_patterns"] = [
        {"orders": list(k), "games": v} for k, v in sorted(pat.items(), key=lambda x: -x[1])[:5]]

    cut = pd.Timestamp("2026-11-06")
    tr_keys = [k for k, v in games.items() if v["date"] < cut]
    te_keys = [k for k, v in games.items() if v["date"] >= cut]
    pair_tr = pair_counts([v for k in tr_keys for v in games[k]["picks"].values()])
    agg = {s: [0, 0] for s in ("heat", "stage_v3", "role_fill", "pair_all")}
    pos = {"heat": {i: [0, 0] for i in range(5)}, "stage_v3": {i: [0, 0] for i in range(5)}}
    for k in te_keys:
        g = games[k]
        h = tbl(g["date"])
        heroes = np.array(sorted(h.index.astype(int)))
        for side in ("blue", "red"):
            v = g["picks"].get((side, "pick"))
            if not v or len(v) != 5:
                continue
            used = set(g["bans"])
            for i, actual in enumerate(v):
                pool = np.array([x for x in heroes if x not in used])
                hv = h.reindex(pool)
                heat = hv.heat.fillna(0).to_numpy()
                pair = np.array([sum(pair_tr.get((min(a, x), max(a, x)), 0)
                                     for a in used) for x in pool], dtype=float)
                need = np.array([int(role_map.get(int(x), "unknown") not in
                                     {role_map.get(int(a), "unknown") for a in used if a not in g["bans"]})
                                 for x in pool])
                hn = heat / (heat.max() + 1e-9)
                pn = np.log1p(pair) / (np.log1p(pair).max() + 1e-9)
                sc = {"heat": heat,
                      "stage_v3": hn if i < 2 else (hn + need if i == 2 else need + pn),
                      "role_fill": need + hn, "pair_all": pn}
                for s, vals in sc.items():
                    order = pool[np.argsort(-vals, kind="stable")]
                    agg[s][0] += int(actual in order[:3]); agg[s][1] += 1
                    if s in pos:
                        pos[s][i][0] += int(actual in order[:3]); pos[s][i][1] += 1
                used.add(actual)
    out["A_independent_forward"] = {
        "train_games": len(tr_keys), "test_games": len(te_keys),
        "top3_by_strategy": {s: round(a[0] / a[1], 4) for s, a in agg.items()},
        "top3_by_position": {s: {f"pick_{i+1}": round(pos[s][i][0] / pos[s][i][1], 4)
                                 for i in range(5)} for s in pos},
    }

    # ---- B. tyzy_public_games 独立来源 ----
    t = pd.read_parquet(DATA_ROOT / "tyzy_public_games.parquet")
    t["date"] = pd.to_datetime("2026-" + t.date.astype(str), errors="coerce")
    lu_all = []
    for col in ("camp1_heroes", "camp2_heroes"):
        for x in t[col]:
            lu_all.append([int(h) for h in np.asarray(x)])
    pair_t = pair_counts(lu_all)
    b_agg = {s: [0, 0, 0, 0] for s in ("heat", "pair_all", "role_fill", "hybrid")}  # top3,r5,r10,n
    pos_diag = {i: [0, 0] for i in range(5)}  # 该来源数组位置是否真是 pick 手序
    for _, row in t.iterrows():
        h = tbl(row.date)
        heroes = np.array(sorted(h.index.astype(int)))
        for col in ("camp1_heroes", "camp2_heroes"):
            v = [int(x) for x in np.asarray(row[col])]
            if len(v) != 5:
                continue
            known, target = set(v[:3]), set(v[3:])
            pool = np.array([x for x in heroes if x not in known])
            if not target <= set(pool.tolist()):
                continue
            # 诊断：该来源的数组顺序是否像真实 pick 手序
            for j in range(5):
                known_j = set(v[:j])
                pool_j = np.array([x for x in heroes if x not in known_j])
                sc_j = h.reindex(pool_j).heat.fillna(0).to_numpy()
                ord_j = pool_j[np.argsort(-sc_j, kind="stable")]
                pos_diag[j][0] += int(v[j] in ord_j[:3]); pos_diag[j][1] += 1
            hv = h.reindex(pool)
            heat = hv.heat.fillna(0).to_numpy()
            pair = np.array([sum(pair_t.get((min(a, x), max(a, x)), 0)
                                 for a in known) for x in pool], dtype=float)
            need = np.array([int(role_map.get(int(x), "unknown") not in
                                 {role_map.get(int(a), "unknown") for a in known}) for x in pool])
            hn = heat / (heat.max() + 1e-9)
            pn = np.log1p(pair) / (np.log1p(pair).max() + 1e-9)
            sc = {"heat": hn, "pair_all": pn, "role_fill": need + hn,
                  "hybrid": hn + pn + need}
            for s, vals in sc.items():
                order = pool[np.argsort(-vals, kind="stable")]
                a = b_agg[s]
                a[0] += int(v[3] in order[:3])
                a[1] += int(target <= set(order[:5].tolist()))
                a[2] += int(target <= set(order[:10].tolist()))
                a[3] += 1
    out["B_independent_source"] = {
        "games": len(t), "decisions": b_agg["heat"][3],
        "next_top3": {s: round(a[0] / a[3], 4) for s, a in b_agg.items()},
        "set_recall5": {s: round(a[1] / a[3], 4) for s, a in b_agg.items()},
        "set_recall10": {s: round(a[2] / a[3], 4) for s, a in b_agg.items()},
        "heat_top3_by_array_position": {f"pos_{j+1}": round(pos_diag[j][0] / pos_diag[j][1], 4)
                                         for j in range(5)},
        "note": "no bans, no explicit order; pair counts from this same 589-game set (post-hoc, not independent); array order appears NOT to be pick order (see position diagnostic)",
    }

    # ---- C. 分段共识迁移 ----
    a = pd.read_parquet(DATA_ROOT / "camp_hero_rank_app.parquet")
    segs = {}
    for s, sub in a.groupby("segment"):
        segs[s] = {"top10_pick": set(sub.nlargest(10, "pick_rate").hero_name),
                   "top10_ban": set(sub.nlargest(10, "ban_rate").hero_name),
                   "tier": dict(zip(sub.hero_name, sub.tier))}
    if "peak" in segs:
        c_res = {}
        for s, d in segs.items():
            if s == "peak":
                continue
            common = set(d["tier"]) & set(segs["peak"]["tier"])
            c_res[s] = {
                "top10_pick_jaccard_vs_peak": jac(d["top10_pick"], segs["peak"]["top10_pick"]),
                "top10_ban_jaccard_vs_peak": jac(d["top10_ban"], segs["peak"]["top10_ban"]),
                "tier_agreement_vs_peak": round(
                    float(np.mean([d["tier"][h] == segs["peak"]["tier"][h] for h in common])), 4),
                "n_common_heroes": len(common)}
        out["C_segment_consensus"] = c_res

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
