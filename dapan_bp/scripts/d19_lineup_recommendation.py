"""D19 · 普通玩家"整阵容"推荐：结构对照 + 胜负信号 + 阵容补全策略横评

A. 大众阵容 vs KPL 阵容：分路结构、高频组合、模板化程度的差异
B. 阵容层面是否有胜负信号：as-of 英雄胜率/热度/组合lift/分路完整性 → AUC（时间留出）
C. 阵容补全策略横评：给定前 3 手，预测后 2 手（Top5/Top10 set recall、下一手 Top1/Top3）

产物：dapan_bp/findings/D19_lineup_recommendation.json
边界：描述性、不因果；KPL 组合表在时间留出里只作弱迁移对照。
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "kb"
DAILY = ROOT.parent / "data" / "processed" / "91m" / "hero_daily.parquet"
OUT = ROOT / "findings" / "D19_lineup_recommendation.json"
RNG = np.random.default_rng(20261125)


def lineup_pairs(lineups: list[list[int]]) -> dict[tuple[int, int], int]:
    c: dict[tuple[int, int], int] = {}
    for lu in lineups:
        for a, b in combinations(sorted(set(lu)), 2):
            c[(a, b)] = c.get((a, b), 0) + 1
    return c


def main() -> None:
    out: dict = {"status": "D19_exploratory", "boundary": [
        "BP rows lack explicit order; row order within game used as pick sequence",
        "KPL combo counts in strategy C use all 2026 games (weak transfer, not as-of)",
        "no win signal in D18/D16; lineup strategies evaluated by behavioral agreement only",
        "all results descriptive, not causal, not a product",
    ]}
    roles = pd.read_csv(KB / "hero_roles_133.csv")
    role_map = dict(zip(roles.hero_id.astype(int), roles.default_role.astype(str)))

    # ---- lineups ----
    f = pd.read_parquet(DATA / "peak_bp_fresh.parquet")
    picks = f[f.kind == "pick"]
    mass = {(g, side): sub.hero_id.astype(int).tolist()
            for (g, side), sub in picks.groupby(["game_key", "team"])}
    mass_lineups = list(mass.values())
    kpl = pd.read_parquet(DATA / "games.parquet")
    kpl = kpl[kpl.date.astype(str).str.startswith("2026")]
    kpl_lineups = [list(map(int, lst)) for c in ("picks_blue", "picks_red") for lst in kpl[c]]

    def structure(lineups: list[list[int]]) -> dict:
        rn = [len({role_map.get(int(h), "unknown") for h in lu}) for lu in lineups]
        freq = pd.Series([h for lu in lineups for h in lu]).value_counts()
        return {"n_lineups": len(lineups), "distinct_roles_mean": round(float(np.mean(rn)), 3),
                "five_distinct_roles": round(float(np.mean(np.array(rn) == 5)), 4),
                "top_heroes": [int(h) for h in freq.head(10).index]}

    out["A_structure"] = {
        "mass": structure(mass_lineups), "kpl_2026": structure(kpl_lineups)}
    mp, kp = lineup_pairs(mass_lineups), lineup_pairs(kpl_lineups)
    mt = sorted(mp, key=mp.get, reverse=True)[:20]
    kt = sorted(kp, key=kp.get, reverse=True)[:20]
    out["A_structure"]["top20_pair_jaccard"] = round(len(set(mt) & set(kt)) / 20, 4)
    out["A_structure"]["mass_top_pairs"] = [[a, b, mp[(a, b)]] for a, b in mt[:10]]
    out["A_structure"]["kpl_top_pairs"] = [[a, b, kp[(a, b)]] for a, b in kt[:10]]
    out["A_structure"]["kpl_top_pairs_in_mass_rank"] = {
        f"{a}-{b}": int(sorted(mp, key=lambda x: mp.get(x, 0), reverse=True).index((a, b)) + 1)
        for a, b in kt[:10] if (a, b) in mp}

    # ---- as-of heat / win-rate tables ----
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily.date)
    peak = daily[daily.bracket == "巅峰千强"].sort_values("date")
    games = f.groupby("game_key").agg(date=("date", "first"), win=("target_won", "first"))
    games["date"] = pd.to_datetime(games.date)
    dates = sorted(games.date.unique())
    ds = peak.date.values
    asof = {}
    for dt in dates:
        pos = np.searchsorted(ds, np.datetime64(dt), side="left")
        h = peak.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
        asof[dt] = h[["heat", "win_rate", "ban_rate"]].astype(float)
    heroes_all = np.array(sorted(asof[dates[0]].index.astype(int)))

    # ---- B. lineup win signal (execution data, time holdout) ----
    r = pd.read_parquet(DATA / "camp_player_roles.parquet")
    r = r[r.groupby("game_key").game_key.transform("size") == 10].copy()
    r["date"] = pd.to_datetime("2026-" + r.event_time.astype(str).str[:10], errors="coerce")
    r = r.sort_values("date")
    game_order = list(dict.fromkeys(r.game_key.tolist()))
    cut = int(len(game_order) * 0.6)
    train_games, test_games = set(game_order[:cut]), set(game_order[cut:])
    train_lu = [r[r.game_key == g].hero_id.astype(int).tolist() for g in train_games]
    pair_tr = lineup_pairs([lu[:5] for lu in train_lu] + [lu[5:] for lu in train_lu])
    hero_freq_tr = pd.Series([h for lu in train_lu for h in lu]).value_counts()
    ntr = len(train_lu) * 2

    def table_for(dt):
        pos = np.searchsorted(ds, np.datetime64(dt), side="left")
        h = peak.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
        return h[["heat", "win_rate", "ban_rate"]].astype(float)

    def features(lu: list[int], dt) -> dict:
        t = table_for(dt).reindex(lu)
        pr = [role_map.get(int(h), "unknown") for h in lu]
        pair_lift = []
        for a, b in combinations(lu, 2):
            exp = hero_freq_tr.get(a, 0) * hero_freq_tr.get(b, 0) / max(1, ntr * ntr)
            pair_lift.append(np.log1p(pair_tr.get((min(a, b), max(a, b)), 0) / max(exp, 1e-9)))
        return {"wr": float(t.win_rate.fillna(0.5).sum()),
                "heat": float(t.heat.fillna(0).sum()),
                "roles": float(len(set(pr))),
                "pairlift": float(np.mean(pair_lift)) if pair_lift else 0.0}

    Xtr, ytr, Xte, yte = [], [], [], []
    aucs: dict[str, list] = {k: [] for k in ("wr", "heat", "roles", "pairlift")}
    for g in game_order:
        sub = r[r.game_key == g]
        blue = sub[sub.team == "blue"].hero_id.astype(int).tolist()
        red = sub[sub.team == "red"].hero_id.astype(int).tolist()
        dt = sub.date.iloc[0]
        fb, fr = features(blue, dt), features(red, dt)
        dvec = {k: fb[k] - fr[k] for k in fb}
        y = int(sub[sub.team == "blue"].won.iloc[0])
        if g in train_games:
            Xtr.append([dvec[k] for k in aucs]); ytr.append(y)
        else:
            Xte.append([dvec[k] for k in aucs]); yte.append(y)
            for i, k in enumerate(aucs):
                aucs[k].append(dvec[k])
    if len(set(yte)) > 1:
        out["B_lineup_win_signal"] = {
            "test_games": len(yte),
            "single_feature_auc": {k: round(float(roc_auc_score(yte, v)), 4) for k, v in aucs.items()},
        }
        clf = LogisticRegression(max_iter=1000).fit(np.array(Xtr), np.array(ytr))
        prob = clf.predict_proba(np.array(Xte))[:, 1]
        out["B_lineup_win_signal"]["combined_auc"] = round(
            float(roc_auc_score(yte, prob)), 4)
        yy = np.array(yte)
        ci = []
        for k, v in aucs.items():
            vals = []
            for _ in range(500):
                idx = RNG.integers(0, len(yy), len(yy))
                if len(set(yy[idx])) < 2:
                    continue
                vals.append(roc_auc_score(yy[idx], np.array(v)[idx]))
            ci.append((k, [round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5])]))
        out["B_lineup_win_signal"]["single_feature_ci95"] = dict(ci)
    else:
        out["B_lineup_win_signal"] = {"test_games": len(yte), "note": "single label, AUC unavailable"}

    # ---- C. lineup completion strategies ----
    kpl_pair = lineup_pairs(kpl_lineups)
    order_games = list(games.index)
    cut2 = int(len(order_games) * 0.6)
    test_game_keys = order_games[cut2:]
    train_keys = set(order_games[:cut2])
    mass_pair_tr = lineup_pairs([v for (g, _), v in mass.items() if g in train_keys])
    strat_names = ["heat", "ban_rate", "mass_pair", "kpl_pair", "role_fill", "hybrid"]
    metrics = {s: {"r5": 0, "r10": 0, "next1": 0, "next3": 0, "n": 0} for s in strat_names}
    ban_by_game = {g: set(sub.hero_id.astype(int))
                   for g, sub in f[f.kind == "ban"].groupby("game_key")}
    rand_r5 = rand_r10 = 0
    n = 0
    for gk in test_game_keys:
        bans = ban_by_game.get(gk, set())
        for side in ("blue", "red"):
          v = mass.get((gk, side))
          if not v or len(v) != 5:
              continue
          h = asof[games.loc[gk, "date"]].reindex(heroes_all)
          known, target = set(v[:3]), set(v[3:])
          pool = np.array([h0 for h0 in heroes_all if h0 not in known and h0 not in bans])
          if not target <= set(pool.tolist()):
              continue
          hv = h.reindex(pool)
          heat = hv.heat.fillna(0).to_numpy()
          ban = hv.ban_rate.fillna(0).to_numpy()
          mpair = np.array([sum(mass_pair_tr.get((min(a, x), max(a, x)), 0)
                                for a in known) for x in pool], dtype=float)
          kpair = np.array([sum(kpl_pair.get((min(a, x), max(a, x)), 0)
                                for a in known) for x in pool], dtype=float)
          need = np.array([int(role_map.get(int(x), "unknown") not in
                               {role_map.get(int(a), "unknown") for a in known}) for x in pool])
          def z(a):
              s = a.std()
              return (a - a.mean()) / s if s > 0 else np.zeros_like(a)
          scores = {"heat": heat, "ban_rate": ban, "mass_pair": mpair, "kpl_pair": kpair,
                    "role_fill": need + heat / (heat.max() + 1e-9),
                    "hybrid": z(heat) + z(ban) + z(mpair) + need}
          rand_r5 += int(target <= set(RNG.choice(pool, 5, replace=False).tolist()))
          rand_r10 += int(target <= set(RNG.choice(pool, 10, replace=False).tolist()))
          for s, sc in scores.items():
              order = pool[np.argsort(-sc, kind="stable")]
              m = metrics[s]
              m["r5"] += int(target <= set(order[:5].tolist()))
              m["r10"] += int(target <= set(order[:10].tolist()))
              m["next1"] += int(v[3] == order[0])
              m["next3"] += int(v[3] in order[:3])
              m["n"] += 1
          n += 1
    out["C_lineup_completion"] = {
        "test_games": n,
        "random_baseline_set_recall5": round(rand_r5 / n, 4),
        "random_baseline_set_recall10": round(rand_r10 / n, 4),
        "strategies": {s: {"set_recall5": round(m["r5"] / m["n"], 4),
                           "set_recall10": round(m["r10"] / m["n"], 4),
                           "next_top1": round(m["next1"] / m["n"], 4),
                           "next_top3": round(m["next3"] / m["n"], 4)} for s, m in metrics.items()},
        "note": "set_recall=后两手都被前K建议覆盖的比例（每局按队伍计）",
    }

    # ---- 附：热度随 pick 位置的衰减（解释为何后手要靠分路/组合）----
    pos = {i: [0, 0] for i in range(5)}
    for gk in test_game_keys:
        h = asof[games.loc[gk, "date"]].reindex(heroes_all)
        hv = h.heat.fillna(0)
        bs = ban_by_game.get(gk, set())
        for side in ("blue", "red"):
            v = mass.get((gk, side))
            if not v or len(v) != 5:
                continue
            used = set(bs)
            for i, a in enumerate(v):
                pool = np.array([x for x in heroes_all if x not in used])
                sc = hv.reindex(pool).to_numpy()
                order = pool[np.argsort(-sc, kind="stable")]
                pos[i][0] += int(a in order[:3])
                pos[i][1] += 1
                used.add(a)
    out["E_heat_by_pick_position"] = {
        f"pick_{i+1}": round(pos[i][0] / pos[i][1], 4) for i in range(5)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
