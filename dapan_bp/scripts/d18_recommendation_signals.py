"""D18 · 普通玩家 BP 推荐"该用什么信号"：时间留出下的候选信息源横评

候选信号：
  1) 大盘每日 pick_rate / ban_rate / win_rate / heat（巅峰千强 / 顶端排位 / 全分段 / 赛事）
  2) 营地 T 梯度快照（post-hoc，仅作对照）
  3) KPL 同域历史 pick/ban 频次（as-of）
  4) 官网关系（partner / counters）

三类判据：
  P) 预测玩家 pick 的能力（Top1/Top3 命中、平均百分位排名）
  B) ban 建议 Top10 对实际 10 ban 的覆盖率
  W) 阵容分合计是否预测胜负（AUC）

所有信号严格 as-of（只用对局日期之前的数据）；T 梯度与官网关系标为 post-hoc。
产物：dapan_bp/findings/D18_recommendation_signals.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "kb"
DAILY = ROOT.parent / "data" / "processed" / "91m" / "hero_daily.parquet"
KPL = DATA / "games.parquet"
OUT = ROOT / "findings" / "D18_recommendation_signals.json"
RNG = np.random.default_rng(20261125)
BRACKETS = ["巅峰千强", "顶端排位", "全分段", "1350+", "赛事"]


def top_hit(actual: int, scores: np.ndarray, heroes: np.ndarray, k: int) -> tuple[int, float]:
    order = heroes[np.argsort(-scores, kind="stable")]
    pos = np.flatnonzero(order == actual)
    if len(pos) == 0:
        return 0, 1.0
    rank = int(pos[0])
    return int(rank < k), rank / max(1, len(order) - 1)


def main() -> None:
    out: dict = {"status": "D18_exploratory", "boundary": [
        "all daily/KPL signals are as-of (strictly earlier than game date)",
        "T tier and official relations are post-hoc snapshots; descriptive only",
        "BP rows lack explicit order column; row order within game used as proxy for pick sequence",
        "win labels are game-level and capture-biased; AUC is descriptive, not causal",
    ]}
    f = pd.read_parquet(DATA / "peak_bp_fresh.parquet")
    games = f.groupby("game_key").agg(date=("date", "first"), win=("target_won", "first"))
    games["date"] = pd.to_datetime(games.date)
    game_dates = sorted(games.date.unique())
    rows_by_game = {g: sub.reset_index(drop=True) for g, sub in f.groupby("game_key")}

    # ---- as-of daily tables: bracket -> date -> DataFrame(hero_id index) ----
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily.date)
    daily = daily.sort_values("date")
    asof: dict[str, dict] = {}
    for br in BRACKETS:
        sub = daily[daily.bracket == br]
        ds = sub.date.values
        asof[br] = {}
        for dt in game_dates:
            pos = np.searchsorted(ds, np.datetime64(dt), side="left")
            h = sub.iloc[:pos].drop_duplicates("hero_id", keep="last").set_index("hero_id")
            asof[br][dt] = h[["win_rate", "pick_rate", "ban_rate", "heat"]].astype(float)
    merged = asof["巅峰千强"][game_dates[0]]
    heroes_all = np.array(sorted(merged.index.astype(int)))

    # ---- as-of KPL pick/ban counts ----
    kpl = pd.read_parquet(KPL)
    kpl["date"] = pd.to_datetime(kpl.date.astype(str))
    kpl = kpl[kpl.date >= "2026-01-01"]
    kpl_asof: dict = {}
    for dt in game_dates:
        hist = kpl[kpl.date < dt]
        p = pd.Series([h for c in ("picks_blue", "picks_red") for lst in hist[c] for h in lst]).value_counts()
        b = pd.Series([h for c in ("bans_blue", "bans_red") for lst in hist[c] for h in lst]).value_counts()
        kpl_asof[dt] = (p.to_dict(), b.to_dict())

    prior = pd.read_parquet(DATA / "dapan_prior.parquet")
    tier_map = dict(zip(prior.hero_id.astype(int), prior.peak_t_rank.astype(str)))
    TW = {"T0": 3.0, "T1": 2.0, "T2": 1.0}

    # ---- P: pick agreement ----
    signals = {}
    for br in BRACKETS:
        for col in ("pick_rate", "ban_rate", "win_rate", "heat"):
            signals[f"{br}.{col}"] = (br, col)
    signals["tier_posthoc"] = ("tier", "tier")
    signals["kpl_pick_asof"] = ("kpl", "pick")
    signals["kpl_ban_asof"] = ("kpl", "ban")
    agg = {s: {"top1": 0, "top3": 0, "n": 0, "rank_sum": 0.0} for s in signals}
    ban_agg = {s: {"covered": 0, "n": 0} for s in signals}
    win_scores: dict[str, list] = {s: [] for s in signals}
    win_labels: list[int] = [int(w) for w in games.win]
    split = int(len(games) * 0.6)
    split_games = set(games.index[split:])
    by_split = {"early": {"top3": {s: [0, 0] for s in signals}},
                "late": {"top3": {s: [0, 0] for s in signals}}}

    for gk, meta in games.iterrows():
        dt = meta.date
        sub = rows_by_game[gk]
        ban_ids = set(int(h) for h in sub[sub.kind == "ban"].hero_id)
        picks = [int(h) for h in sub[sub.kind == "pick"].hero_id]
        n_blue = 5
        blue, red = picks[:n_blue], picks[n_blue:]

        # candidate pool = heroes with as-of peak data
        base = asof["巅峰千强"][dt].reindex(heroes_all)
        valid = base.pick_rate.notna().values
        cand = heroes_all[valid]
        kp, kb = kpl_asof[dt]

        def score(src: str, col: str) -> np.ndarray:
            hs = cand.astype(int)
            if src == "tier":
                return np.array([TW.get(tier_map.get(int(h), ""), 0.0) for h in hs])
            if src == "kpl":
                d = kp if col == "pick" else kb
                return np.array([float(d.get(int(h), 0)) for h in hs])
            return asof[src][dt].reindex(hs)[col].fillna(0).to_numpy()

        for name, (src, col) in signals.items():
            sc = score(src, col)
            # P: pick agreement with earlier picks + all bans masked
            used = set(ban_ids)
            for i, actual in enumerate(picks):
                mask = np.array([int(h) not in used for h in cand])
                if not mask.any():
                    continue
                s2 = np.where(mask, sc, -np.inf)
                valid_h = cand[mask]
                a1, pr = top_hit(actual, s2, cand, 1)
                a3, _ = top_hit(actual, s2, cand, 3)
                agg[name]["top1"] += a1
                agg[name]["top3"] += a3
                agg[name]["n"] += 1
                agg[name]["rank_sum"] += pr
                sp = "late" if gk in split_games else "early"
                by_split[sp]["top3"][name][0] += a3
                by_split[sp]["top3"][name][1] += 1
                used.add(actual)
            # B: ban coverage
            order = cand[np.argsort(-sc, kind="stable")]
            ban_agg[name]["covered"] += len(set(order[:10].astype(int)) & ban_ids)
            ban_agg[name]["n"] += 1
            # W: team win-rate sum gap
            if src in asof and col == "win_rate":
                win_scores[name].append(
                    float(asof[src][dt].reindex(blue)[col].fillna(0.5).sum()
                          - asof[src][dt].reindex(red)[col].fillna(0.5).sum()))

    out["P_pick_agreement"] = {
        name: {"top1": round(v["top1"] / v["n"], 4), "top3": round(v["top3"] / v["n"], 4),
               "mean_pct_rank": round(v["rank_sum"] / v["n"], 4), "n": v["n"],
               "top3_early": round(by_split["early"]["top3"][name][0]
                                   / max(1, by_split["early"]["top3"][name][1]), 4),
               "top3_late": round(by_split["late"]["top3"][name][0]
                                  / max(1, by_split["late"]["top3"][name][1]), 4)}
        for name, v in agg.items() if v["n"]}
    out["B_ban_top10_coverage"] = {
        name: {"covered_per_game": round(v["covered"] / v["n"], 3),
               "rate": round(v["covered"] / (10 * v["n"]), 4), "n": v["n"]}
        for name, v in ban_agg.items() if v["n"]}
    out["B_random_baseline_coverage"] = round(10 / len(heroes_all), 4)
    out["W_win_auc_by_bracket_winrate"] = {
        name: {"auc": round(float(roc_auc_score(win_labels, vals)), 4), "n": len(vals)}
        for name, vals in win_scores.items() if len(vals) == len(win_labels) and len(vals) > 50}

    # ---- relations lift (post-hoc static knowledge) ----
    rel = pd.read_csv(KB / "hero_relations_official.csv")
    partner = {(int(r.hero_id), int(r.other_id)) for r in rel.itertuples() if r.relation == "partner"}
    counter = {(int(r.hero_id), int(r.other_id)) for r in rel.itertuples() if r.relation in ("counters", "countered_by")}
    edges_p = partner | {(b, a) for a, b in partner}
    edges_c = counter | {(b, a) for a, b in counter}
    obs = {"teammate_pairs": 0, "partner_hits": 0, "enemy_pairs": 0, "counter_hits": 0}
    freq = pd.Series([h for g, sub in rows_by_game.items() for h in sub[sub.kind == "pick"].hero_id]).value_counts()
    prob = (freq / freq.sum()).reindex(heroes_all).fillna(0).to_numpy()
    prob = prob / prob.sum()
    for gk, sub in rows_by_game.items():
        picks = [int(h) for h in sub[sub.kind == "pick"].hero_id]
        b, r = picks[:5], picks[5:]
        for team in (b, r):
            for i in range(5):
                for j in range(i + 1, 5):
                    obs["teammate_pairs"] += 1
                    obs["partner_hits"] += int((team[i], team[j]) in edges_p)
        for x in b:
            for y in r:
                obs["enemy_pairs"] += 1
                obs["counter_hits"] += int((x, y) in edges_c)
    null_p = null_c = 0.0
    for _ in range(200000):
        x, y = RNG.choice(heroes_all, 2, p=prob)
        null_p += int((int(x), int(y)) in edges_p)
        null_c += int((int(x), int(y)) in edges_c)
    out["D_relation_lift"] = {
        "partner_observed": round(obs["partner_hits"] / obs["teammate_pairs"], 4),
        "partner_null": round(null_p / 200000, 4),
        "counter_observed": round(obs["counter_hits"] / obs["enemy_pairs"], 4),
        "counter_null": round(null_c / 200000, 4),
        "note": "post-hoc 官网关系；lift=observed/null，>1 表示大盘组合中该关系超随机共现",
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
