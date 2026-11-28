"""公开 BP 数据里到底什么有胜负信号：统一分块分解 + ban 价值检验。

把前面所有发现放进同一个时间切分框架，比较嵌套特征块的增量 AUC：
  B0 基线        Elo / 方 / 局号 / 系列比分
  B1 英雄质量    as-of 91m 赛事胜率、pick+ban 热度（双方阵容之和的差）
  B2 分工        12 维分工多重集
  B3 顺序        5 位置 × 12 分工 one-hot
  B4 对手偏好    对手队伍 as-of 近期英雄使用频率（BPCoach 的 Markov 代理）
  B5 ban 价值    Σ 对手偏好(h) × 英雄强度(h)  over 该队 5 个 ban

所有特征严格 as-of（只用它之前的比赛 / 快照），时间切分 train<2026-08-01，test>=。

Usage: python scripts/win_signal_decomposition.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/win_signal_decomposition.json"
STYLES = sorted(["战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人",
                 "呆射", "游射", "开团辅", "保护辅", "功能辅"])


def asof_matrix(daily: pd.DataFrame, dates: np.ndarray, hero_ids: list[int],
                metric: str, lag_days: int = 2) -> np.ndarray:
    """Snapshot strictly before (date - lag_days).  The 91m 赛事 snapshot
    labelled date d was found to contain KPL results of date d+1, so lag>=1
    is required for leak-free win_rate."""
    dd = daily[daily["bracket"] == "赛事"].copy()
    wide = dd.pivot_table(index="date", columns="hero_id", values=metric, aggfunc="last")
    wide = wide.reindex(columns=hero_ids)
    idx = pd.to_datetime(wide.index).to_numpy(dtype="datetime64[D]")
    tgt = np.array([np.datetime64(pd.Timestamp(d).date(), "D") for d in dates], dtype="datetime64[D]")
    if lag_days:
        tgt = tgt - np.timedelta64(lag_days, "D")
    pos = np.clip(np.searchsorted(idx, tgt, side="left") - 1, 0, len(idx) - 1)
    mat = wide.to_numpy(float)
    out = mat[pos]
    rm = np.nanmean(mat, axis=1, keepdims=True)[pos]
    return np.where(np.isnan(out), rm, out)


def main() -> None:
    smap = {int(r.hero_id): str(r.train_style)
            for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples()}
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    first = pd.to_datetime(pd.read_parquet(
        ROOT / "data/processed/91m/hero_daily.parquet", columns=["date", "bracket"])
        .query("bracket == '赛事'")["date"].min())
    g = g[(g["ban_count"] == 5) & (pd.to_datetime(g["date"]) > first)].copy()
    g = g.sort_values(["date", "match_id", "game_no"]).reset_index(drop=True)
    hero_ids = sorted({int(h) for c in ("picks_blue", "picks_red", "bans_blue", "bans_red")
                       for arr in g[c] for h in arr if int(h) > 0})
    hpos = {h: i for i, h in enumerate(hero_ids)}
    daily = pd.read_parquet(ROOT / "data/processed/91m/hero_daily.parquet",
                            columns=["date", "hero_id", "bracket", "win_rate", "pick_rate", "ban_rate"])
    dates = g["date"].to_numpy()
    wr = asof_matrix(daily, dates, hero_ids, "win_rate")
    pres = asof_matrix(daily, dates, hero_ids, "pick_rate") + asof_matrix(daily, dates, hero_ids, "ban_rate")

    # expanding team-hero pick counts, strictly before each game
    team_hist: dict[str, Counter] = defaultdict(Counter)
    team_games: dict[str, int] = defaultdict(int)
    rows = []
    for i, r in enumerate(g.itertuples(index=False)):
        t1, t2 = str(r.team1_id), str(r.team2_id)
        blue = str(r.blue_team_id); red = str(r.red_team_id)
        opp_of = {blue: t2 if blue == t1 else t1, red: t1 if red == t1 else t2}
        rec = {"i": i, "mid": r.match_id, "date": r.date,
               "win": float(r.blue_win), "is_blue": 1.0,
               "elo": float(r.elo_diff_blue) / 100.0,
               "gi": float(r.game_index),
               "sd": float(r.series_score_blue_before - r.series_score_red_before)}
        for side, team, picks_col, bans_col in (("b", blue, "picks_blue", "bans_blue"),
                                                 ("r", red, "picks_red", "bans_red")):
            opp = opp_of[team]
            hp = team_hist[opp]
            tot = max(team_games[opp], 1)
            pref = np.array([hp.get(h, 0) / tot for h in hero_ids])
            hs = [int(h) for h in getattr(r, picks_col)]
            bs = [int(h) for h in getattr(r, bans_col)]
            ix = [hpos[h] for h in hs if h in hpos]
            bx = [hpos[h] for h in bs if h in hpos]
            rec[f"q_wr_{side}"] = float(wr[i, ix].sum())
            rec[f"q_pr_{side}"] = float(pres[i, ix].sum())
            rec[f"banval_{side}"] = float((pref[bx] * wr[i, bx]).sum())
            rec[f"pref_{side}"] = float(pref[ix].sum())
            rec[f"styles_{side}"] = tuple(sorted(smap.get(h, "?") for h in hs))
            rec[f"order_{side}"] = tuple(smap.get(h, "?") for h in hs)
            rec[f"bans_{side}"] = tuple(bs)
        rows.append(rec)
        # update history with both teams' picks from this game
        for team, col in ((t1, "picks_blue"), (t2, "picks_red")):
            side = "blue" if team == blue else "red"
            for h in getattr(r, "picks_" + side):
                team_hist[team][int(h)] += 1
            team_games[team] += 1
    D = pd.DataFrame(rows)

    # asymmetric features: each side's own minus opponent's
    for f in ("q_wr", "q_pr", "banval", "pref"):
        D[f"d_{f}"] = D[f"{f}_b"] - D[f"{f}_r"]
    S = STYLES
    sidx = {s: i for i, s in enumerate(S)}
    X2 = np.zeros((len(D), len(S)))
    X3 = np.zeros((len(D), 5 * len(S)))
    for i, r in D.iterrows():
        sb = Counter(r["styles_b"]); sr = Counter(r["styles_r"])
        for s in S: X2[i, sidx[s]] = sb.get(s, 0) - sr.get(s, 0)
        for j in range(5):
            X3[i, j * len(S) + sidx[r["order_b"][j]]] += 1
            X3[i, j * len(S) + sidx[r["order_r"][j]]] -= 1

    blocks = {
        "B0_base": (np.column_stack([D["elo"], D["is_blue"], D["gi"], D["sd"]]), ["elo", "side", "gi", "sd"]),
        "B1_hero_quality": (np.column_stack([D["d_q_wr"], D["d_q_pr"]]), ["hero_wr", "hero_presence"]),
        "B2_styles": (X2, [f"s_{s}" for s in S]),
        "B3_order": (X3, [f"p{j}_{s}" for j in range(5) for s in S]),
        "B4_opp_pref": (D[["d_pref"]].to_numpy(), ["opp_pref"]),
        "B5_ban_value": (D[["d_banval"]].to_numpy(), ["ban_value"]),
    }
    train = (pd.to_datetime(D["date"]) < pd.Timestamp("2026-08-01")).to_numpy()
    test = ~train
    y = D["win"].to_numpy()
    print(f"[decomp] n={len(D)} train={train.sum()} test={test.sum()}")

    names = list(blocks)
    results = {}
    cum = np.zeros((len(D), 0)); cum_names = []
    for nm in names:
        X, ns = blocks[nm]
        cum = np.column_stack([cum, X]); cum_names += ns
        sc = StandardScaler().fit(cum[train])
        Xt = sc.transform(cum[train]); Xe = sc.transform(cum[test])
        m = LogisticRegression(max_iter=2000, C=0.1).fit(Xt, y[train])
        a_tr = roc_auc_score(y[train], m.predict_proba(Xt)[:, 1])
        a_te = roc_auc_score(y[test], m.predict_proba(Xe)[:, 1])
        results[nm] = {"n_features": cum.shape[1], "train_auc": round(float(a_tr), 4),
                       "test_auc": round(float(a_te), 4)}
        print(f"[decomp] +{nm:18s} k={cum.shape[1]:3d} train={a_tr:.4f} test={a_te:.4f}")

    # standalone B5 (ban value alone, with controls) and its win association
    Xb = np.column_stack([np.ones(len(D)), D[["d_banval", "elo", "is_blue", "gi", "sd"]].to_numpy()])
    beta = np.linalg.lstsq(Xb, y, rcond=None)[0]
    print(f"[decomp] ban_value LPM beta={beta[1]:+.4f} (with base controls)")

    payload = {"n": len(D), "n_train": int(train.sum()), "n_test": int(test.sum()),
               "nested": results, "ban_value_lpm_beta": float(beta[1])}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[decomp] wrote {OUT}")


if __name__ == "__main__":
    main()
