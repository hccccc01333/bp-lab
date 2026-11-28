"""D16 · 大盘 BP 自主探索：结构刻画 + 玩家执行数据 + 推荐信号评估.

> 纯研究、只读数据。产物：dapan_bp/findings/D16_landscape.json

三块：
  A. peak_bp_fresh 的 4,688 局 BP 形状（ban/pick 分布、集中度、梯度/分路）
  B. camp_player_roles 的玩家执行数据（池子稀疏度、实力差 × 梯度交互）
  C. 可用推荐信号的离线区分度（AUC，按局 bootstrap）

边界：所有胜率/榜单是 as-of 宽松快照（2026-11-04/05），对 10-18～11-10 的对局
       多为 post-hoc；结果描述性、不因果、不产品化。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
KB = ROOT / "data" / "kb"
OUT = ROOT / "findings" / "D16_landscape.json"

RNG = np.random.default_rng(20261125)
BOOT = 1000
TIER_W = {"T0": 3.0, "T1": 2.0, "T2": 1.0}


def boot_ci(values: np.ndarray, groups: np.ndarray, n: int = BOOT) -> list[float]:
    gs = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in gs}
    out = np.empty(n)
    for b in range(n):
        draw = RNG.choice(gs, size=len(gs), replace=True)
        pick = np.concatenate([idx[g] for g in draw])
        out[b] = values[pick].mean()
    return [round(float(x), 4) for x in np.percentile(out, [2.5, 97.5])]


def main() -> None:
    result: dict = {"status": "D16_exploratory", "boundary": [
        "大盘数据为巅峰赛/排位，非 KPL；标签是胜负，不是教练动作",
        "榜单快照 2026-11-04/05 晚于多数对局（10-18～11-10），post-hoc；不可作因果",
        "玩家身份为抓包账号；执行者数据为另一数据源，与 BP 局 game_key 不互通",
        "所有 AUC/胜率均为描述性，不能表述为推荐能提升胜率",
    ]}

    prior = pd.read_parquet(DATA / "dapan_prior.parquet")
    prior0 = pd.read_parquet(DATA / "dapan_prior_20261105.parquet")
    roles = pd.read_csv(KB / "hero_roles_133.csv")
    role_map = dict(zip(roles.hero_id.astype(int), roles.default_role.astype(str)))
    tier_map = dict(zip(prior.hero_id.astype(int), prior.peak_t_rank.astype(str)))
    tier_map = {k: v for k, v in tier_map.items() if v != "nan"}
    win_map = dict(zip(prior.hero_id.astype(int), prior.peak_win_rate.astype(float)))
    win0_map = dict(zip(prior0.hero_id.astype(int), prior0.peak_win_rate.astype(float)))

    # ---------------------------------------------------------------- A
    f = pd.read_parquet(DATA / "peak_bp_fresh.parquet")
    games = f.groupby("game_key").agg(
        date=("date", "first"), win=("target_won", "first"), score=("master_score", "first")
    ).reset_index()
    picks = f[f.kind == "pick"]
    bans = f[f.kind == "ban"]
    n = len(games)
    pc = picks.hero_id.value_counts()
    bc = bans.hero_id.value_counts()
    hhi = float(((pc / pc.sum()) ** 2).sum())
    bhi = float(((bc / bc.sum()) ** 2).sum())

    def tier_share(counts: pd.Series) -> dict:
        total = counts.sum()
        out = {}
        for t in ("T0", "T1", "T2", "unranked"):
            ids = [h for h in counts.index if tier_map.get(int(h), "unranked") == t]
            out[t] = round(float(counts.reindex(ids).fillna(0).sum() / total), 4)
        return out

    def role_share(counts: pd.Series) -> dict:
        total = counts.sum()
        tmp = pd.DataFrame({"h": counts.index, "n": counts.values})
        tmp["role"] = tmp.h.map(lambda h: role_map.get(int(h), "unknown"))
        return {str(k): round(float(v / total), 4) for k, v in
                tmp.groupby("role").n.sum().sort_values(ascending=False).items()}

    # KPL 同域对照（2026 赛季）
    kpl = pd.read_parquet(DATA / "games.parquet")
    kpl = kpl[kpl["date"].astype(str).str.startswith("2026")]
    kp = [h for col in ("picks_blue", "picks_red") for lst in kpl[col] for h in lst]
    kb = [h for col in ("bans_blue", "bans_red") for lst in kpl[col] for h in lst]
    kpc = pd.Series(kp).value_counts()
    kbc = pd.Series(kb).value_counts()
    common_pick = sorted(set(pc.index) & set(kpc.index))
    common_ban = sorted(set(bc.index) & set(kbc.index))
    rho_pick = float(spearmanr(pc.reindex(common_pick), kpc.reindex(common_pick)).statistic)
    rho_ban = float(spearmanr(bc.reindex(common_ban), kbc.reindex(common_ban)).statistic)
    jac20 = len(set(pc.head(20).index) & set(kpc.head(20).index)) / 20

    result["A_landscape"] = {
        "games": n, "date_min": str(games.date.min()), "date_max": str(games.date.max()),
        "picks_per_game": round(len(picks) / n, 2), "bans_per_game": round(len(bans) / n, 2),
        "win_rate_blue": round(float(games.win.mean()), 4),
        "score_mean": round(float(games.score.mean()), 1),
        "pick_top10_share": round(float(pc.head(10).sum() / pc.sum()), 4),
        "ban_top10_share": round(float(bc.head(10).sum() / bc.sum()), 4),
        "pick_hhi": round(hhi, 4), "ban_hhi": round(bhi, 4),
        "pick_top10": [(int(h), int(c)) for h, c in pc.head(10).items()],
        "ban_top10": [(int(h), int(c)) for h, c in bc.head(10).items()],
        "pick_tier_share": tier_share(pc), "ban_tier_share": tier_share(bc),
        "pick_role_share": role_share(pc), "ban_role_share": role_share(bc),
        "kpl_compare": {
            "pick_spearman": round(rho_pick, 4), "ban_spearman": round(rho_ban, 4),
            "top20_jaccard": round(float(jac20), 4),
        },
        "pick_ban_overlap_top10": len(set(pc.head(10).index) & set(bc.head(10).index)),
        "note": "大盘 pick/ban 的 HHI 与 KPL 相关性刻画集中度与跨域差异",
    }

    # 分路结构：一队 5 pick 是否覆盖 5 个不同分路（推荐系统里的"补位"约束）
    team_picks = f[f.kind == "pick"].groupby(["game_key", "team"]).hero_id.apply(list)
    distinct_roles = team_picks.apply(
        lambda hs: len({role_map.get(int(h), "unknown") for h in hs}))
    result["A_landscape"]["teams_with_5_distinct_roles"] = round(
        float((distinct_roles == 5).mean()), 4)
    result["A_landscape"]["distinct_roles_mean"] = round(float(distinct_roles.mean()), 3)

    # ---------------------------------------------------------------- B
    r = pd.read_parquet(DATA / "camp_player_roles.parquet")
    r = r[r.groupby("game_key").game_key.transform("size") == 10].copy()
    r["skill"] = r.career_win_rate.fillna(r.career_win_rate.median())
    r["ms"] = r.master_score
    r["tw"] = r.hero_id.map(lambda h: TIER_W.get(tier_map.get(int(h), ""), 0.0))
    r["pw"] = r.hero_id.map(lambda h: float(win_map.get(int(h), 0.5)) - 0.5)
    r["role"] = r.hero_id.map(lambda h: role_map.get(int(h), "unknown"))

    g = r.groupby(["game_key", "team"])
    team = g.agg(skill=("skill", "mean"), ms=("ms", "mean"),
                 tw=("tw", "sum"), pw=("pw", "sum"), won=("won", "first")).reset_index()
    piv = team.pivot(index="game_key", columns="team")
    blue, red = piv.xs("blue", level=1, axis=1), piv.xs("red", level=1, axis=1)
    d = pd.DataFrame({
        "game_key": blue.index.values,
        "gap_skill": (blue.skill - red.skill).values,
        "gap_ms": (blue.ms - red.ms).values,
        "gap_tier": (blue.tw - red.tw).values,
        "gap_win": (blue.pw - red.pw).values,
        "y": blue.won.values,
    }).dropna()

    # 玩家池稀疏度
    pcnt = r.groupby("player_hash").game_key.nunique()
    hcnt = r.groupby("player_hash").hero_id.nunique()
    per_game_known = r.groupby("game_key").player_hash.transform("size")  # 10 by filter

    # 主模型：胜 ~ 实力差 + 梯度差 + 交互
    X = d[["gap_skill", "gap_tier"]].to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    inter = (X[:, 0] * X[:, 1])[:, None]
    Xd = np.column_stack([X, inter])
    y = d.y.to_numpy()
    clf = LogisticRegression(max_iter=1000, C=1e6).fit(Xd, y)
    coef = clf.coef_[0]

    # 交互的按局 cluster bootstrap
    boot_inter = np.empty(BOOT)
    groups = np.arange(len(d))
    for b in range(BOOT):
        idx = RNG.integers(0, len(d), len(d))
        try:
            cb = LogisticRegression(max_iter=1000, C=1e6).fit(Xd[idx], y[idx]).coef_[0]
            boot_inter[b] = cb[2]
        except Exception:
            boot_inter[b] = np.nan
    bi = boot_inter[~np.isnan(boot_inter)]

    # 2x2 描述：实力差 ± 中位 × 梯度差 ± 中位
    med_s, med_t = d.gap_skill.median(), d.gap_tier.median()
    hs = d.gap_skill > med_s
    ht = d.gap_tier > med_t
    cells = {}
    for sn, sm in (("low", ~hs), ("high", hs)):
        for tn, tm in (("low", ~ht), ("high", ht)):
            mask = sm & tm
            cells[f"{sn}_skill__{tn}_tier"] = {
                "n": int(mask.sum()), "win": round(float(d.y[mask].mean()), 4) if mask.sum() else None}

    result["B_player_execution"] = {
        "games_clean": int(len(d)),
        "players": int(r.player_hash.nunique()),
        "games_per_player_median": float(pcnt.median()),
        "players_ge2_games": int((pcnt >= 2).sum()),
        "players_ge5_games": int((pcnt >= 5).sum()),
        "heroes_per_player_median": float(hcnt.median()),
        "tier_coverage": round(float(r.tw.gt(0).mean()), 4),
        "skill_gap_mean": round(float(d.gap_skill.mean()), 4),
        "skill_gap_sd": round(float(d.gap_skill.std()), 4),
        "model_coef": {"gap_skill": round(float(coef[0]), 4),
                       "gap_tier": round(float(coef[1]), 4),
                       "interaction": round(float(coef[2]), 4)},
        "interaction_ci95": [round(float(x), 4) for x in np.percentile(bi, [2.5, 97.5])],
        "cells_win": cells,
        "note": "交互系数>0 表示梯度差放大实力优势；<0 才支持'高梯度弥补实力差距'。CI 跨0=无证据",
    }

    # ---------------------------------------------------------------- C
    # 局级胜率预测：只用 BP 可观测信息 vs 加玩家实力
    def auc_of(score: np.ndarray, label: np.ndarray, groups: np.ndarray) -> dict:
        auc = roc_auc_score(label, score)
        ci = boot_ci((score == label).astype(float), groups)  # placeholder replaced below
        # bootstrap AUC directly
        vals = np.empty(BOOT)
        for b in range(BOOT):
            idx = RNG.choice(groups, size=len(groups), replace=True)
            if len(np.unique(label[idx])) < 2:
                vals[b] = np.nan
                continue
            vals[b] = roc_auc_score(label[idx], score[idx])
        vals = vals[~np.isnan(vals)]
        return {"auc": round(float(auc), 4),
                "ci95": [round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5])]}

    gg = np.arange(len(d))
    result["C_signal_auc"] = {
        "career_winrate_gap": auc_of(d.gap_skill.values, y, gg),
        "tier_gap": auc_of(d.gap_tier.values, y, gg),
        "prior_winrate_gap": auc_of(d.gap_win.values, y, gg),
        "skill_plus_tier": auc_of(
            LogisticRegression(max_iter=1000).fit(X, y).predict_proba(X)[:, 1], y, gg),
        "master_score_gap_EXCLUDED": "赛后积分变动（队均差 ±25，AUC≈1.0），泄漏，禁止用作特征",
        "note": "AUC=0.5 表示无区分度；榜单 post-hoc；career_winrate 含当局，见 as-of 检验",
    }

    # as-of 稳健性：只用该玩家在本数据集内、时间更早的对局胜率
    r2 = r.copy()
    r2["ts"] = pd.to_datetime("2026-" + r2.event_time.astype(str),
                              format="%Y-%m-%d %H:%M", errors="coerce")
    r2 = r2.sort_values(["player_hash", "ts", "game_key"])
    g2 = r2.groupby("player_hash")
    r2["prior_wins"] = g2.won.cumsum() - r2.won
    r2["prior_n"] = g2.cumcount()
    r2["prior_wr"] = np.where(r2.prior_n > 0, r2.prior_wins / r2.prior_n, np.nan)
    t2 = r2.groupby(["game_key", "team"]).agg(
        prior_wr=("prior_wr", "mean"), known=("prior_wr", "count")).reset_index()
    p2 = t2.pivot(index="game_key", columns="team")
    ok = (p2[("known", "blue")] >= 4) & (p2[("known", "red")] >= 4)
    if ok.sum() >= 50:
        gap_asof = (p2.loc[ok, ("prior_wr", "blue")] - p2.loc[ok, ("prior_wr", "red")]).values
        label_asof = d.set_index("game_key").loc[p2.index[ok], "y"].values
        result["C_signal_auc"]["asof_player_winrate_gap"] = auc_of(
            gap_asof, label_asof, np.arange(len(gap_asof)))
    result["C_signal_auc"]["asof_games_available"] = int(ok.sum())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
