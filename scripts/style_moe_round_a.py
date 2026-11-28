"""轮次A：审计 MoE 结论的三个关键假设。

H1: 门控不可学 (AUC 0.53) 是因为状态特征不全 —— 加对手队伍/patch/Elo 后重测
H2: LOTO 用 YYYYMM 分组不对 —— 用真 league_id 重跑
H3: 静态分工映射有偏 —— 测英雄跨版本改位置的幅度

Usage: python scripts/style_moe_round_a.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from style_moe import STYLES, S2I, fit_predict, topk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUT = ROOT / "reports/style_moe_round_a.json"


def feat_base(df):
    cols = ["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + \
           [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]
    return df[cols].to_numpy(float)


def feat_rich(df, team_ohe=None, patch_ohe=None):
    base = feat_base(df)
    extras = [df["elo_side"].to_numpy(float).reshape(-1, 1)]
    if team_ohe is not None:
        extras.append(team_ohe)
    if patch_ohe is not None:
        extras.append(patch_ohe)
    return np.column_stack([base] + extras)


def split_eval(df, tr, te, feats, args):
    X, y = feats, df.target_style.map(S2I).to_numpy()
    ti = np.where(tr)[0]; si = np.where(te)[0]
    pg = np.zeros((len(df), len(STYLES)))
    pg[si], _ = fit_predict(X[tr], y[tr], X[si])
    key = df["team"].to_numpy()
    pe = np.zeros((len(df), len(STYLES)))
    for k in set(key[tr]):
        idx = ti[key[ti] == k]
        if len(idx) < 100: continue
        q = si[key[si] == k]
        if len(q) == 0: continue
        pr, _ = fit_predict(X[idx], y[idx], X[q])
        w = len(idx)/(len(idx)+100.0)
        pe[q] = w*pr + (1-w)*pg[q]
    mo = topk(pg[si], y[si])
    ex = topk(pe[si], y[si])
    # oracle
    true = y[si]
    use = np.log(pe[si, true]+1e-9) > np.log(pg[si, true]+1e-9)
    orc = np.where(use[:, None], pe[si], pg[si])
    ot = topk(orc, true)
    return {"global": mo, "expert": ex, "oracle": ot, "expert_wins_frac": float(use.mean())}


def main():
    df = pd.read_parquet(DATA)
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    ti = np.where(tr)[0]; si = np.where(te)[0]
    results = {}

    # team / patch one-hot (fit mapper on train only is overkill for ID features;
    # unseen test teams map to all-zero, which is fine)
    teams = sorted(df.team.unique())
    tm = {t: i for i, t in enumerate(teams)}
    team_ohe = np.zeros((len(df), len(teams)))
    for i, t in enumerate(df.team): team_ohe[i, tm[t]] = 1
    patches = sorted(df.patch.unique())
    pm = {p: i for i, p in enumerate(patches)}
    patch_ohe = np.zeros((len(df), len(patches)))
    for i, p in enumerate(df.patch): patch_ohe[i, pm[p]] = 1

    featsets = {
        "base": feat_base(df),
        "rich_elo": feat_rich(df),
        "rich_elo_team": feat_rich(df, team_ohe=team_ohe),
        "rich_all": feat_rich(df, team_ohe=team_ohe, patch_ohe=patch_ohe),
    }
    for fname, F in featsets.items():
        r = split_eval(df, tr, te, F, None)
        results[f"time_{fname}"] = r
        print(f"[A/time {fname:14s}] global top1={r['global']['top1']:.4f} "
              f"expert={r['expert']['top1']:.4f} oracle={r['oracle']['top1']:.4f} "
              f"winfrac={r['expert_wins_frac']:.3f}")

    # H1: gate predictability with rich features
    y = df.target_style.map(S2I).to_numpy()
    for fname, F in featsets.items():
        # need expert/global probs recomputed for this feature set
        pg = np.zeros((len(df), len(STYLES)))
        pg[si], _ = fit_predict(F[tr], y[tr], F[si])
        pe = np.zeros((len(df), len(STYLES)))
        for k in set(df.team[tr]):
            idx = ti[df.team[ti] == k]
            if len(idx) < 100: continue
            q = si[df.team[si] == k]
            if len(q) == 0: continue
            pr, _ = fit_predict(F[idx], y[idx], F[q])
            w = len(idx)/(len(idx)+100.0)
            pe[q] = w*pr + (1-w)*pg[q]
        win = (np.log(pe[si, y[si]]+1e-9) > np.log(pg[si, y[si]]+1e-9)).astype(int)
        # temporal split of gate training/test
        gtr = pd.to_datetime(df.iloc[si].date) < pd.Timestamp("2026-10-01")
        if gtr.sum() < 100 or (~gtr).sum() < 50: continue
        sc = StandardScaler().fit(F[si][gtr])
        m = LogisticRegression(max_iter=1000).fit(sc.transform(F[si][gtr]), win[gtr])
        auc = roc_auc_score(win[~gtr], m.predict_proba(sc.transform(F[si][~gtr]))[:, 1])
        results[f"gate_{fname}"] = {"auc": float(auc)}
        print(f"[A/gate {fname:14s}] AUC={auc:.4f}")

    # H2: LOTO with real league_id
    loto = []
    for lg, sub in df.groupby("league_id"):
        te2 = (df.league_id == lg).to_numpy()
        tr2 = ~te2
        if te2.sum() < 150: continue
        r = split_eval(df, tr2, te2, feat_base(df), None)
        loto.append({"league_id": int(lg), "n": int(te2.sum()),
                     "global": r["global"]["top1"], "expert": r["expert"]["top1"],
                     "oracle": r["oracle"]["top1"]})
    L = pd.DataFrame(loto)
    if len(L):
        results["loto_league"] = L.to_dict("records")
        print(f"[A/loto] leagues={len(L)} global={L.global_.mean():.4f} "
              f"expert={L.expert.mean():.4f} oracle={L.oracle.mean():.4f}" if False else
              f"[A/loto] leagues={len(L)} global={L['global'].mean():.4f} "
              f"expert={L['expert'].mean():.4f} oracle={L['oracle'].mean():.4f}")

    # H3: static style mapping - how often does a hero appear with >1 style over time?
    # (style is static in our KB by construction, so measure via LAO attributes instead)
    lao = pd.read_csv(ROOT / "data/kb/hero_lao_133.csv")
    results["lao_cols"] = list(lao.columns)
    print(f"[A/lao] columns={list(lao.columns)}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
