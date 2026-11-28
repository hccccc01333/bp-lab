"""教练 MoE 可行性：数据可得性 + 行为指纹 + 模仿/胜负增量。

关键前提先查：原始比赛 JSON 里到底有没有教练身份？
（结果：match/camp/battle/player 四层都没有 coach 字段）

然后用 (team, year) 作为「教练任期」的最佳可得代理，检验：
  1. 任期之间的行为指纹是否可区分且稳定（vs 任期内部漂移）
  2. 任期条件化的先验能否提高对教练下一手 pick 的模仿精度（这才是本项目的强项）
  3. 任期身份能否提高胜负预测（大概率不能，与 team MoE 一致）

Usage: python scripts/coach_moe_feasibility.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/coach_moe_feasibility.json"
HEROES = sorted(int(r.hero_id) for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples())
HIDX = {h: i for i, h in enumerate(HEROES)}
STYLES = sorted(["战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人",
                 "呆射", "游射", "开团辅", "保护辅", "功能辅"])
SMAP = {int(r.hero_id): str(r.train_style) for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples()}
SSTYLE = {s: i for i, s in enumerate(STYLES)}


def vdist(recs, kind):
    v = np.zeros(len(HEROES) if kind == "hero" else len(STYLES))
    for r in recs:
        for x in r:
            v[HIDX[x] if kind == "hero" else SSTYLE[x]] += 1
    return v / max(v.sum(), 1)


def main() -> None:
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    g["year"] = pd.to_datetime(g["date"]).dt.year
    rows = []
    for r in g.itertuples(index=False):
        for side, team in (("blue", str(r.blue_team_id)), ("red", str(r.red_team_id))):
            hs = [int(h) for h in getattr(r, f"picks_{side}")]
            rows.append({"era": f"{team}_{r.year}", "team": team, "year": int(r.year),
                         "date": pd.Timestamp(str(r.date)[:10]), "heroes": hs,
                         "styles": [SMAP.get(h, "?") for h in hs]})
    D = pd.DataFrame(rows)
    cnt = D["era"].value_counts()
    eras = cnt[cnt >= 80].index.tolist()
    print(f"[coach] eras (team x year) total={len(cnt)} with>=80 games={len(eras)} "
          f"median games={cnt.median():.0f}")

    # ---- 1. fingerprint: between-era vs within-era temporal drift ----
    within = []
    for era in eras:
        sub = D[D["era"] == era].sort_values("date")
        cut = len(sub) // 2
        for kind, col in (("hero", "heroes"), ("style", "styles")):
            a = vdist(sub.iloc[:cut][col], kind)
            b = vdist(sub.iloc[cut:][col], kind)
            within.append({"era": era, "kind": kind,
                           "js2": float(jensenshannon(a, b) ** 2),
                           "corr": float(np.corrcoef(a, b)[0, 1])})
    betw = []
    for i, a in enumerate(eras):
        for b in eras[i + 1:]:
            if a.split("_")[0] == b.split("_")[0]:
                continue  # same team different years: compare separately
            va = vdist(D[D["era"] == a]["heroes"], "hero")
            vb = vdist(D[D["era"] == b]["heroes"], "hero")
            betw.append(float(jensenshannon(va, vb) ** 2))
    W = pd.DataFrame(within)
    print(f"[coach] hero within-era drift JS2={W[W.kind=='hero']['js2'].median():.4f} "
          f"corr={W[W.kind=='hero']['corr'].median():+.3f}; "
          f"between-era JS2={np.median(betw):.4f}")
    print(f"[coach] style within-era drift JS2={W[W.kind=='style']['js2'].median():.4f} "
          f"corr={W[W.kind=='style']['corr'].median():+.3f}")

    # ---- 2. imitation test: does era-conditioned prior predict coach's next pick? ----
    era_hist = defaultdict(Counter)
    team_hist = defaultdict(Counter)
    global_hist = Counter()
    hit = {"era": 0, "team": 0, "global": 0}
    ll = {"era": 0.0, "team": 0.0, "global": 0.0}
    n = 0
    for r in D.sort_values("date").itertuples(index=False):
        eh, th = era_hist[r.era], team_hist[r.team]
        ne, nt, ng = max(sum(eh.values()), 1), max(sum(th.values()), 1), max(sum(global_hist.values()), 1)
        gprior = {hh: (global_hist.get(hh, 0) + 1) / (ng + len(HEROES)) for hh in HEROES}
        def dist(hist, tot, k=5):
            return {hh: (hist.get(hh, 0) + k * gprior[hh]) / (tot + k) for hh in HEROES}
        dists = {"era": dist(eh, ne), "team": dist(th, nt), "global": gprior}
        for h in r.heroes:
            for name, dd in dists.items():
                # rank the actually chosen hero under this distribution
                rank = sum(1 for hh in HEROES if dd[hh] > dd[h])
                hit[name] += int(rank == 0)
                ll[name] += -np.log(max(dd[h], 1e-12))
            n += 1
        for h in r.heroes:
            eh[h] += 1; th[h] += 1; global_hist[h] += 1
    print(f"[coach] pick Top-1: " + "  ".join(f"{k}={hit[k]/n:.4f}" for k in hit))
    print(f"[coach] pick logloss: " + "  ".join(f"{k}={ll[k]/n:.4f}" for k in ll))

    # ---- 3. win prediction: era identity as routing/expert features ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    gg = g.sort_values("date").copy()
    gg["era_b"] = gg["blue_team_id"].astype(str) + "_" + gg["year"].astype(str)
    gg["era_r"] = gg["red_team_id"].astype(str) + "_" + gg["year"].astype(str)
    tr = (pd.to_datetime(gg["date"]) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    y = gg["blue_win"].to_numpy(float)
    Xb = np.column_stack([gg["elo_diff_blue"].to_numpy(float) / 100.0,
                          gg["game_index"].to_numpy(float),
                          (gg["blue_team_id"].astype(str) == gg["team1_id"].astype(str)).to_numpy(float),
                          (gg["series_score_blue_before"] - gg["series_score_red_before"]).to_numpy(float)])
    all_eras = sorted(set(gg.era_b) | set(gg.era_r))
    eidx = {e: i for i, e in enumerate(all_eras)}
    Oh = np.zeros((len(gg), len(all_eras)))
    for i, r in enumerate(gg.itertuples(index=False)):
        Oh[i, eidx[r.era_b]] += 1
        Oh[i, eidx[r.era_r]] -= 1
    win = {}
    for name, X in (("global", Xb), ("+era_FE", np.column_stack([Xb, Oh]))):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        win[name] = {"train": round(float(roc_auc_score(y[tr], m.predict_proba(sc.transform(X[tr]))[:, 1])), 4),
                     "test": round(float(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1])), 4)}
        print(f"[coach] win {name:10s} train={win[name]['train']:.4f} test={win[name]['test']:.4f}")

    payload = {
        "coach_field_in_raw_data": False,
        "n_eras_total": len(cnt), "n_eras_ge80": len(eras), "era_game_median": float(cnt.median()),
        "within_era": W.to_dict("records"), "between_era_hero_js2_median": float(np.median(betw)),
        "pick_top1": {k: v / n for k, v in hit.items()},
        "pick_logloss": {k: v / n for k, v in ll.items()},
        "win_prediction": win, "n_decisions": n,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[coach] wrote {OUT}")


if __name__ == "__main__":
    main()
