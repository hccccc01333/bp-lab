"""教练 MoE 可行性（真实教练身份版）。

Using coach_tenures.csv from the 02 project (78.7% of games have both coaches,
41 distinct coaches).  Tests:
  1. coach fingerprint: within-coach temporal drift vs between-coach differences
  2. imitation: coach-conditioned prior vs team / global prior on next pick
  3. win prediction: coach fixed effects vs team fixed effects vs global
  4. coach specialization: do coaches differ in style distribution / entropy

Usage: python scripts/coach_moe_real.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from coach_map import TENURE, attach_coach, load_coach_map

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/coach_moe_real.json"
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
    g = attach_coach(g, load_coach_map())
    rows = []
    for r in g.itertuples(index=False):
        for side in ("blue", "red"):
            coach = getattr(r, f"coach_{side}")
            if not isinstance(coach, str):
                continue
            hs = [int(h) for h in getattr(r, f"picks_{side}")]
            rows.append({"coach": coach, "team": str(getattr(r, f"{side}_team")),
                         "date": pd.Timestamp(str(r.date)[:10]),
                         "heroes": hs, "styles": [SMAP.get(h, "?") for h in hs],
                         "win": float(r.blue_win) if side == "blue" else 1 - float(r.blue_win)})
    D = pd.DataFrame(rows)
    cnt = D["coach"].value_counts()
    coaches = cnt[cnt >= 60].index.tolist()
    print(f"[real] side-games with coach={len(D)}; coaches total={len(cnt)}, >=60 games={len(coaches)}; "
          f"median games/coach={cnt.median():.0f}, max={cnt.max()}")

    # ---- 1. fingerprint ----
    within = []
    for c in coaches:
        sub = D[D["coach"] == c].sort_values("date")
        cut = len(sub) // 2
        for kind, col in (("hero", "heroes"), ("style", "styles")):
            a, b = vdist(sub.iloc[:cut][col], kind), vdist(sub.iloc[cut:][col], kind)
            within.append({"coach": c, "kind": kind,
                           "js2": float(jensenshannon(a, b) ** 2),
                           "corr": float(np.corrcoef(a, b)[0, 1])})
    betw_hero, betw_style = [], []
    for i, a in enumerate(coaches):
        for b in coaches[i + 1:]:
            va = vdist(D[D.coach == a]["heroes"], "hero")
            vb = vdist(D[D.coach == b]["heroes"], "hero")
            betw_hero.append(float(jensenshannon(va, vb) ** 2))
            sa = vdist(D[D.coach == a]["styles"], "style")
            sb = vdist(D[D.coach == b]["styles"], "style")
            betw_style.append(float(jensenshannon(sa, sb) ** 2))
    W = pd.DataFrame(within)
    wh = W[W.kind == "hero"]; ws = W[W.kind == "style"]
    print(f"[real] HERO  within-coach drift JS2={wh.js2.median():.4f} corr={wh['corr'].median():+.3f} "
          f"| between-coach JS2={np.median(betw_hero):.4f}")
    print(f"[real] STYLE within-coach drift JS2={ws.js2.median():.4f} corr={ws['corr'].median():+.3f} "
          f"| between-coach JS2={np.median(betw_style):.4f}")

    # ---- 2. imitation: coach / team / global as-of prior ----
    chist, thist, ghist = defaultdict(Counter), defaultdict(Counter), Counter()
    hit = {"coach": 0, "team": 0, "global": 0}
    ll = {"coach": 0.0, "team": 0.0, "global": 0.0}
    n = 0
    for r in D.sort_values("date").itertuples(index=False):
        ch, th = chist[r.coach], thist[r.team]
        nc, nt, ng = max(sum(ch.values()), 1), max(sum(th.values()), 1), max(sum(ghist.values()), 1)
        gp = {h: (ghist.get(h, 0) + 1) / (ng + len(HEROES)) for h in HEROES}
        def dist(hist, tot, k=5):
            return {h: (hist.get(h, 0) + k * gp[h]) / (tot + k) for h in HEROES}
        dists = {"coach": dist(ch, nc), "team": dist(th, nt), "global": gp}
        for h in r.heroes:
            for name, dd in dists.items():
                hit[name] += int(sum(1 for hh in HEROES if dd[hh] > dd[h]) == 0)
                ll[name] += -np.log(max(dd[h], 1e-12))
            n += 1
        for h in r.heroes:
            ch[h] += 1; th[h] += 1; ghist[h] += 1
    print(f"[real] pick Top-1: " + "  ".join(f"{k}={hit[k]/n:.4f}" for k in hit))
    print(f"[real] pick logloss: " + " ".join(f"{k}={ll[k]/n:.4f}" for k in ll))

    # ---- 3. win prediction ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    gg = g.dropna(subset=["coach_blue", "coach_red"]).sort_values("date").copy()
    tr = (pd.to_datetime(gg["date"]) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    y = gg["blue_win"].to_numpy(float)
    Xb = np.column_stack([gg["elo_diff_blue"].to_numpy(float) / 100.0,
                          gg["game_index"].to_numpy(float),
                          (gg["blue_team_id"].astype(str) == gg["team1_id"].astype(str)).to_numpy(float),
                          (gg["series_score_blue_before"] - gg["series_score_red_before"]).to_numpy(float)])
    def onehot(col):
        vals = sorted(set(gg[col]))
        idx = {v: i for i, v in enumerate(vals)}
        O = np.zeros((len(gg), len(vals)))
        for i, (b, r) in enumerate(zip(gg[col], gg[col.replace("_blue", "_red")])):
            O[i, idx[b]] += 1; O[i, idx[r]] -= 1
        return O
    Oc = onehot("coach_blue"); Ot = onehot("blue_team") if "blue_team" in gg else None
    win = {}
    for name, X in (("global", Xb), ("+coach_FE", np.column_stack([Xb, Oc]))):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        win[name] = {"train": round(float(roc_auc_score(y[tr], m.predict_proba(sc.transform(X[tr]))[:, 1])), 4),
                     "test": round(float(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1])), 4)}
        print(f"[real] win {name:12s} train={win[name]['train']:.4f} test={win[name]['test']:.4f}")

    payload = {
        "source": str(TENURE), "n_side_games_with_coach": len(D),
        "n_coaches_total": len(cnt), "n_coaches_ge60": len(coaches),
        "median_games_per_coach": float(cnt.median()),
        "within_coach": W.to_dict("records"),
        "between_coach_hero_js2_median": float(np.median(betw_hero)),
        "between_coach_style_js2_median": float(np.median(betw_style)),
        "pick_top1": {k: v / n for k, v in hit.items()},
        "pick_logloss": {k: v / n for k, v in ll.items()},
        "win_prediction": win, "n_decisions": n,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[real] wrote {OUT}")


if __name__ == "__main__":
    main()
