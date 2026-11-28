"""把每个战队当专家（MoE）是否可行：异质性 + 时间稳定性 + 预测检验。

前提检查（不做这些就建 MoE 等于给过拟合加参数）：
  1. 样本量：每队够不够训一个专家
  2. 队伍间异质性：不同队的英雄/分工偏好分布是否真的不同
  3. 时间稳定性：队伍前半段偏好能否预测后半段（MoE 专家会不会过期）
  4. 预测增量：as-of 自己队伍偏好能否提高 pick / win 预测

Usage: python scripts/team_moe_feasibility.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/team_moe_feasibility.json"
HEROES = sorted(int(r.hero_id) for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples())
HIDX = {h: i for i, h in enumerate(HEROES)}
STYLES = sorted(["战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人",
                 "呆射", "游射", "开团辅", "保护辅", "功能辅"])
SMAP = {int(r.hero_id): str(r.train_style) for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples()}
SSTYLE = {s: i for i, s in enumerate(STYLES)}


def load():
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    rows = []
    for r in g.itertuples(index=False):
        for side, team in (("blue", str(r.blue_team_id)), ("red", str(r.red_team_id))):
            hs = [int(h) for h in getattr(r, f"picks_{side}")]
            rows.append({"team": team, "date": pd.Timestamp(str(r.date)[:10]),
                         "heroes": hs, "styles": [SMAP.get(h, "?") for h in hs],
                         "mid": r.match_id})
    return g, pd.DataFrame(rows)


def freq_vec(rows, kind):
    v = np.zeros(len(HEROES) if kind == "hero" else len(STYLES))
    for rec in rows:
        for x in rec:
            v[HIDX[x] if kind == "hero" else SSTYLE[x]] += 1
    return v / max(v.sum(), 1)


def main() -> None:
    g, D = load()
    counts = D["team"].value_counts()
    teams = counts[counts >= 100].index.tolist()
    print(f"[moe] teams total={len(counts)} with>=100 games={len(teams)} "
          f"median games={counts.median():.0f}")

    # ---- 1. between-team vs within-team split-half JS ----
    between, within = [], []
    rng = np.random.default_rng(0)
    for t in teams:
        sub = D[D["team"] == t].sort_values("date")
        cut = len(sub) // 2
        h1, h2 = sub.iloc[:cut], sub.iloc[cut:]
        for kind in ("hero", "style"):
            v1 = freq_vec(h1["heroes" if kind == "hero" else "styles"], kind)
            v2 = freq_vec(h2["heroes" if kind == "hero" else "styles"], kind)
            within.append({"team": t, "kind": kind,
                           "js2": float(jensenshannon(v1, v2) ** 2),
                           "corr": float(np.corrcoef(v1, v2)[0, 1])})
    for i, a in enumerate(teams):
        for b in teams[i + 1:]:
            va = freq_vec(D[D["team"] == a]["heroes"], "hero")
            vb = freq_vec(D[D["team"] == b]["heroes"], "hero")
            between.append(float(jensenshannon(va, vb) ** 2))
    W = pd.DataFrame(within)
    print(f"[moe] hero: within-team temporal JS2 median="
          f"{W[W.kind=='hero']['js2'].median():.4f}  corr median={W[W.kind=='hero']['corr'].median():+.3f}")
    print(f"[moe] style: within-team temporal JS2 median="
          f"{W[W.kind=='style']['js2'].median():.4f}  corr median={W[W.kind=='style']['corr'].median():+.3f}")
    print(f"[moe] between-team hero JS2 median={np.median(between):.4f}")

    # ---- 2. permutation null for temporal split (is drift beyond noise?) ----
    drift_p = []
    for t in teams:
        sub = D[D["team"] == t].sort_values("date")
        cut = len(sub) // 2
        recs = sub["heroes"].tolist()
        obs = jensenshannon(freq_vec(recs[:cut], "hero"), freq_vec(recs[cut:], "hero")) ** 2
        nulls = []
        for _ in range(200):
            perm = rng.permutation(recs)
            nulls.append(jensenshannon(freq_vec(perm[:cut], "hero"),
                                       freq_vec(perm[cut:], "hero")) ** 2)
        drift_p.append({"team": t, "obs": float(obs),
                        "null_median": float(np.median(nulls)),
                        "p": float(np.mean(np.asarray(nulls) >= obs))})
    sig = [x for x in drift_p if x["p"] < 0.05]
    print(f"[moe] teams with significant temporal drift: {len(sig)}/{len(teams)} "
          f"-> {[x['team'] for x in sig]}")

    # ---- 3. predictive test: as-of team preference vs global prior on picks ----
    # For each game decision, use the team's OWN prior picks (expanding, strictly
    # before date) as a distribution; measure Top-1 / log-loss on the actual pick,
    # compared to a global as-of prior.
    team_hist = {}
    global_hist = Counter()
    hits_team = hits_global = 0
    n = 0
    ll_team = ll_global = 0.0
    for r in D.sort_values("date").itertuples(index=False):
        t, day = r.team, r.date
        hist = team_hist.setdefault(t, Counter())
        tot_t = max(sum(hist.values()), 1)
        tot_g = max(sum(global_hist.values()), 1)
        for h in r.heroes:
            p_t = (hist.get(h, 0) + 5 * (global_hist.get(h, 0) + 1) / (tot_g + len(HEROES))) / (tot_t + 5)
            p_g = (global_hist.get(h, 0) + 1) / (tot_g + len(HEROES))
            # actual choice from team prior? rank among all heroes
            rank_t = sum(1 for hh in HEROES if
                         (hist.get(hh, 0) + 5 * (global_hist.get(hh, 0) + 1) / (tot_g + len(HEROES))) / (tot_t + 5) > p_t)
            rank_g = sum(1 for hh in HEROES if (global_hist.get(hh, 0) + 1) / (tot_g + len(HEROES)) > p_g)
            hits_team += int(rank_t == 0); hits_global += int(rank_g == 0)
            ll_team += -np.log(p_t); ll_global += -np.log(p_g)
            n += 1
        for h in r.heroes:
            hist[h] += 1; global_hist[h] += 1
    print(f"[moe] pick Top-1: team-asof={hits_team/n:.4f}  global={hits_global/n:.4f}")
    print(f"[moe] pick logloss: team-asof={ll_team/n:.4f}  global={ll_global/n:.4f}")

    # ---- 4. direct MoE test: team identity / team-specific slope on WIN ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    gg = g.sort_values("date").copy()
    tr = (pd.to_datetime(gg["date"]) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    teams_all = sorted(set(gg.team1_id) | set(gg.team2_id))
    tid = {t: i for i, t in enumerate(teams_all)}
    y = gg["blue_win"].to_numpy(float)
    Xb = np.column_stack([gg["elo_diff_blue"].to_numpy(float) / 100.0,
                          gg["game_index"].to_numpy(float),
                          (gg["blue_team_id"].astype(str) == gg["team1_id"].astype(str)).to_numpy(float),
                          (gg["series_score_blue_before"] - gg["series_score_red_before"]).to_numpy(float)])
    onehot = np.zeros((len(gg), len(teams_all)))
    for i, r in enumerate(gg.itertuples(index=False)):
        onehot[i, tid[r.blue_team_id]] += 1
        onehot[i, tid[r.red_team_id]] -= 1
    X_team = np.column_stack([Xb, onehot])
    # team-specific Elo slope: 17 main teams only, others share global slope
    main = [t for t in teams if t in tid]
    X_slope = np.column_stack([Xb, onehot] + [
        onehot[:, tid[t]] * Xb[:, 0:1] for t in main])
    win_auc = {}
    for name, X in (("global", Xb), ("+team_FE", X_team), ("+team_slope", X_slope)):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        win_auc[name] = {"train": round(float(roc_auc_score(y[tr], m.predict_proba(sc.transform(X[tr]))[:, 1])), 4),
                         "test": round(float(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1])), 4)}
        print(f"[moe] win {name:12s} train={win_auc[name]['train']:.4f} test={win_auc[name]['test']:.4f}")

    payload = {"win_prediction": win_auc,
        "n_teams_total": len(counts), "n_teams_ge100": len(teams),
        "team_game_median": float(counts.median()),
        "within_temporal": W.to_dict("records"),
        "between_team_hero_js2_median": float(np.median(between)),
        "temporal_drift_tests": drift_p,
        "pick_top1": {"team_asof": hits_team / n, "global": hits_global / n, "n": n},
        "pick_logloss": {"team_asof": ll_team / n, "global": ll_global / n},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[moe] wrote {OUT}")


if __name__ == "__main__":
    main()
