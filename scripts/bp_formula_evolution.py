"""Is there a KPL "BP formula" at the division-of-labour level, and does it drift?

 idea
 ----
 pick slots are NOT roles, but 133 heroes map to 12 canonical styles
 (data/kb/hero_roles_133.csv: 战边/坦边/.../功能辅).  If a "formula" exists,
 real 5-hero lineups should concentrate on a handful of STYLE MULTISETS far
 more than random lineups drawn from the same hero marginals.  If the formula
 evolves, between-season divergence of that multiset distribution should be
 much larger than the within-season split-half baseline.

 outputs
 -------
 * concentration: distinct patterns, top-k coverage, entropy vs two null models
 * most common formulas per season
 * Jensen-Shannon divergence: between seasons vs within-season split-half
 * predictive decay: fit win ~ style multiset on season t, test on t and t+1
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/bp_formula_evolution.json"


def style_map() -> dict[int, str]:
    c = pd.read_csv(ROOT / "data/kb/hero_roles_133.csv")
    return {int(r.hero_id): str(r.train_style) for r in c.itertuples()}


def lineups(g: pd.DataFrame, smap: dict[int, str]):
    """Return (styles_key, hero_ids, year, win) per side."""
    rows = []
    for r in g.itertuples(index=False):
        year = int(str(r.date)[:4])
        for prefix, side in (("blue", 0), ("red", 1)):
            hs = [int(x) for x in getattr(r, f"picks_{prefix}")]
            st = tuple(sorted(smap.get(h, "?") for h in hs))
            win = float(r.blue_win) if side == 0 else 1.0 - float(r.blue_win)
            rows.append({"styles": st, "heroes": tuple(sorted(hs)),
                         "year": year, "side": side, "win": win})
    return pd.DataFrame(rows)


def concentration(patterns: Counter, n: int) -> dict:
    p = np.array(list(patterns.values()), float) / n
    h = float(-(p * np.log(p)).sum())
    top = sorted(patterns.values(), reverse=True)
    return {
        "n": n,
        "distinct": len(patterns),
        "top1": top[0] / n,
        "top5": sum(top[:5]) / n,
        "top10": sum(top[:10]) / n,
        "entropy_nats": h,
        "max_entropy_nats": float(np.log(len(patterns))),
    }


def entropy_of_counts(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-year", type=int, default=2022)
    args = ap.parse_args()

    smap = style_map()
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (pd.to_datetime(g["date"]).dt.year >= args.min_year)].copy()
    L = lineups(g, smap)
    print(f"[formula] games={len(g)} side-lineups={len(L)} styles={len(set(smap.values()))}")

    all_pat = Counter(L["styles"])
    real = concentration(all_pat, len(L))
    print("[formula] real concentration:", {k: round(v, 4) if isinstance(v, float) else v
                                            for k, v in real.items()})

    # null 1: uniform over the 133 heroes; null 2: sample from per-season
    # hero marginals (keeps popularity but destroys composition rules)
    rng = np.random.default_rng(7)
    heroes = np.array(sorted(smap))
    styles = np.array([smap[h] for h in heroes])
    n = len(L)
    null_u = Counter()
    null_m = Counter()
    year_counts = g.groupby(pd.to_datetime(g["date"]).dt.year)["date"].size().to_dict()
    hero_year = {}
    for y in year_counts:
        gy = g[pd.to_datetime(g["date"]).dt.year == y]
        c = Counter(int(h) for hs in gy["picks_blue"] for h in hs)
        c.update(int(h) for hs in gy["picks_red"] for h in hs)
        vals = np.array(sorted(c)); probs = np.array([c[int(v)] for v in vals], float)
        hero_year[y] = (vals, probs / probs.sum())
    years = L["year"].to_numpy()
    for i in range(n):
        y = int(years[i])
        vals, pr = hero_year[y]
        for target, pool, prb in ((null_u, heroes, None), (null_m, vals, pr)):
            hs = pool if prb is None else rng.choice(pool, 5, replace=False, p=prb)
            if prb is None:
                hs = rng.choice(pool, 5, replace=False)
            target[tuple(sorted(styles[[np.where(heroes == int(h))[0][0] for h in hs]]))] += 1
    print("[formula] null(uniform) top5/top10:",
          round(sum(sorted(null_u.values(), reverse=True)[:5]) / n, 4),
          round(sum(sorted(null_u.values(), reverse=True)[:10]) / n, 4))
    print("[formula] null(marginals) top5/top10:",
          round(sum(sorted(null_m.values(), reverse=True)[:5]) / n, 4),
          round(sum(sorted(null_m.values(), reverse=True)[:10]) / n, 4))

    # per-season distributions on the GLOBAL style-multiset vocabulary
    vocab = sorted(all_pat)
    vix = {k: i for i, k in enumerate(vocab)}
    season_dist = {}
    for y, sub in L.groupby("year"):
        v = np.zeros(len(vocab))
        for k, c in Counter(sub["styles"]).items():
            v[vix[k]] = c
        season_dist[int(y)] = v

    # JS divergence between seasons vs within-season split-half baseline
    js = {}
    ys = sorted(season_dist)
    for a, b in combinations(ys, 2):
        pa = season_dist[a] / season_dist[a].sum()
        pb = season_dist[b] / season_dist[b].sum()
        js[f"{a}-{b}"] = float(jensenshannon(pa, pb) ** 2)
    baseline = []
    for y, sub in L.groupby("year"):
        idx = rng.permutation(len(sub))
        h1, h2 = sub.iloc[idx[:len(sub)//2]], sub.iloc[idx[len(sub)//2:]]
        v1, v2 = np.zeros(len(vocab)), np.zeros(len(vocab))
        for k, c in Counter(h1["styles"]).items(): v1[vix[k]] = c
        for k, c in Counter(h2["styles"]).items(): v2[vix[k]] = c
        baseline.append(float(jensenshannon(v1 / v1.sum(), v2 / v2.sum()) ** 2))
    baseline_mean = float(np.mean(baseline))
    print(f"[formula] JS between seasons: {[round(v,4) for v in js.values()]}")
    print(f"[formula] within-season split-half JS baseline = {baseline_mean:.4f}")

    top_by_year = {}
    for y in ys:
        sub = L[L["year"] == y]
        c = Counter(sub["styles"])
        top_by_year[y] = [{"styles": "+".join(k), "n": int(v), "frac": round(v / len(sub), 4)}
                          for k, v in c.most_common(5)]

    # predictive decay: win ~ style multiset (ridge) trained on year t
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    X = np.zeros((len(L), len(vocab)))
    for i, k in enumerate(L["styles"]):
        X[i, vix[k]] = 1
    yv = L["win"].to_numpy()
    decay = {}
    for y in ys:
        tr = (L["year"] == y).to_numpy()
        m = Ridge(alpha=20.0).fit(X[tr], yv[tr])
        row = {"n_train": int(tr.sum())}
        for ye in ys:
            te = (L["year"] == ye).to_numpy()
            if te.sum() < 30:
                continue
            row[str(ye)] = round(float(roc_auc_score(yv[te], m.predict(X[te]))), 4)
        decay[y] = row
    print("[formula] predictive decay (rows=train year, cols=test year):")
    for y, row in decay.items():
        print(" ", y, row)

    payload = {
        "real": real,
        "null_uniform": concentration(null_u, n),
        "null_marginals": concentration(null_m, n),
        "js_between_seasons": js,
        "js_within_season_baseline": baseline_mean,
        "top_formulas_by_year": {str(k): v for k, v in top_by_year.items()},
        "predictive_decay": {str(k): v for k, v in decay.items()},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[formula] wrote {OUT}")


if __name__ == "__main__":
    main()
