"""BP formula, part 2: patch-level drift and the cost of deviating.

Part 1 (bp_formula_evolution.py) showed that a division-of-labour template
exists and drifts by YEAR.  This script fixes the two weaknesses noted there:

  1. use the real 35-patch calendar instead of calendar years
  2. test whether deviation from the template actually costs wins (the part-1
     analysis only measured how common a template is, not whether it is good)

Also quantifies "winning-recipe decay" at the style level: fit win ~ style
counts in patch p, then test on p+1 / p+2.

Usage: python scripts/bp_formula_deep.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/bp_formula_deep.json"
STYLES = sorted(["战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人",
                 "呆射", "游射", "开团辅", "保护辅", "功能辅"])


def load() -> pd.DataFrame:
    smap = {int(r.hero_id): str(r.train_style)
            for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples()}
    z = np.load(ROOT / "data/processed/patch_calendar.npz", allow_pickle=True)
    patch = dict(zip(z["dates"].tolist(), z["patch_id"].tolist()))
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    g["dstr"] = pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d")
    g["patch"] = g["dstr"].map(patch)
    rows = []
    for r in g.itertuples(index=False):
        for pref, side in (("blue", 0), ("red", 1)):
            hs = [int(x) for x in getattr(r, f"picks_{pref}")]
            st = Counter(smap.get(h, "?") for h in hs)
            row = {"match_id": r.match_id, "patch": r.patch, "side": side,
                   "win": float(r.blue_win) if side == 0 else 1 - float(r.blue_win),
                   "is_blue": 1.0 if side == 0 else 0.0,
                   "elo": float(r.elo_diff_blue) / 100.0 * (1 if side == 0 else -1),
                   "game_index": float(r.game_index),
                   "score_diff": (float(r.series_score_blue_before) - float(r.series_score_red_before))
                                 * (1 if side == 0 else -1)}
            for s in STYLES:
                row[f"s_{s}"] = float(st.get(s, 0))
            rows.append(row)
    return pd.DataFrame(rows)


def style_features(df: pd.DataFrame) -> np.ndarray:
    return df[[f"s_{s}" for s in STYLES]].to_numpy(float)


def lpm_cluster(df: pd.DataFrame, cols: list[str]) -> dict:
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])
    y = df["win"].to_numpy(float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros_like(X.T @ X)
    for mid in df["match_id"].unique():
        m = (df["match_id"] == mid).to_numpy()
        gg = X[m].T @ r[m]
        meat += np.outer(gg, gg)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return {"beta": b.tolist(), "se": se.tolist(), "names": ["intercept"] + cols}


def main() -> None:
    df = load().dropna(subset=["patch"])
    df["patch"] = df["patch"].astype(int)
    print(f"[deep] side-lineups={len(df)} patches={df['patch'].nunique()} "
          f"range {df['patch'].min()}-{df['patch'].max()}")

    # ---- 1. patch-level template drift ----
    S = style_features(df)
    pats = [tuple(sorted([s for s, c in zip(STYLES, row) for _ in range(int(c))])) for row in S]
    df["pat"] = pats
    vlist = [k for k, _ in Counter(pats).most_common()]
    vidx = {k: i for i, k in enumerate(vlist)}
    dist = {}
    for p, sub in df.groupby("patch"):
        v = np.zeros(len(vlist))
        for k, c in Counter(sub["pat"]).items():
            v[vidx[k]] = c
        dist[int(p)] = v
    rng = np.random.default_rng(11)
    ps = sorted(dist)
    # Split-half inside one patch is dominated by finite-sample noise at this
    # granularity (n~200-600, 300 patterns), so it is NOT a valid baseline.
    # Use a size-matched permutation null: pool two adjacent patches, split at
    # random into the SAME two sizes, and recompute JS.
    pool_pats = {p: df.loc[df["patch"] == p, "pat"].tolist() for p in ps}
    js_adj = []
    for a, b in zip(ps[:-1], ps[1:]):
        pa = dist[a] / dist[a].sum(); pb = dist[b] / dist[b].sum()
        obs = float(jensenshannon(pa, pb) ** 2)
        pooled = pool_pats[a] + pool_pats[b]
        na = len(pool_pats[a])
        nulls = []
        for _ in range(300):
            order = rng.permutation(len(pooled))
            x = [pooled[i] for i in order[:na]]
            y = [pooled[i] for i in order[na:]]
            ca, cb = Counter(x), Counter(y)
            vx, vy = np.zeros(len(vlist)), np.zeros(len(vlist))
            for k, c in ca.items(): vx[vidx[k]] = c
            for k, c in cb.items(): vy[vidx[k]] = c
            nulls.append(float(jensenshannon(vx / vx.sum(), vy / vy.sum()) ** 2))
        nulls = np.asarray(nulls)
        js_adj.append({"pair": f"{a}-{b}", "js2": obs,
                       "null_median": float(np.median(nulls)),
                       "null_p95": float(np.quantile(nulls, 0.95)),
                       "p": float((nulls >= obs).mean())})
    baseline = float(np.median([x["null_median"] for x in js_adj]))
    print(f"[deep] adjacent patch JS2 median={np.median([x['js2'] for x in js_adj]):.4f} "
          f"vs size-matched null median={baseline:.4f}")
    big = [x for x in js_adj if x["p"] < 0.05]
    print(f"[deep] adjacent pairs significant vs permutation null: {len(big)}/{len(js_adj)} "
          f"-> {[x['pair'] for x in big]}")

    # ---- 2. cost of deviating from the season's top template ----
    df["yr"] = df["match_id"].astype(str).str[:4].astype(int)
    top_sets = {}
    for y, sub in df.groupby("yr"):
        c = Counter(sub["pat"])
        cum, tops = 0, []
        for k, n in c.most_common():
            tops.append(k); cum += n
            if cum / len(sub) >= 0.30:
                break
        top_sets[int(y)] = set(tops)
    df["on_template"] = [int(p in top_sets[int(y)]) for p, y in zip(df["pat"], df["yr"])]
    for y, sub in df.groupby("yr"):
        a = sub[sub.on_template == 1]["win"].mean()
        b = sub[sub.on_template == 0]["win"].mean()
        print(f"[deep] year {y}: on-template n={int(sub.on_template.sum())} win={a:.4f} "
              f"| off n={int((1-sub.on_template).sum())} win={b:.4f} | diff={a-b:+.4f}")
    ctrl = ["elo", "is_blue", "game_index", "score_diff", "s_战边", "s_坦边", "s_刺野",
            "s_战野", "s_坦野", "s_法核", "s_工具人", "s_呆射", "s_游射", "s_开团辅",
            "s_保护辅", "s_功能辅"]
    fit = lpm_cluster(df, ["on_template"] + ctrl)
    i = fit["names"].index("on_template")
    print(f"[deep] on_template beta={fit['beta'][i]:+.4f} ± {fit['se'][i]:.4f}")

    # ---- 3. style-level winning recipe and its decay across patches ----
    Xs = style_features(df)
    ys = df["win"].to_numpy()
    coef_by_patch = {}
    for p, sub in df.groupby("patch"):
        idx = df.index[df["patch"] == p]
        if len(idx) < 120:
            continue
        m = Ridge(alpha=30.0).fit(Xs[idx], ys[idx])
        coef_by_patch[int(p)] = dict(zip(STYLES, m.coef_.round(4).tolist()))
    ps = sorted(coef_by_patch)
    corr_adj = []
    for a, b in zip(ps[:-1], ps[1:]):
        va = np.array([coef_by_patch[a][s] for s in STYLES])
        vb = np.array([coef_by_patch[b][s] for s in STYLES])
        corr_adj.append(float(np.corrcoef(va, vb)[0, 1]))
    print(f"[deep] adjacent-patch correlation of style win-coefficients: "
          f"median={np.median(corr_adj):+.3f}, mean={np.mean(corr_adj):+.3f}")

    # predictive decay at patch granularity
    decay = {}
    for p in ps:
        tr = (df["patch"] == p).to_numpy()
        if tr.sum() < 120:
            continue
        m = Ridge(alpha=30.0).fit(Xs[tr], ys[tr])
        row = {"n": int(tr.sum()), "in": round(float(roc_auc_score(ys[tr], m.predict(Xs[tr]))), 4)}
        for gap in (1, 2, 4):
            q = p + gap
            te = (df["patch"] == q).to_numpy()
            if te.sum() >= 80:
                row[f"+{gap}"] = round(float(roc_auc_score(ys[te], m.predict(Xs[te]))), 4)
        decay[p] = row
    for p, row in list(decay.items())[:8]:
        print(f"[deep] patch {p}: {row}")

    payload = {
        "n_side_lineups": len(df), "n_patches": df["patch"].nunique(),
        "patch_js_adjacent": js_adj, "patch_js_null_median": baseline,
        "significant_pairs": [x["pair"] for x in big],
        "on_template_by_year": {str(y): {
            "n_on": int(sub.on_template.sum()), "win_on": float(sub[sub.on_template == 1]["win"].mean()),
            "n_off": int((1 - sub.on_template).sum()), "win_off": float(sub[sub.on_template == 0]["win"].mean())}
            for y, sub in df.groupby("yr")},
        "on_template_lpm": fit,
        "style_coef_adjacent_patch_corr": corr_adj,
        "patch_predictive_decay": {str(k): v for k, v in decay.items()},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[deep] wrote {OUT}")


if __name__ == "__main__":
    main()
