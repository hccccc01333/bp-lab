# -*- coding: utf-8 -*-
"""Audit the unexpected HGB AUC 0.633 on fresh data (positive-result leakage check)."""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from d3_common import OUT, load_fresh_labeled, json_dump

fresh = load_fresh_labeled()
# Is master_score game-level constant?
spread = fresh.groupby(fresh.game_id.str.rsplit("_", n=1).str[0]).master_score.nunique()
print("master_score unique per game:", spread.value_counts().to_dict())

HERO_IDS = sorted(set(h for ps in fresh.picks for h in ps))
HIDX = {h: i for i, h in enumerate(HERO_IDS)}
Xh = np.zeros((len(fresh), len(HERO_IDS)), dtype=np.float32)
for i, ps in enumerate(fresh.picks):
    for h in ps:
        Xh[i, HIDX[h]] = 1.0
Xs = fresh.master_score.to_numpy(float).reshape(-1, 1)
y = fresh.win.to_numpy(int)
games = fresh.game_id.str.rsplit("_", n=1).str[0].to_numpy()


def run(X, y, label, seed=42, model="hgb"):
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, games):
        clf = (HistGradientBoostingClassifier(max_iter=50, max_depth=3, learning_rate=0.1,
                                              random_state=seed) if model == "hgb"
               else LogisticRegression(C=0.1, max_iter=400, solver="liblinear"))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    print(f"{label:<38} AUC={roc_auc_score(y, oof):.5f}")
    return roc_auc_score(y, oof)


res = {}
res["hgb_hero"] = run(Xh, y, "HGB hero only")
res["hgb_strength"] = run(Xs, y, "HGB master_score only")
res["hgb_hero_strength"] = run(np.hstack([Xh, Xs]), y, "HGB hero+master_score")
res["log_hero"] = run(Xh, y, "Logistic hero only", model="log")

# Permutation test: swap the two teams' win labels within each game (destroys true signal)
rng = np.random.default_rng(7)
for rep in range(5):
    yp = y.copy()
    gdf = pd.DataFrame(dict(game=games, idx=np.arange(len(y))))
    # swap winners within each game deterministically
    for game, grp in gdf.groupby("game"):
        i0, i1 = grp.idx.iloc[0], grp.idx.iloc[1]
        yp[i0], yp[i1] = y[i1], y[i0]
    res[f"hgb_hero_perm{rep}"] = run(Xh, yp, f"HGB hero SWAPPED-win rep{rep}")

# Alternative: random relabeling at game level (random winner, 50/50)
for rep in range(3):
    yr = y.copy()
    gdf = pd.DataFrame(dict(game=games, idx=np.arange(len(y))))
    for game, grp in gdf.groupby("game"):
        i0, i1 = grp.idx.iloc[0], grp.idx.iloc[1]
        flip = rng.integers(0, 2)
        if flip:
            yr[i0], yr[i1] = yr[i1], yr[i0]
    res[f"hgb_hero_random{rep}"] = run(Xh, yr, f"HGB hero RANDOM-win rep{rep}")

json_dump(res, os.path.join(OUT, "findings", "D3_audit_hgb.json"))
