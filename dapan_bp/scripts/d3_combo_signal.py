# -*- coding: utf-8 -*-
"""D3 Task 6: re-test 'combo has independent win signal' on 4,688 fresh games.
Dig into the negative result: sample size, pair selection, domain (pro coordination),
model class. Cross-fitted pair selection avoids selection leakage.
"""
from __future__ import annotations

import itertools
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from d3_common import (OUT, load_hero_kb, load_kpl_teams, load_fresh_labeled,
                       mine_combos, json_dump)

kb = load_hero_kb()
fresh = load_fresh_labeled()  # TRUE team win, 2976 games
kpl = load_kpl_teams()

HERO_IDS = sorted(set(h for t in [fresh, kpl] for ps in t.picks for h in ps))
HIDX = {h: i for i, h in enumerate(HERO_IDS)}
NH = len(HERO_IDS)


def hero_matrix(df, n=NH):
    X = np.zeros((len(df), n), dtype=np.float32)
    for i, ps in enumerate(df.picks):
        for h in ps:
            if h in HIDX:
                X[i, HIDX[h]] = 1.0
    return X


def strength_column(df):
    # KPL: pre-game Elo difference; fresh: master score (own team) -- both are weak/no signal
    if "elo_diff" in df.columns:
        return df.elo_diff.to_numpy(dtype=float).reshape(-1, 1)
    if "master_score" in df.columns:
        return df.master_score.to_numpy(dtype=float).reshape(-1, 1)
    return np.zeros((len(df), 1))


def mine_pair_ids(train_df, min_n):
    agg = defaultdict(int)
    for ps in train_df.picks:
        for c in itertools.combinations(sorted(set(ps)), 2):
            agg[c] += 1
    return [k for k, v in agg.items() if v >= min_n]


def pair_matrix(df, pairs):
    pidx = {p: i for i, p in enumerate(pairs)}
    X = np.zeros((len(df), len(pairs)), dtype=np.float32)
    for i, ps in enumerate(df.picks):
        s = set(ps)
        for p in itertools.combinations(sorted(s), 2):
            j = pidx.get(p)
            if j is not None:
                X[i, j] = 1.0
    return X


def cv_auc(df, pair_mode="crossfit", min_n=40, given_pairs=None,
           include_hero=True, include_strength=True, model="lr",
           n_splits=5, seed=42, sample_frac=1.0):
    """Cross-fitted pair selection by game group; returns OOF AUC and per-fold AUCs."""
    d = df.copy()
    d["game"] = d.game_id.str.rsplit("_", n=1).str[0]
    if sample_frac < 1.0:
        games = d.game.unique()
        rng = np.random.default_rng(seed)
        keep = set(rng.choice(games, size=int(len(games) * sample_frac), replace=False))
        d = d[d.game.isin(keep)].reset_index(drop=True)
    y = d.win.to_numpy(dtype=int)
    groups = d.game.to_numpy()
    Xh = hero_matrix(d) if include_hero else np.zeros((len(d), 0), dtype=np.float32)
    Xs = strength_column(d) if include_strength else np.zeros((len(d), 0), dtype=np.float32)
    oof = np.full(len(d), np.nan)
    fold_aucs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(Xh, y, groups):
        if pair_mode == "crossfit":
            pairs = mine_pair_ids(d.iloc[tr], min_n)
        elif pair_mode == "given":
            pairs = given_pairs or []
        else:
            pairs = []
        Xp = pair_matrix(d, pairs) if pairs else np.zeros((len(d), 0), dtype=np.float32)
        X = np.hstack([Xh, Xp, Xs])
        if model == "lr":
            clf = LogisticRegression(C=0.1, max_iter=400, solver="liblinear")
        else:
            clf = HistGradientBoostingClassifier(max_iter=50, max_depth=3,
                                                 learning_rate=0.1, random_state=seed)
        clf.fit(X[tr], y[tr])
        pr = clf.predict_proba(X[te])[:, 1]
        oof[te] = pr
        fold_aucs.append(float(roc_auc_score(y[te], pr)))
    return dict(auc=float(roc_auc_score(y, oof)), folds=fold_aucs, n=len(d),
                n_pairs_per_fold=None, oof=oof, y=y, games=groups)


def paired_auc_ci(res_a, res_b, n_boot=2000, seed=7):
    """Cluster bootstrap over games for AUC(a)-AUC(b) using identical OOF predictions."""
    assert np.array_equal(res_a["y"], res_b["y"])
    y, pa, pb = res_a["y"], res_a["oof"], res_b["oof"]
    games, gi = np.unique(res_a["games"], return_inverse=True)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(600):
        pick = rng.integers(0, len(games), size=len(games))
        mask = np.isin(gi, pick)
        if len(np.unique(y[mask])) < 2:
            continue
        diffs.append(roc_auc_score(y[mask], pa[mask]) - roc_auc_score(y[mask], pb[mask]))
    return (float(np.mean(diffs)), float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


# External pair sets (no leakage into fresh evaluation)
kpl_recent = kpl[kpl.year >= 2025]
kpl_pairs_ext = mine_pair_ids(kpl_recent, min_n=30)
partner_pairs = [tuple(sorted(p)) for p in kb["partner"]]

result = {"meta": {
    "data": "peak_bp_fresh 2976 games with TRUE team win (5952 team-games); KPL games.parquet 9857 (19714 team-games)",
    "label_warning": "raw target_won in peak_bp_fresh is game-level; using player_bp_peak winCamp join",
    "model": "L2 logistic regression C=0.1; 5-fold GroupKFold by game (both teams same fold)",
    "pair_selection": "crossfit: pairs with n>=40 mined inside each training fold (no leakage)",
    "baseline_reference": "docs/peak_combo_value.md: CV AUC 0.5362 vs 0.5361 (2959 games, structured model)",
}}
R = {}

R["fresh_hero_only"] = cv_auc(fresh, pair_mode="none")
R["fresh_hero_plus_pairs_cf"] = cv_auc(fresh, pair_mode="crossfit", min_n=40)
R["fresh_pairs_only_cf"] = cv_auc(fresh, pair_mode="crossfit", min_n=40,
                                  include_hero=False, include_strength=False)
R["fresh_hero_plus_kpl_pairs"] = cv_auc(fresh, pair_mode="given", given_pairs=kpl_pairs_ext)
R["fresh_hero_plus_official_partners"] = cv_auc(fresh, pair_mode="given", given_pairs=partner_pairs)
R["fresh_hgb_hero"] = cv_auc(fresh, pair_mode="none", model="hgb")
R["fresh_hgb_hero_plus_pairs"] = cv_auc(fresh, pair_mode="crossfit", min_n=40, model="hgb")

R["kpl_hero_plus_elo"] = cv_auc(kpl, pair_mode="none")
R["kpl_hero_plus_elo_plus_pairs_cf"] = cv_auc(kpl, pair_mode="crossfit", min_n=40)

# learning curve (sample-size explanation)
R["learning_curve"] = {}
for frac in [0.25, 0.5, 1.0]:
    a = cv_auc(fresh, pair_mode="none", sample_frac=frac)
    b = cv_auc(fresh, pair_mode="crossfit", min_n=40, sample_frac=frac)
    d, lo, hi = paired_auc_ci(b, a)
    R["learning_curve"][str(frac)] = dict(base_auc=round(a["auc"], 5),
                                          pair_auc=round(b["auc"], 5),
                                          delta=round(d, 5), ci95=[round(lo, 5), round(hi, 5)],
                                          n_games=a["n"] // 2)

# paired deltas for headline comparisons
d, lo, hi = paired_auc_ci(R["fresh_hero_plus_pairs_cf"], R["fresh_hero_only"])
R["delta_fresh_pairs_cf"] = dict(delta=round(d, 5), ci95=[round(lo, 5), round(hi, 5)])
d, lo, hi = paired_auc_ci(R["fresh_hero_plus_kpl_pairs"], R["fresh_hero_only"])
R["delta_fresh_kpl_pairs"] = dict(delta=round(d, 5), ci95=[round(lo, 5), round(hi, 5)])
d, lo, hi = paired_auc_ci(R["fresh_hero_plus_official_partners"], R["fresh_hero_only"])
R["delta_fresh_official_partners"] = dict(delta=round(d, 5), ci95=[round(lo, 5), round(hi, 5)])
d, lo, hi = paired_auc_ci(R["kpl_hero_plus_elo_plus_pairs_cf"], R["kpl_hero_plus_elo"])
R["delta_kpl_pairs_cf"] = dict(delta=round(d, 5), ci95=[round(lo, 5), round(hi, 5)])
d, lo, hi = paired_auc_ci(R["fresh_hgb_hero_plus_pairs"], R["fresh_hgb_hero"])
R["delta_fresh_hgb_pairs"] = dict(delta=round(d, 5), ci95=[round(lo, 5), round(hi, 5)])

for k, v in list(R.items()):
    if isinstance(v, dict) and "oof" in v:
        v.pop("oof")
        v["auc"] = round(v["auc"], 5)
        v["folds"] = [round(x, 5) for x in v["folds"]]
result["experiments"] = R
json_dump(result, os.path.join(OUT, "findings", "D3_combo_signal.json"))

for k, v in R.items():
    if isinstance(v, dict) and "auc" in v:
        print(f"{k:<38} AUC={v['auc']} n={v['n']} folds={v['folds']}")
    elif k.startswith("delta") or k == "learning_curve":
        print(k, v)
print("n KPL external pairs", len(kpl_pairs_ext), "official partner pairs", len(partner_pairs))
