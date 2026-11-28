# -*- coding: utf-8 -*-
"""D13 common utilities: fresh-window loader (D8-compatible) + ceiling/entropy helpers.

Isolation rules (see CONSTITUTION.md):
  * Only reads data under dapan_bp/data; writes only under dapan_bp.
  * Never uses target_won / winCamp (next-hand prediction needs no win label).
  * D8 model architecture is FROZEN: train stats come from peak games < 2026-11-01;
    the fresh window >= 2026-11-11 never enters training or feature statistics.
"""
from __future__ import annotations

import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from d8_common import (BASE, FIND, OUT, PHASES, load_games, split_games,
                       load_roles, load_external, build_train_stats, build_matrix,
                       evaluate_rankings, decision_keys, save_json)

FRESH = os.path.join(BASE, "peak_bp_fresh.parquet")


def load_fresh_games(min_date=None, max_date=None):
    """Convert peak_bp_fresh rows into D8's `games` structure.

    Fresh has NO global_order column, but row order within each game is 100% the
    fixed BP template (verified D6: ban6/pick6/ban4/pick4, fixed team sequence).
    We therefore assign global_order = file row index within game (0..19).
    A single new hero id=646 appears only in fresh (70 pick hands on >=11-11);
    callers must include it in the candidate pool when evaluating fresh.
    """
    p = pd.read_parquet(FRESH).sort_index()
    games = []
    for gk, sub in p.groupby("game_key", sort=False):
        sub = sub.sort_index()
        d = pd.to_datetime(sub.date.iloc[0], errors="coerce")
        date = d.date() if pd.notna(d) else None
        if min_date is not None and date is not None and date < min_date:
            continue
        if max_date is not None and date is not None and date > max_date:
            continue
        acts, cnt = [], defaultdict(int)
        for i, (_, row) in enumerate(sub.iterrows()):
            go = i
            team, kind = row["team"], row["kind"]
            acts.append(dict(global_order=go, team=team, kind=kind,
                             hero_id=int(row.hero_id), order=cnt[(team, kind)],
                             phase=PHASES[go]))
            cnt[(team, kind)] += 1
        games.append(dict(game_key=gk, date=date, ts=float(str(gk).split("-")[0]),
                          actions=acts, master=float(sub.master_score.iloc[0])))
    games.sort(key=lambda g: g["ts"])
    return games


def ranks_from_scores(meta, y, sc):
    """Rebuild per-decision ranked candidate lists (rows contiguous by decision)."""
    keys = decision_keys(meta)
    rk, tg = [], []
    s = 0
    for e in range(1, len(keys) + 1):
        if e < len(keys) and keys[e] == keys[s]:
            continue
        heroes = np.array([m[4] for m in meta[s:e]], dtype=np.int64)
        o = np.lexsort((heroes, -np.asarray(sc[s:e])))
        pos = np.where(np.asarray(y[s:e]) == 1)[0]
        if len(pos) == 1:
            rk.append(heroes[o])
            gk, go, kind, actor, _ = meta[s]
            tg.append((gk, go, kind, actor, int(heroes[pos[0]])))
        s = e
    return rk, tg


def fit_predict(Xtr, ytr, Xte, cols, model, IDX):
    """Same estimators/hyper-parameters as D8 (d8_crosssplit.fit)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from lightgbm import LGBMClassifier
    ci = [IDX[c] for c in cols]
    if model == "lgbm":
        clf = LGBMClassifier(n_estimators=180, learning_rate=.05, num_leaves=15,
                             min_child_samples=80, subsample=.9, colsample_bytree=.9,
                             random_state=42, verbose=-1, n_jobs=4)
        clf.fit(Xtr[:, ci], ytr)
    else:
        sc = StandardScaler().fit(Xtr[:, ci])
        clf = LogisticRegression(C=1., max_iter=1000, solver="lbfgs")
        clf.fit(sc.transform(Xtr[:, ci]), ytr)
        Xte = sc.transform(Xte[:, ci])
        return clf.predict_proba(Xte)[:, 1]
    return clf.predict_proba(Xte[:, ci])[:, 1]


def bootstrap_metric(per, nboot=2000, seed=13):
    """Game-clustered CI of Top1/Top3. per = [(game, top1, top3, rank), ...]."""
    ga = defaultdict(list)
    for (gk, a1, a3, ar) in per:
        ga[gk].append((a1, a3))
    keys = list(ga)
    arr = np.array([np.mean(ga[k], axis=0) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(nboot, len(arr)))
    diffs = arr[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    return dict(point=[float(arr[:, 0].mean()), float(arr[:, 1].mean())],
                ci_top1=[float(lo[0]), float(hi[0])],
                ci_top3=[float(lo[1]), float(hi[1])], n_games=len(arr))


def paired_boot_from_per(per_a, per_b, nboot=2000, seed=13):
    """Paired game-clustered bootstrap of metric(a) - metric(b)."""
    from d8_common import paired_bootstrap
    return paired_bootstrap(per_a, per_b, nboot=nboot, seed=seed)


def entropy(counts):
    """Shannon entropy (nats) of a count vector."""
    c = np.asarray(counts, dtype=float)
    c = c[c > 0]
    if c.sum() <= 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def modal_accuracy(counts):
    """Share of the modal category = best achievable Top1 with this empirical distribution."""
    c = np.asarray(counts, dtype=float)
    if c.sum() <= 0:
        return 0.0
    return float(c.max() / c.sum())
