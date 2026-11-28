# -*- coding: utf-8 -*-
"""D8 positive-result audit: replicate the phase-specialized model on the D2 70/10/20 split."""
import os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (load_games, split_games, load_roles, load_external, build_train_stats,
                       build_matrix, FEATURES, evaluate_rankings, paired_bootstrap,
                       decision_keys, save_json, FIND)

t0 = time.time()
games, allh = load_games(); roles = load_roles(); ext = load_external()
IDX = {f: i for i, f in enumerate(FEATURES)}


def fit(Xtr, ytr, Xte, model):
    if model == "lgbm":
        c = LGBMClassifier(n_estimators=180, learning_rate=.05, num_leaves=15,
                           min_child_samples=80, subsample=.9, colsample_bytree=.9,
                           random_state=42, verbose=-1, n_jobs=4)
        c.fit(Xtr, ytr)
    else:
        sc = StandardScaler().fit(Xtr)
        c = LogisticRegression(C=1., max_iter=1000, solver="lbfgs")
        c.fit(sc.transform(Xtr), ytr)
        Xte = sc.transform(Xte)
    return c.predict_proba(Xte)[:, 1]


def ranks(meta, y, sc):
    keys = decision_keys(meta); rk = []; tg = []
    s = 0
    for e in range(1, len(keys) + 1):
        if e < len(keys) and keys[e] == keys[s]:
            continue
        heroes = np.array([m[4] for m in meta[s:e]], dtype=np.int64)
        o = np.lexsort((heroes, -sc[s:e])); pos = np.where(np.asarray(y[s:e]) == 1)[0]
        if len(pos) == 1:
            rk.append(heroes[o]); gk, go, kind, actor, _ = meta[s]
            tg.append((gk, go, kind, actor, int(heroes[pos[0]])))
        s = e
    return rk, tg


out = {}
for split in ["d2", "strict"]:
    tr, te, _ = split_games(games, split)
    trg = [g for g in games if g["game_key"] in tr]
    ts = build_train_stats(trg, allh, ext)
    Xtr, ytr, _, mtr = build_matrix(trg, allh, ts, ext, roles, use_external=(split != "strict"),
                                    phases=["pick1", "pick2"])
    Xte, yte, _, mte = build_matrix(games, allh, ts, ext, roles, use_external=(split != "strict"),
                                    phases=["pick1", "pick2"], keep_keys=te)
    gtr = np.array([m[1] for m in mtr]); gte = np.array([m[1] for m in mte])
    sc = np.empty(len(mte))
    for mask_tr, mask_te, model in [(gtr < 12, gte < 12, "lgbm"), (gtr >= 12, gte >= 12, "logit")]:
        sc[mask_te] = fit(Xtr[mask_tr], ytr[mask_tr], Xte[mask_te], model)
    rk, tg = ranks(mte, yte, sc); r = evaluate_rankings(rk, tg)
    base = np.array([ts["pop_pick"][m[4]] for m in mte])
    rk0, tg0 = ranks(mte, yte, base); r0 = evaluate_rankings(rk0, tg0)
    boot = paired_bootstrap(r["per"], r0["per"], nboot=2000)
    out[split] = dict(model=dict(top1=r["top1"], top3=r["top3"], ndcg10=r["ndcg10"], n=r["n"],
                                 by_step=r["by_step"]),
                      baseline=dict(top1=r0["top1"], top3=r0["top3"], n=r0["n"]),
                      bootstrap_vs_baseline=boot)
    print(f"[{split}] phase-special Top1={r['top1']:.4f} Top3={r['top3']:.4f} NDCG={r['ndcg10']:.4f} "
          f"base={r0['top1']:.4f} CI_dTop1={[round(x,4) for x in boot['ci_top1']]} n={r['n']}", flush=True)

out["meta"] = dict(note="D2 split = chronological 70/10/20 (train 2084/test 596); strict = train<11-01/test>=11-01. "
                        "Same hyper-parameters and phase assignment; prior snapshot enabled only in D2 split "
                        "(strict disables it as lookahead).", elapsed_s=round(time.time()-t0, 1))
save_json(out, os.path.join(FIND, "D8_crosssplit.json"))
print("WROTE D8_crosssplit.json", flush=True)
