# -*- coding: utf-8 -*-
"""D8 steps 2-3: upgraded features + lightweight ranking models, strict time split.

Primary: train date < 2026-11-01 (624 games), test >= 2026-11-01 (2354 games).
Secondary: D2 70/10/20 split for direct comparability with the 6.28%/13.19% baseline.
All popularity / partner stats are TRAIN-only. External KB = KPL combo library (ends 10-27)
+ 91m table + official counters; D3's fresh (10-18..11-19) library is NEVER used.
"""
import os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (load_games, split_games, load_roles, load_external, build_train_stats,
                       build_matrix, FEATURES, evaluate_rankings, paired_bootstrap,
                       save_json, PHASES, FIND)

t0 = time.time()
games, allh = load_games()
roles = load_roles()
ext = load_external()
IDX = {f: i for i, f in enumerate(FEATURES)}
SETS = {
    "pop": ["pop_pick"],
    "pop_role": ["pop_pick", "role_fit", "role_fit_alt", "n_missing"],
    "pop_partner": ["pop_pick", "partner_tr", "partner_kpl"],
    "pop_counter": ["pop_pick", "counter_off", "counter_91", "counter_kpl", "counter_total"],
    "pop_squeeze": ["pop_pick", "pop_ban", "squeeze"],
    "pop_ctx": ["pop_pick", "n_legal", "our_picks", "opp_picks", "our_bans", "opp_bans", "go_norm"],
    "full": FEATURES,
}


def rank_from_proba(proba, meta, y, groups=None):
    """Rebuild per-decision ranked candidate lists from row-level scores.
    Rows are contiguous by (game_key, global_order); grouping uses meta, not game index."""
    from d8_common import decision_keys
    keys = decision_keys(meta)
    ranklists, targets = [], []
    start = 0
    for end in range(1, len(keys) + 1):
        if end < len(keys) and keys[end] == keys[start]:
            continue
        idx = slice(start, end)
        heroes = np.array([m[4] for m in meta[idx]], dtype=np.int64)
        sc = np.asarray(proba[idx])
        order = np.lexsort((heroes, -sc))
        ranked = heroes[order]
        pos = np.where(np.asarray(y[idx]) == 1)[0]
        if len(pos) == 1:
            tgt = heroes[pos[0]]
            gk, go, kind, actor, _ = meta[start]
            ranklists.append(ranked)
            targets.append((gk, go, kind, actor, int(tgt)))
        start = end
    return ranklists, targets


def fit_predict(Xtr, ytr, Xte, cols, model):
    ci = [IDX[c] for c in cols]
    if model == "logit":
        sc = StandardScaler().fit(Xtr[:, ci])
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(sc.transform(Xtr[:, ci]), ytr)
        return clf.predict_proba(sc.transform(Xte[:, ci]))[:, 1]
    clf = LGBMClassifier(n_estimators=180, learning_rate=.05, num_leaves=15,
                         min_child_samples=80, subsample=.9, colsample_bytree=.9,
                         random_state=42, verbose=-1, n_jobs=4)
    clf.fit(Xtr[:, ci], ytr)
    return clf.predict_proba(Xte[:, ci])[:, 1]


out = {"meta": dict(
    primary_split="strict: train date<2026-11-01, test date>=2026-11-01",
    secondary_split="d2: chronological 70/10/20 to reproduce 6.28%/13.19%",
    candidate="133 heroes minus visible ban/pick prefix",
    leakage="train-only popularity/partner; KPL combo lib + 91m + official counters are external static KB; "
            "D3 fresh combo library (built on 10-18..11-19 games incl. test) NOT used; "
            "prior snapshot 11-05 disabled in strict split (would be lookahead)",
    models="pointwise logistic (C=1, standardized) and LightGBM (180 trees, 15 leaves); "
           "candidate rows ranked by predicted P(hero is next); ties by hero_id asc",
)}

for split in ["strict", "d2"]:
    tr, te, _ = split_games(games, split)
    trg = [g for g in games if g["game_key"] in tr]
    ts = build_train_stats(trg, allh, ext)
    use_ext = (split != "strict")   # prior snapshot 11-05 is after strict train end -> disable
    out[split] = {}
    t_split = time.time()
    for phase in ["ban1", "pick1", "ban2", "pick2"]:
        Xtr, ytr, gtr, mtr = build_matrix(trg, allh, ts, ext, roles, use_external=use_ext, phases=[phase])
        Xte, yte, gte, mte = build_matrix(games, allh, ts, ext, roles, use_external=use_ext,
                                          phases=[phase], keep_keys=te)
        print(f"[{split}/{phase}] Xtr={Xtr.shape} Xte={Xte.shape} pos={ytr.sum()}/{yte.sum()}", flush=True)
        if Xte.shape[0] == 0:
            continue
        # popularity analytic baseline: ban-rate for ban hands, pick-rate for pick hands (D2 convention)
        popscore = ts["pop_ban"] if phase.startswith("ban") else ts["pop_pick"]
        rkpop, tgpop = rank_from_proba(np.array([popscore[h] for h in [m[4] for m in mte]]),
                                       mte, yte, gte)
        respop = evaluate_rankings(rkpop, tgpop)
        presets = {}
        for sname, cols in SETS.items():
            pr = fit_predict(Xtr, ytr, Xte, cols, "logit")
            rk, tg = rank_from_proba(pr, mte, yte, gte)
            res = evaluate_rankings(rk, tg)
            presets[sname] = {k: v for k, v in res.items() if k != "per"}
            presets[sname]["_per"] = res["per"]
            print(f"   logit/{sname:<11} Top1={res['top1']:.4f} Top3={res['top3']:.4f} "
                  f"NDCG={res['ndcg10']:.4f} n={res['n']}", flush=True)
        pr = fit_predict(Xtr, ytr, Xte, SETS["full"], "lgbm")
        rk, tg = rank_from_proba(pr, mte, yte, gte)
        resg = evaluate_rankings(rk, tg)
        presets["full_lgbm"] = {k: v for k, v in resg.items() if k != "per"}
        presets["full_lgbm"]["_per"] = resg["per"]
        print(f"   lgbm/full       Top1={resg['top1']:.4f} Top3={resg['top3']:.4f} "
              f"NDCG={resg['ndcg10']:.4f} n={resg['n']}", flush=True)
        boot = paired_bootstrap(presets["full"]["_per"], respop["per"], nboot=1000)
        bootg = paired_bootstrap(presets["full_lgbm"]["_per"], respop["per"], nboot=1000)
        for v in presets.values():
            v.pop("_per", None)
        out[split][phase] = dict(pop_baseline={k: v for k, v in respop.items() if k != "per"},
                                 models=presets,
                                 full_logit_vs_pop_bootstrap=boot,
                                 full_lgbm_vs_pop_bootstrap=bootg,
                                 train_rows=int(Xtr.shape[0]), test_rows=int(Xte.shape[0]))
        print(f"   bootstrap full-logit - pop Top1 CI={boot['ci_top1']} full-lgbm Top1 CI={bootg['ci_top1']}",
              flush=True)
    print(f"[{split}] done in {time.time()-t_split:.1f}s", flush=True)

out["meta"]["elapsed_s"] = round(time.time() - t0, 1)
save_json(out, os.path.join(FIND, "D8_model.json"))
print("WROTE D8_model.json", round(time.time() - t0, 1), "s")
