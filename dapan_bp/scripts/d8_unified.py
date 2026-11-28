# -*- coding: utf-8 -*-
"""D8 step 3 (headline): unified next-PICK model on strict split + leakage audit.

Reports a single test-set Top1/Top3/NDCG for all 23,540 pick hands (2,354 games),
plus a phase-specialized variant (pick1 / pick2 fitted separately). Paired bootstrap
over games. Leakage checks: feature importance, D2 weight-scale diagnosis, role permutation.
"""
import os, sys, time, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (load_games, split_games, load_roles, load_external, build_train_stats,
                       build_matrix, FEATURES, evaluate_rankings, paired_bootstrap,
                       save_json, FIND)

t0 = time.time()
games, allh = load_games()
roles = load_roles()
ext = load_external()
IDX = {f: i for i, f in enumerate(FEATURES)}


def fit_predict(Xtr, ytr, Xte, cols, model="logit"):
    ci = [IDX[c] for c in cols]
    if model == "logit":
        sc = StandardScaler().fit(Xtr[:, ci])
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(sc.transform(Xtr[:, ci]), ytr)
        return clf.predict_proba(sc.transform(Xte[:, ci]))[:, 1], clf
    clf = LGBMClassifier(n_estimators=180, learning_rate=.05, num_leaves=15,
                         min_child_samples=80, subsample=.9, colsample_bytree=.9,
                         random_state=42, verbose=-1, n_jobs=4)
    clf.fit(Xtr[:, ci], ytr)
    return clf.predict_proba(Xte[:, ci])[:, 1], clf


def ranklists_from(meta, y, scores):
    from d8_common import decision_keys
    keys = decision_keys(meta); out = []; tg = []; byk = []
    s = 0
    for e in range(1, len(keys) + 1):
        if e < len(keys) and keys[e] == keys[s]:
            continue
        heroes = np.array([m[4] for m in meta[s:e]], dtype=np.int64)
        order = np.lexsort((heroes, -scores[s:e]))
        pos = np.where(np.asarray(y[s:e]) == 1)[0]
        if len(pos) == 1:
            out.append(heroes[order])
            gk, go, kind, actor, _ = meta[s]
            tg.append((gk, go, kind, actor, int(heroes[pos[0]])))
            byk.append(go)
        s = e
    return out, tg, np.array(byk)


def clean(res):
    return {k: v for k, v in res.items() if k != "per"}


tr, te, _ = split_games(games, "strict")
trg = [g for g in games if g["game_key"] in tr]
ts = build_train_stats(trg, allh, ext)
Xtr, ytr, _, mtr = build_matrix(trg, allh, ts, ext, roles, use_external=False,
                                phases=["pick1", "pick2"])
Xte, yte, _, mte = build_matrix(games, allh, ts, ext, roles, use_external=False,
                                phases=["pick1", "pick2"], keep_keys=te)
print("Xtr", Xtr.shape, "Xte", Xte.shape, "pos", ytr.sum(), yte.sum(), flush=True)

# D2 weight-scale diagnosis: their rule score = w_pop*pop*1000 + w_role*role_bonus
# with best w_pop=0.3, w_role=1.0 => pop term ~0.3*0.05*1000=15, role term <=1.
pop_col = IDX["pop_pick"]; role_col = IDX["role_fit"]
d2_scale = dict(mean_pop_term=float(np.mean(Xtr[:, pop_col]) * 0.3 * 1000),
                max_role_term=1.0, best_w_pop=0.3, best_w_role=1.0,
                note="D2 rule score w_pop*pop*1000 + w_role*role_bonus: role bonus <=1 vs pop term ~15, "
                     "so role contributed <7% of score spread; their null does not imply role is uninformative.")

# --- analytic popularity baseline ---
popscore = np.array([ts["pop_pick"][m[4]] for m in mte])
rk0, tg0, _ = ranklists_from(mte, yte, popscore)
res0 = evaluate_rankings(rk0, tg0)
print("baseline", round(res0["top1"], 4), round(res0["top3"], 4), flush=True)

SETS = {
    "pop": ["pop_pick"],
    "pop_role": ["pop_pick", "role_fit", "role_fit_alt", "n_missing"],
    "pop_squeeze": ["pop_pick", "pop_ban", "squeeze"],
    "pop_partner": ["pop_pick", "partner_tr", "partner_kpl"],
    "pop_counter": ["pop_pick", "counter_off", "counter_91", "counter_kpl", "counter_total"],
    "full": FEATURES,
    "no_role": [f for f in FEATURES if f not in ("role_fit", "role_fit_alt", "n_missing")],
    "no_squeeze": [f for f in FEATURES if f not in ("pop_ban", "squeeze")],
}
results = {"baseline": clean(res0), "models": {}}
models = {}
for name, cols in SETS.items():
    s, clf = fit_predict(Xtr, ytr, Xte, cols, "logit")
    rk, tg, _ = ranklists_from(mte, yte, s)
    r = evaluate_rankings(rk, tg)
    results["models"]["logit_" + name] = clean(r)
    results["models"]["logit_" + name]["_per"] = r["per"]
    models["logit_" + name] = r
    print(f"logit/{name:<12} Top1={r['top1']:.4f} Top3={r['top3']:.4f} NDCG={r['ndcg10']:.4f}", flush=True)

s_g, clf_g = fit_predict(Xtr, ytr, Xte, FEATURES, "lgbm")
rk_g, tg_g, _ = ranklists_from(mte, yte, s_g)
r_g = evaluate_rankings(rk_g, tg_g)
results["models"]["lgbm_full"] = clean(r_g); results["models"]["lgbm_full"]["_per"] = r_g["per"]
print(f"lgbm/full       Top1={r_g['top1']:.4f} Top3={r_g['top3']:.4f} NDCG={r_g['ndcg10']:.4f}", flush=True)
imp = sorted(zip(FEATURES, clf_g.feature_importances_), key=lambda x: -x[1])
results["lgbm_feature_importance"] = [[f, int(v)] for f, v in imp]

# --- phase-specialized: pick1 lgbm + pick2 logit(full) ---
go_te = np.array([m[1] for m in mte])
go_tr = np.array([m[1] for m in mtr])
s_special = np.empty_like(s_g)
m1 = go_tr < 12; m2 = ~m1
t1 = go_te < 12; t2 = ~t1
s1, _ = fit_predict(Xtr[m1], ytr[m1], Xte[t1], FEATURES, "lgbm")
s2, _ = fit_predict(Xtr[m2], ytr[m2], Xte[t2], FEATURES, "logit")
s_special[t1] = s1; s_special[t2] = s2
rk_s, tg_s, _ = ranklists_from(mte, yte, s_special)
r_s = evaluate_rankings(rk_s, tg_s)
results["models"]["phase_specialized_lgbm_logit"] = clean(r_s)
results["models"]["phase_specialized_lgbm_logit"]["_per"] = r_s["per"]
print(f"phase-special  Top1={r_s['top1']:.4f} Top3={r_s['top3']:.4f} NDCG={r_s['ndcg10']:.4f}", flush=True)

# bootstrap headline models vs baseline
for nm in ["logit_full", "lgbm_full", "phase_specialized_lgbm_logit", "logit_pop_role", "logit_no_role", "logit_no_squeeze"]:
    per = models[nm]["per"] if nm in models else results["models"][nm]["_per"]
    b = paired_bootstrap(per, res0["per"], nboot=2000)
    results["models"][nm]["bootstrap_vs_baseline"] = b
    print(f"  {nm} vs pop: dTop1={b['point'][0]:+.4f} CI={[round(x,4) for x in b['ci_top1']]}", flush=True)

# --- leakage audit 1: role permutation (destroy role signal, keep everything else) ---
rng = np.random.default_rng(11)
Xte_perm = Xte.copy()
for c in ["role_fit", "role_fit_alt", "n_missing"]:
    Xte_perm[:, IDX[c]] = rng.permutation(Xte_perm[:, IDX[c]])
s_p, _ = fit_predict(Xtr, ytr, Xte_perm, FEATURES, "logit")
rk_p, tg_p, _ = ranklists_from(mte, yte, s_p)
r_p = evaluate_rankings(rk_p, tg_p)
results["leakage_audit"] = dict(
    role_permutation_top1=round(r_p["top1"], 4), role_permutation_top3=round(r_p["top3"], 4),
    note="permuting role columns within candidate rows destroys role signal; drop vs full indicates role contribution. "
         "No target or future information enters any feature; all features derive from visible prefix + train-only stats.",
    d2_weight_scale=d2_scale,
    train_only_stats=dict(n_train=ts["n_train"], test_games=len(te),
                          prior_snapshot_disabled=True,
                          external_kb="KPL combos (<=10-27), 91m table, official counters; "
                                      "D3 fresh combo library (spans test window) excluded"),
)
print("role permutation Top1", round(r_p["top1"], 4), flush=True)

for v in results["models"].values():
    v.pop("_per", None)
results["meta"] = dict(split="strict train<11-01 / test>=11-01", test_games=len(te),
                       test_pick_hands=int(yte.sum()), window="2026-10-18..11-10 (peak data)",
                       elapsed_s=round(time.time() - t0, 1))
save_json(results, os.path.join(FIND, "D8_unified.json"))
print("WROTE D8_unified.json", round(time.time() - t0, 1), "s", flush=True)
