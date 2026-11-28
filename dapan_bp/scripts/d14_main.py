# -*- coding: utf-8 -*-
"""D14 main experiment: expand features / stricter holdout / model comparison / oracle bounds.

Output: findings/D14_main.json (incremental), reports/D14_*.md written by d14_report.py.
All train-only statistics are rebuilt for every split; no test information ever
enters TrainStats. dapan_prior features are isolated and ablated (11-05 snapshot).
"""
from __future__ import annotations
import sys, time, json, os
import numpy as np
import pandas as pd
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
import d14_features as F
from d14_features import GROUPS, ALL_FEATS, BASE_FEATS
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = 'D:/Projects/KPLBPagentRL/dapan_bp/findings/D14_main.json'
t_start = time.time()
RES = {'meta': {
    'run': 'D14 coach-clone boost', 'hero_universe': F.NH,
    'all_games_2026': len(F.G26),
    'date_range': [str(F.G26.date.min().date()), str(F.G26.date.max().date())],
    'task': 'given visible ban/pick prefix, predict coach next pick',
    'caveat': 'KPL list order assumed = BP order; no explicit per-hand order field',
    'feature_leak_rule': 'all pop/pair/combo/trend stats derived from split TRAIN games only',
    'dapan_leak_flag': 'dapan_prior is a 2026-11-05 snapshot, AFTER 7-10月 test -> isolated group, ablated',
    'xgb_available': False,
}}
def save():
    tmp = OUT + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(RES, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, OUT)
    assert os.path.getsize(OUT) > 100, 'empty output!'

# --------------------------------------------------------------------------- #
def make_model(kind):
    if kind == 'lgb':
        return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                                  verbose=-1, n_jobs=4, random_state=13)
    if kind == 'lgb_tuned':
        return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=20, verbose=-1, n_jobs=4, random_state=13)
    if kind == 'logit':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    if kind == 'histgb':
        return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                              max_leaf_nodes=31, random_state=13)
    raise ValueError(kind)

def fit_score(tr, te, feats, kind='lgb', seed_shift=0):
    m = make_model(kind)
    m.fit(tr[feats].to_numpy(dtype=np.float32), tr.truth.to_numpy())
    return m, m.predict_proba(te[feats].to_numpy(dtype=np.float32))[:, 1]

def prep_split(train_games, test_games, strict=False):
    ts = F.TrainStats(train_games)
    tr, mtr = F.build_decisions(train_games, ts, strict=strict)
    te, mte = F.build_decisions(test_games, ts, strict=strict)
    return ts, tr, te, dict(train_games=len(train_games), test_games=len(test_games),
                            train_dec=mtr['n_decisions'], test_dec=mte['n_decisions'],
                            split_date=str(test_games.date.min().date()),
                            train_end=str(train_games.date.max().date()),
                            strong_pairs=ts.n_strong_pairs, trend_meta=ts.trend_meta)

def boot_vs(te, base_hits, new_score, B=1000):
    h1, h3, _ = F.hit_arrays(te, new_score)
    return dict(top1=F.paired_boot(base_hits[0], h1, B),
                top3=F.paired_boot(base_hits[1], h3, B)), (h1, h3)

# =========================================================================== #
# E1/E2: temporal split, feature groups, LightGBM
# =========================================================================== #
print('[E1/E2] temporal split + feature groups', flush=True)
g = F.G26
mid = int(len(g) * 0.6)
tr_g, te_g = g.iloc[:mid], g.iloc[mid:]
ts0, tr0, te0, m0 = prep_split(tr_g, te_g)
RES['split_temporal'] = m0
save()

# baseline popularity (train-only)
te0['pop_score'] = te0.pop_pick.to_numpy()
base_hits = F.hit_arrays(te0, te0.pop_score.to_numpy())
RES['baseline_train_only_hot'] = F.topk(te0, te0.pop_score.to_numpy())
save()
print('  baseline', RES['baseline_train_only_hot'], flush=True)

# train base model once (reference for paired CI)
m_base, s_base = fit_score(tr0, te0, BASE_FEATS, 'lgb')
model_hits_base = F.hit_arrays(te0, s_base)
RES['model_base'] = F.topk(te0, s_base)
save()
print('  base model', RES['model_base'], flush=True)

SAFE_GROUPS = ['base', 'combo', 'stage', 'ability', 'trend']
SAFE_FEATS = [f for gg in SAFE_GROUPS for f in GROUPS[gg]]
FULL_FEATS = ALL_FEATS
NO_DAPAN_FEATS = SAFE_FEATS

VARIANTS = {
    'base': BASE_FEATS,
    'base+combo': BASE_FEATS + GROUPS['combo'],
    'base+dapan': BASE_FEATS + GROUPS['dapan'],
    'base+stage': BASE_FEATS + GROUPS['stage'],
    'base+ability': BASE_FEATS + GROUPS['ability'],
    'base+trend': BASE_FEATS + GROUPS['trend'],
    'safe_full_no_dapan': SAFE_FEATS,
    'full_with_dapan': FULL_FEATS,
}
RES['feature_variants'] = {}
for name, feats in VARIANTS.items():
    mm, ss = fit_score(tr0, te0, feats, 'lgb')
    met = F.topk(te0, ss)
    hdr = F.hit_arrays(te0, ss)
    cmp = dict(top1=F.paired_boot(model_hits_base[0], hdr[0]),
               top3=F.paired_boot(model_hits_base[1], hdr[1]))
    RES['feature_variants'][name] = dict(metrics=met, delta_vs_base=cmp,
                                         n_features=len(feats))
    save()
    print(f'  {name:20s} {met}  dTop1={cmp["top1"]["mean"]:+.4f}', flush=True)

# dapan-only incremental on top of safe_full
mm, s_full_dp = fit_score(tr0, te0, FULL_FEATS, 'lgb')
mm, s_safe = fit_score(tr0, te0, SAFE_FEATS, 'lgb')
d_dp = F.hit_arrays(te0, s_safe)
RES['dapan_incremental_on_safe'] = dict(
    safe=F.topk(te0, s_safe), safe_plus_dapan=F.topk(te0, s_full_dp),
    delta=dict(top1=F.paired_boot(d_dp[0], F.hit_arrays(te0, s_full_dp)[0]),
               top3=F.paired_boot(d_dp[1], F.hit_arrays(te0, s_full_dp)[1])))
save()

# feature importance of safe_full model
imp = sorted(zip(SAFE_FEATS, mm.feature_importances_.tolist()), key=lambda x: -x[1])
RES['feature_importance_gain_safe_full'] = {k: int(v) for k, v in imp}

# =========================================================================== #
# E6: group ablation from safe_full
# =========================================================================== #
print('[E6] group ablation', flush=True)
safe_hits = F.hit_arrays(te0, s_safe)
RES['ablation'] = {}
for grp in SAFE_GROUPS[1:]:
    feats = [f for gg in SAFE_GROUPS if gg != grp for f in GROUPS[gg]]
    _, ss = fit_score(tr0, te0, feats, 'lgb')
    hh = F.hit_arrays(te0, ss)
    RES['ablation']['drop_' + grp] = dict(metrics=F.topk(te0, ss),
        delta=dict(top1=F.paired_boot(hh[0], safe_hits[0]),
                   top3=F.paired_boot(hh[1], safe_hits[1])))
    save()
    print(f'  drop {grp:10s} {RES["ablation"]["drop_"+grp]["metrics"]}', flush=True)

# =========================================================================== #
# E3: model comparison on safe_full (and base)
# =========================================================================== #
print('[E3] model comparison', flush=True)
RES['model_comparison'] = {}
for fname, feats in [('base', BASE_FEATS), ('safe_full', SAFE_FEATS)]:
    ref_hits = F.hit_arrays(te0, s_base if fname == 'base' else s_safe)
    RES['model_comparison'][fname] = {}
    for kind in ['lgb', 'lgb_tuned', 'logit', 'histgb']:
        t1 = time.time()
        _, ss = fit_score(tr0, te0, feats, kind)
        hh = F.hit_arrays(te0, ss)
        RES['model_comparison'][fname][kind] = dict(
            metrics=F.topk(te0, ss),
            delta_vs_lgb=dict(top1=F.paired_boot(ref_hits[0], hh[0]),
                              top3=F.paired_boot(ref_hits[1], hh[1])),
            fit_sec=round(time.time() - t1, 1))
        save()
        print(f'  {fname:10s} {kind:10s} {RES["model_comparison"][fname][kind]["metrics"]}', flush=True)
RES['model_comparison']['note'] = 'XGBoost/catboost not installed in .venv_llm -> N/A; histgb = sklearn GBDT'

# =========================================================================== #
# E5: oracle upper bounds (temporal test)
# =========================================================================== #
print('[E5] oracle bounds', flush=True)
def hot_scores(all_games, test_df):
    pc = np.zeros(F.NH, dtype=np.float64)
    for _, r in all_games.iterrows():
        for side in ('blue', 'red'):
            for h in r[f'picks_{side}']:
                if int(h) in F.H2I: pc[F.H2I[int(h)]] += 1
    pr = (pc + 0.5) / (len(all_games) * 10 + 0.5 * F.NH)
    return pr[test_df.hero_idx.to_numpy()]

rng = np.random.default_rng(7)
rand_score = rng.random(len(te0))
RES['oracle_bounds'] = {
    'random': F.topk(te0, rand_score),
    'train_only_hot': RES['baseline_train_only_hot'],
    'full_sample_hot_oracle': F.topk(te0, hot_scores(g, te0)),
    'test_window_hot_oracle': F.topk(te0, hot_scores(te_g, te0)),
    'best_model_safe_full': F.topk(te0, s_safe),
}
save()
print('  oracle', RES['oracle_bounds'], flush=True)

# =========================================================================== #
# E7: strict visibility sensitivity
# =========================================================================== #
print('[E7] strict visibility sensitivity', flush=True)
ts_s, tr_s, te_s, ms = prep_split(tr_g, te_g, strict=True)
RES['strict_visibility'] = dict(meta=ms)
for fname, feats in [('base', BASE_FEATS), ('safe_full', SAFE_FEATS)]:
    _, ss = fit_score(tr_s, te_s, feats, 'lgb')
    RES['strict_visibility'][fname] = F.topk(te_s, ss)
RES['strict_visibility']['hot'] = F.topk(te_s, te_s.pop_pick.to_numpy())
save()
print('  strict', RES['strict_visibility'], flush=True)

# =========================================================================== #
# E4: robust holdouts — stage split + leave-one-month-out
# =========================================================================== #
print('[E4] stricter holdouts', flush=True)
g2 = g.copy(); g2['month'] = g2.date.dt.month
g2['is_reg'] = g2.stage.isin(F.STAGES_REG)
RES['holdouts'] = {}

def holdout(train_games, test_games, name, feats=SAFE_FEATS, kind='lgb'):
    tsx, trx, tex, mx = prep_split(train_games, test_games)
    _, sx = fit_score(trx, tex, feats, kind)
    met = F.topk(tex, sx)
    met['hot_baseline'] = F.topk(tex, tex.pop_pick.to_numpy())
    met['split_meta'] = mx
    RES['holdouts'][name] = met
    save()
    return met

# stage: regular-season (cgs*) vs other tournament stages
met = holdout(g2[g2.is_reg].drop(columns=['month','is_reg']),
              g2[~g2.is_reg].drop(columns=['month','is_reg']),
              'stage_train_cgs__test_other')
print('  stage cgs->other', met['top1'], met['top3'], flush=True)
met = holdout(g2[~g2.is_reg].drop(columns=['month','is_reg']),
              g2[g2.is_reg].drop(columns=['month','is_reg']),
              'stage_train_other__test_cgs')
print('  stage other->cgs', met['top1'], met['top3'], flush=True)
# jhs (playoffs) specifically as test
met = holdout(g2[g2.stage != 'jhs'].drop(columns=['month','is_reg']),
              g2[g2.stage == 'jhs'].drop(columns=['month','is_reg']),
              'stage_train_nonjhs__test_jhs')
print('  ->jhs', met['top1'], met['top3'], flush=True)

RES['lomo'] = {}
for mo in sorted(g2.month.unique()):
    tframe = g2[g2.month != mo].drop(columns=['month','is_reg'])
    vframe = g2[g2.month == mo].drop(columns=['month','is_reg'])
    met = holdout(tframe, vframe, f'__tmp_{mo}')
    RES['lomo'][str(mo)] = met
    del RES['holdouts'][f'__tmp_{mo}']
    save()
    print(f'  LOMO month {mo:2d}: top1={met["top1"]} top3={met["top3"]} n={met["n_decisions"]}', flush=True)

# =========================================================================== #
# E8: error decomposition on temporal test (best safe_full model)
# =========================================================================== #
print('[E8] error decomposition', flush=True)
order = np.lexsort((-s_safe, te0.gid.to_numpy()))
gg = te0.gid.to_numpy()[order]; tt = te0.truth.to_numpy()[order]
ss = pd.DataFrame(dict(g=gg, t=tt)); ss['rk'] = ss.groupby('g', sort=False).cumcount() + 1
w = ss[ss.t == 1].sort_values('g').reset_index(drop=True)
# rebuild per-decision context directly from test games (gid order matches builder)
gmap, game_rows = {}, {}
gid = 0
for _, r in te_g.iterrows():
    for side in ('blue','red'):
        for i in range(5):
            gmap[gid] = dict(date=str(r.date.date()), stage=str(r.stage), side=side,
                             pick_idx=i, true=int(r[f'picks_{side}'][i]))
            game_rows[gid] = r
            gid += 1
w = w.merge(pd.DataFrame.from_dict(gmap, orient='index'),
            left_on='g', right_index=True, how='left')
true_idx = np.array([F.H2I[int(x)] for x in w.true])
w['true_pop_rank'] = [float((ts0.pop_pick <= ts0.pop_pick[x]).mean()) for x in true_idx]
allhot = np.zeros(F.NH, dtype=np.float64)
for _, r in g.iterrows():
    for side in ('blue','red'):
        for h in r[f'picks_{side}']:
            if int(h) in F.H2I: allhot[F.H2I[int(h)]] += 1
allhot = (allhot + 0.5) / (len(g)*10 + 0.5*F.NH)
w['true_fullhot_rank'] = [float((allhot <= allhot[x]).mean()) for x in true_idx]
lane_occ, ncnt_true = [], []
for _, row in w.iterrows():
    gi = int(row.g); gm = gmap[gi]; r = game_rows[gi]
    side = gm['side']; i = gm['pick_idx']; th = F.H2I[gm['true']]
    vis = [int(x) for x in r[f'picks_{side}'][:i]]
    opp = [int(x) for x in r[f'picks_{"red" if side == "blue" else "blue"}']]
    lanes = {int(F.LANE[F.H2I[h]]) for h in vis
             if h in F.H2I and F.LANE[F.H2I[h]] >= 0}
    lane_occ.append(1.0 if (F.LANE[th] >= 0 and F.LANE[th] in lanes) else 0.0)
    oi = [F.H2I[o] for o in opp if o in F.H2I]
    ncnt_true.append(float(F.C[np.ix_([th], oi)].sum()) if oi else 0.0)
w['true_lane_occupied'] = lane_occ
w['true_ncounter'] = ncnt_true

miss = w[w.rk > 1].copy()
def frac(mask): return round(float(mask.mean()), 4) if len(mask) else None
RES['error_decomp'] = dict(
    n_decisions=len(w), n_top1_miss=len(miss),
    miss_rate=round(float((w.rk > 1).mean()), 4),
    among_misses=dict(
        lane_conflict=frac(miss.true_lane_occupied == 1),
        niche_true_pop_bottom50=frac(miss.true_pop_rank < 0.5),
        version_drift_rankgap_gt20=frac((miss.true_fullhot_rank - miss.true_pop_rank) > 0.2),
        counter_driven=frac(miss.true_ncounter >= 1),
        top3_recovered=frac(miss.rk <= 3),
    ),
    top1_by_pick_idx={str(i): round(float((w[w.pick_idx==i].rk==1).mean()),4)
                      for i in range(5)},
    top1_by_stage={s: round(float((w[w.stage==s].rk==1).mean()),4)
                   for s in w.stage.unique() if (w.stage==s).sum()>=30},
    top1_by_true_pop_quartile={str(q): round(float((w[(w.true_pop_rank>=q/4)&(w.true_pop_rank<(q+1)/4)].rk==1).mean()),4)
                               for q in range(4)},
)
save()
print('  error', RES['error_decomp']['among_misses'], flush=True)

RES['meta']['total_sec'] = round(time.time() - t_start, 1)
save()
print('DONE in', RES['meta']['total_sec'], 'sec ->', OUT, flush=True)
