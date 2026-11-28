# -*- coding: utf-8 -*-
"""D14 part 2: ranking / stage-specific model attempts + error decomposition + robustness.
Read-only on sources; writes findings/D14_boost.json only.
"""
from __future__ import annotations
import sys, time, json, os
import numpy as np
import pandas as pd
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
import d14_features as F
from d14_features import BASE_FEATS
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = 'D:/Projects/KPLBPagentRL/dapan_bp/findings/D14_boost.json'
t0 = time.time()
R = {'meta': dict(note='D14 part2: ranker/stage-specific attempts + error decomp + robustness',
                  ranker_available=True)}
def save():
    tmp = OUT + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(R, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, OUT)
    assert os.path.getsize(OUT) > 100

g = F.G26
mid = int(len(g)*0.6); tr_g, te_g = g.iloc[:mid], g.iloc[mid:]
ts, tr, te, m0 = (lambda: (None, None, None, None))()
ts = F.TrainStats(tr_g)
tr, mtr = F.build_decisions(tr_g, ts, groups=set(BASE_FEATS))
te, mte = F.build_decisions(te_g, ts, groups=set(BASE_FEATS))
R['meta'].update({k: v for k, v in mtr.items() if k != 'ginfo'},
                 test_games=mte['n_games'], train_games=mtr['n_games'])
save()

Xtr, Xte = tr[BASE_FEATS].to_numpy(np.float32), te[BASE_FEATS].to_numpy(np.float32)
ytr = tr.truth.to_numpy()
gtr = np.bincount(tr.gid.to_numpy()).astype(int)
gte = np.bincount(te.gid.to_numpy()).astype(int)
base_m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                            verbose=-1, n_jobs=4, random_state=13).fit(Xtr, ytr)
s_base = base_m.predict_proba(Xte)[:, 1]
h_base = F.hit_arrays(te, s_base)
R['ref_base_lgb'] = F.topk(te, s_base)
save()

# ---------------- 1) learning-to-rank ---------------------------------------- #
print('[1] LGBMRanker', flush=True)
R['ranker'] = {}
for ne, nl in [(150, 31), (300, 31), (300, 63), (150, 15)]:
    rk = lgb.LGBMRanker(objective='lambdarank', n_estimators=ne, learning_rate=0.05,
                        num_leaves=nl, verbose=-1, n_jobs=4, random_state=13)
    rk.fit(Xtr, ytr, group=gtr)
    s = rk.predict(Xte)
    h = F.hit_arrays(te, s)
    key = f'ne{ne}_nl{nl}'
    R['ranker'][key] = dict(metrics=F.topk(te, s),
        delta_vs_lgb=dict(top1=F.paired_boot(h_base[0], h[0]),
                          top3=F.paired_boot(h_base[1], h[1])))
    save()
    print('  ', key, R['ranker'][key]['metrics'], flush=True)

# ---------------- 2) stage-specific classifiers ------------------------------ #
print('[2] stage-specific', flush=True)
R['stage_specific'] = {}
for nstage in (2, 5):
    s = np.zeros(len(te), dtype=np.float64)
    for st in range(nstage):
        lo, hi = (0, 2) if nstage == 2 and st == 0 else ((2, 5) if nstage == 2 else (st, st+1))
        mt, vt = tr.pick_idx >= lo, te.pick_idx >= lo
        if nstage != 5:
            mt &= tr.pick_idx < hi; vt &= te.pick_idx < hi
        else:
            mt &= tr.pick_idx < hi; vt &= te.pick_idx < hi
        m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                               verbose=-1, n_jobs=4, random_state=13)
        m.fit(Xtr[mt.to_numpy()], ytr[mt.to_numpy()])
        s[vt.to_numpy()] = m.predict_proba(Xte[vt.to_numpy()])[:, 1]
    h = F.hit_arrays(te, s)
    key = f'{nstage}_stage'
    R['stage_specific'][key] = dict(metrics=F.topk(te, s),
        delta_vs_lgb=dict(top1=F.paired_boot(h_base[0], h[0]),
                          top3=F.paired_boot(h_base[1], h[1])))
    save()
    print('  ', key, R['stage_specific'][key]['metrics'], flush=True)

# ---------------- 3) histgb + safe full ref (for completeness) --------------- #
print('[3] histgb variants', flush=True)
R['histgb'] = {}
hg = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                    max_leaf_nodes=31, random_state=13).fit(Xtr, ytr)
s = hg.predict_proba(Xte)[:, 1]; h = F.hit_arrays(te, s)
R['histgb']['base'] = dict(metrics=F.topk(te, s),
    delta_vs_lgb=dict(top1=F.paired_boot(h_base[0], h[0]),
                      top3=F.paired_boot(h_base[1], h[1])))
save()
print('  histgb', R['histgb']['base']['metrics'], flush=True)

# ---------------- 4) error decomposition ------------------------------------- #
print('[4] error decomposition', flush=True)
order = np.lexsort((-s_base, te.gid.to_numpy()))
gg = te.gid.to_numpy()[order]; tt = te.truth.to_numpy()[order]
ss = pd.DataFrame(dict(g=gg, t=tt)); ss['rk'] = ss.groupby('g', sort=False).cumcount()+1
w = ss[ss.t == 1].sort_values('g').reset_index(drop=True)
gmap, grows = {}, {}
gid = 0
for _, r in te_g.iterrows():
    for side in ('blue','red'):
        for i in range(5):
            gmap[gid] = dict(stage=str(r.stage), side=side, pick_idx=i,
                             true=int(r[f'picks_{side}'][i]))
            grows[gid] = r
            gid += 1
w = w.merge(pd.DataFrame.from_dict(gmap, orient='index'), left_on='g',
            right_index=True, how='left')
true_idx = np.array([F.H2I[int(x)] for x in w.true])
w['true_pop_rank'] = [float((ts.pop_pick <= ts.pop_pick[x]).mean()) for x in true_idx]
allhot = np.zeros(F.NH, dtype=np.float64)
for _, r in g.iterrows():
    for side in ('blue','red'):
        for h in r[f'picks_{side}']:
            if int(h) in F.H2I: allhot[F.H2I[int(h)]] += 1
allhot = (allhot + 0.5) / (len(g)*10 + 0.5*F.NH)
w['true_fullhot_rank'] = [float((allhot <= allhot[x]).mean()) for x in true_idx]
lane_occ, ncnt_true = [], []
for _, row in w.iterrows():
    gm = gmap[int(row.g)]; r = grows[int(row.g)]
    side, i, th = gm['side'], gm['pick_idx'], F.H2I[gm['true']]
    vis = [int(x) for x in r[f'picks_{side}'][:i]]
    opp = [int(x) for x in r[f'picks_{"red" if side == "blue" else "blue"}']]
    lanes = {int(F.LANE[F.H2I[h]]) for h in vis if h in F.H2I and F.LANE[F.H2I[h]] >= 0}
    lane_occ.append(1.0 if (F.LANE[th] >= 0 and F.LANE[th] in lanes) else 0.0)
    oi = [F.H2I[o] for o in opp if o in F.H2I]
    ncnt_true.append(float(F.C[np.ix_([th], oi)].sum()) if oi else 0.0)
w['true_lane_occupied'] = lane_occ; w['true_ncounter'] = ncnt_true
miss = w[w.rk > 1]
frac = lambda m: round(float(m.mean()), 4) if len(m) else None
R['error_decomp'] = dict(
    n_decisions=len(w), n_top1_miss=len(miss), miss_rate=round(float((w.rk>1).mean()),4),
    among_misses=dict(
        lane_conflict=frac(miss.true_lane_occupied == 1),
        niche_true_pop_bottom50=frac(miss.true_pop_rank < 0.5),
        version_drift_rankgap_gt20=frac((miss.true_fullhot_rank - miss.true_pop_rank) > 0.2),
        counter_driven=frac(miss.true_ncounter >= 1),
        recovered_in_top3=frac(miss.rk <= 3),
        top1_hit_true_pop_top25=frac(w[w.rk==1].true_pop_rank < 0.25),
    ),
    top1_by_pick_idx={str(i): round(float((w[w.pick_idx==i].rk==1).mean()),4) for i in range(5)},
    top1_by_stage={s: round(float((w[w.stage==s].rk==1).mean()),4)
                   for s in w.stage.unique() if (w.stage==s).sum()>=30},
    top1_by_true_pop_quartile={str(q): round(float((w[(w.true_pop_rank>=q/4)&(w.true_pop_rank<(q+1)/4)].rk==1).mean()),4)
                               for q in range(4)},
)
save()
print('  misses', R['error_decomp']['among_misses'], flush=True)

# ---------------- 5) robustness of the best candidate ------------------------ #
print('[5] robustness of best candidate', flush=True)
cands = {'base_lgb': ('lgb', BASE_FEATS), 'base_histgb': ('histgb', BASE_FEATS)}
# pick best Top1 from ranker/stage attempts
allc = {**{k:('ranker',k) for k in R['ranker']},
        **{k:('stage',k) for k in R['stage_specific']}}
best = max(allc, key=lambda k: R['ranker'][k]['metrics']['top1'] if k in R['ranker']
           else R['stage_specific'][k]['metrics']['top1'])
R['meta']['best_alt_candidate'] = best
best_top1 = (R['ranker'][best]['metrics']['top1'] if best in R['ranker']
             else R['stage_specific'][best]['metrics']['top1'])
cands[best] = ('ranker' if best in R['ranker'] else 'stage', best)

g2 = g.copy(); g2['month'] = g2.date.dt.month; g2['is_reg'] = g2.stage.isin(F.STAGES_REG)
R['robust'] = {}
def run_holdout(name, tframe, vframe):
    tsg = F.TrainStats(tframe)
    tx, tmx = F.build_decisions(tframe, tsg, groups=set(BASE_FEATS))
    vx, vmx = F.build_decisions(vframe, tsg, groups=set(BASE_FEATS))
    XXt, XXv = tx[BASE_FEATS].to_numpy(np.float32), vx[BASE_FEATS].to_numpy(np.float32)
    yy = tx.truth.to_numpy()
    out = {}
    for cname, (ckind, ckey) in cands.items():
        if ckind == 'lgb':
            m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                                   verbose=-1, n_jobs=4, random_state=13).fit(XXt, yy)
            s = m.predict_proba(XXv)[:, 1]
        elif ckind == 'histgb':
            m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                max_leaf_nodes=31, random_state=13).fit(XXt, yy)
            s = m.predict_proba(XXv)[:, 1]
        elif ckind == 'ranker':
            p = ckey.split('_'); ne, nl = int(p[0][2:]), int(p[1][2:])
            m = lgb.LGBMRanker(objective='lambdarank', n_estimators=ne, learning_rate=0.05,
                               num_leaves=nl, verbose=-1, n_jobs=4, random_state=13)
            m.fit(XXt, yy, group=np.bincount(tx.gid.to_numpy()).astype(int))
            s = m.predict(XXv)
        elif ckind == 'stage':
            nstage = int(ckey.split('_')[0])
            s = np.zeros(len(vx), dtype=np.float64)
            for st in range(nstage):
                lo, hi = (0, 2) if nstage == 2 and st == 0 else ((2, 5) if nstage == 2 else (st, st+1))
                mt = (tx.pick_idx >= lo) & (tx.pick_idx < hi)
                vt = (vx.pick_idx >= lo) & (vx.pick_idx < hi)
                m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                                       verbose=-1, n_jobs=4, random_state=13)
                m.fit(XXt[mt.to_numpy()], yy[mt.to_numpy()])
                s[vt.to_numpy()] = m.predict_proba(XXv[vt.to_numpy()])[:, 1]
        out[cname] = F.topk(vx, s)
        out[cname]['hot'] = F.topk(vx, vx.pop_pick.to_numpy())
    out['split_meta'] = tmx
    R['robust'][name] = out
    save()

run_holdout('temporal', tr_g, te_g)
run_holdout('stage_cgs_to_other', g2[g2.is_reg].drop(columns=['month','is_reg']),
            g2[~g2.is_reg].drop(columns=['month','is_reg']))
run_holdout('stage_to_jhs', g2[g2.stage!='jhs'].drop(columns=['month','is_reg']),
            g2[g2.stage=='jhs'].drop(columns=['month','is_reg']))
for mo in sorted(g2.month.unique()):
    run_holdout(f'lomo_{mo}', g2[g2.month!=mo].drop(columns=['month','is_reg']),
                g2[g2.month==mo].drop(columns=['month','is_reg']))
    print('  lomo', mo, {k:(v['top1'],v['top3']) for k,v in R['robust'][f'lomo_{mo}'].items() if isinstance(v,dict)}, flush=True)

R['meta']['total_sec'] = round(time.time()-t0,1)
save()
print('DONE', R['meta']['total_sec'], flush=True)
