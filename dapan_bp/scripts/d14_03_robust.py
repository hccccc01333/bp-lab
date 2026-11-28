# -*- coding: utf-8 -*-
"""D14 part 3: robustness of the winning ranker across stage / LOMO holdouts.
Reuses findings/D14_boost.json for candidate selection; writes D14_robust.json.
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

J = 'D:/Projects/KPLBPagentRL/dapan_bp/findings/D14_boost.json'
OUT = 'D:/Projects/KPLBPagentRL/dapan_bp/findings/D14_robust.json'
t0 = time.time()
prev = json.load(open(J, encoding='utf-8'))
rank = prev['ranker']
best = max(rank, key=lambda k: rank[k]['metrics']['top1'])
p = best.split('_'); ne, nl = int(p[0][2:]), int(p[1][2:])
R = {'meta': dict(best_ranker=best, n_estimators=ne, num_leaves=nl,
                  note='all stats (pop/pair/combo/trend) rebuilt from each split TRAIN only')}
def save():
    tmp = OUT+'.tmp'
    with open(tmp,'w',encoding='utf-8') as f: json.dump(R,f,ensure_ascii=False,indent=2,default=str)
    os.replace(tmp,OUT); assert os.path.getsize(OUT)>100

g = F.G26
g2 = g.copy(); g2['month'] = g2.date.dt.month; g2['is_reg'] = g2.stage.isin(F.STAGES_REG)
R['meta']['best_temporal_metrics'] = rank[best]['metrics']
save()

def run(name, tframe, vframe):
    ts = F.TrainStats(tframe)
    tx, _ = F.build_decisions(tframe, ts, groups=set(BASE_FEATS))
    vx, _ = F.build_decisions(vframe, ts, groups=set(BASE_FEATS))
    Xt, Xv = tx[BASE_FEATS].to_numpy(np.float32), vx[BASE_FEATS].to_numpy(np.float32)
    yt = tx.truth.to_numpy(); gtr = np.bincount(tx.gid.to_numpy()).astype(int)
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=ne, learning_rate=0.05,
                       num_leaves=nl, verbose=-1, n_jobs=4, random_state=13)
    m.fit(Xt, yt, group=gtr); s = m.predict(Xv)
    rk = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                            verbose=-1, n_jobs=4, random_state=13).fit(Xt, yt)
    sc = rk.predict_proba(Xv)[:, 1]
    out = dict(ranker=F.topk(vx, s), lgb=F.topk(vx, sc),
               hot=F.topk(vx, vx.pop_pick.to_numpy()),
               delta_ranker_vs_lgb=dict(
                   top1=F.paired_boot(F.hit_arrays(vx, sc)[0], F.hit_arrays(vx, s)[0]),
                   top3=F.paired_boot(F.hit_arrays(vx, sc)[1], F.hit_arrays(vx, s)[1])),
               meta=dict(train_games=len(tframe), test_games=len(vframe),
                         train_dec=len(yt)//max(1,len(np.unique(tx.gid)))*0+int(tx.gid.nunique()),
                         test_dec=int(vx.gid.nunique()), train_end=str(tframe.date.max().date()),
                         test_start=str(vframe.date.min().date()),
                         strong_pairs=ts.n_strong_pairs))
    R[name] = out; save()
    return out

print('[temporal]', flush=True)
o = run('temporal', g2.drop(columns=['month','is_reg']).iloc[:int(len(g)*0.6)],
        g2.drop(columns=['month','is_reg']).iloc[int(len(g)*0.6):])
print('  ranker', o['ranker'], 'lgb', o['lgb'], 'delta', o['delta_ranker_vs_lgb']['top1'], flush=True)

for name, tf, vf in [
    ('stage_cgs_to_other', g2[g2.is_reg].drop(columns=['month','is_reg']),
     g2[~g2.is_reg].drop(columns=['month','is_reg'])),
    ('stage_other_to_cgs', g2[~g2.is_reg].drop(columns=['month','is_reg']),
     g2[g2.is_reg].drop(columns=['month','is_reg'])),
    ('stage_to_jhs', g2[g2.stage!='jhs'].drop(columns=['month','is_reg']),
     g2[g2.stage=='jhs'].drop(columns=['month','is_reg'])),
]:
    o = run(name, tf, vf)
    print(' ', name, o['ranker'], o['lgb'], flush=True)

R['lomo'] = {}
for mo in sorted(g2.month.unique()):
    o = run(f'lomo_{mo}', g2[g2.month!=mo].drop(columns=['month','is_reg']),
            g2[g2.month==mo].drop(columns=['month','is_reg']))
    R['lomo'][str(mo)] = dict(ranker=o['ranker'], lgb=o['lgb'], hot=o['hot'],
                              delta=o['delta_ranker_vs_lgb'], meta=o['meta'])
    save()
    print(f'  LOMO {mo:2d}: ranker={o["ranker"]["top1"]}/{o["ranker"]["top3"]} '
          f'lgb={o["lgb"]["top1"]}/{o["lgb"]["top3"]} n={o["meta"]["test_dec"]}', flush=True)

# aggregate robustness summary
rk_t1 = [R['lomo'][m]['ranker']['top1'] for m in R['lomo']]
lg_t1 = [R['lomo'][m]['lgb']['top1'] for m in R['lomo']]
d_t1 = [R['lomo'][m]['delta']['top1']['mean'] for m in R['lomo']]
R['summary'] = dict(
    lomo_ranker_top1_mean=round(float(np.mean(rk_t1)),4),
    lomo_ranker_top1_min=round(float(np.min(rk_t1)),4),
    lomo_ranker_top1_max=round(float(np.max(rk_t1)),4),
    lomo_lgb_top1_mean=round(float(np.mean(lg_t1)),4),
    lomo_delta_mean=round(float(np.mean(d_t1)),4),
    lomo_delta_positive_months=int(sum(x>0 for x in d_t1)),
    lomo_n_months=len(d_t1),
)
save()
R['meta']['total_sec'] = round(time.time()-t0,1)
save()
print('DONE', R['summary'], flush=True)
