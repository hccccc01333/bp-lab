# -*- coding: utf-8 -*-
"""D14 sanity: reproduce D11 20.19%/38.89% exactly with base features."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
import d14_features as F
import lightgbm as lgb

g = F.G26
mid = int(len(g) * 0.6)
tr_g, te_g = g.iloc[:mid], g.iloc[mid:]
print('games', len(g), 'train', len(tr_g), 'test', len(te_g), 'split', g.iloc[mid].date.date())
t0 = time.time()
ts = F.TrainStats(tr_g)
print('stats time', round(time.time()-t0,1), 'strong pairs', ts.n_strong_pairs,
      'trend meta', ts.trend_meta)
tr, mtr = F.build_decisions(tr_g, ts, groups=set(F.BASE_FEATS))
te, mte = F.build_decisions(te_g, ts, groups=set(F.BASE_FEATS))
print('rows tr/te', len(tr), len(te), 'dec', mtr['n_decisions'], mte['n_decisions'],
      'build time', round(time.time()-t0,1))
m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                       verbose=-1, n_jobs=4, random_state=13)
m.fit(tr[F.BASE_FEATS], tr.truth)
te['score'] = m.predict_proba(te[F.BASE_FEATS])[:, 1]
print('baseline pop', F.topk(te, te.pop_pick.to_numpy()))
print('model       ', F.topk(te, te.score.to_numpy()))
print('total time', round(time.time()-t0,1))
