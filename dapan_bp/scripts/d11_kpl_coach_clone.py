# -*- coding: utf-8 -*-
"""D11 addendum: KPL 2026 coach decision reproduction (behavior cloning).
Task: given visible ban/pick prefix, predict the coach's next pick.
Validation: temporal split within 2026. Baselines: train-only popularity.
"""
from __future__ import annotations
import sys, numpy as np, pandas as pd
from collections import defaultdict
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
from d3_common import load_hero_kb, json_dump, OUT
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

kb = load_hero_kb()
name = kb['name_by_id']; counters = kb['counters']; partner = kb['partner']
lane = kb['lane_by_id']
g = pd.read_parquet('D:/Projects/KPLBPagentRL/dapan_bp/data/processed/games.parquet')
g = g[g.year == 2026].copy().sort_values('date').reset_index(drop=True)
print('KPL 2026 games:', len(g), 'date', g.date.min(), '->', g.date.max())

# hero universe from 2026 picks/bans
heroes = set()
for _, r in g.iterrows():
    heroes.update(int(x) for x in list(r.picks_blue)+list(r.picks_red)+list(r.bans_blue)+list(r.bans_red))
heroes = sorted(heroes)
print('hero universe:', len(heroes))

# T-tier from dapan_prior (peak_t_rank) -> numeric: T0=4,T1=3,T2=2,T3=1
pr = pd.read_parquet('D:/Projects/KPLBPagentRL/dapan_bp/data/processed/dapan_prior.parquet')
tier = {}
for _, r in pr.iterrows():
    tr = str(r.peak_t_rank)
    tier[int(r.hero_id)] = {'T0':4,'T1':3,'T2':2,'T3':1}.get(tr[:2],1)

# temporal split: first 60% train, last 40% test
mid = int(len(g)*0.6)
train_g, test_g = g.iloc[:mid], g.iloc[mid:]
print('train/test games:', len(train_g), len(test_g), 'split date', g.iloc[mid].date.date())

# train-only hero stats from TRAIN games
pick_cnt = defaultdict(int); ban_cnt = defaultdict(int)
for _, r in train_g.iterrows():
    for h in list(r.picks_blue)+list(r.picks_red): pick_cnt[int(h)] += 1
    for h in list(r.bans_blue)+list(r.bans_red): ban_cnt[int(h)] += 1
H = len(heroes)
pop_pick = {h:(pick_cnt[h]+0.5)/(len(train_g)*10+0.5*H) for h in heroes}
pop_ban = {h:(ban_cnt[h]+0.5)/(len(train_g)*10+0.5*H) for h in heroes}

# KPL pair co-occurrence from TRAIN (for partner feature)
pair_cnt = defaultdict(int)
for _, r in train_g.iterrows():
    for side in ('blue','red'):
        ps = [int(x) for x in r[f'picks_{side}']]
        for a in range(len(ps)):
            for b in range(a+1,len(ps)):
                pair_cnt[tuple(sorted((ps[a],ps[b])))] += 1

def build_decisions(frame):
    """Yield (feat dict, true_hero, meta) for each pick decision."""
    out = []
    for _, r in frame.iterrows():
        for side in ('blue','red'):
            opp = 'red' if side=='blue' else 'blue'
            mypicks = [int(x) for x in r[f'picks_{side}']]
            oppicks = [int(x) for x in r[f'picks_{opp}']]
            mybans = [int(x) for x in r[f'bans_{side}']]
            oppbans = [int(x) for x in r[f'bans_{opp}']]
            seen = set(mybans+oppbans+oppicks)
            for i in range(5):
                true = mypicks[i]
                visible = set(mypicks[:i]) | set(oppicks)  # my earlier picks + all opponent picks
                cand = [h for h in heroes if h not in seen and h not in visible]
                # opponent heroes that each candidate counters
                opp_set = set(oppicks)
                for h in cand:
                    n_counter = sum(1 for o in opp_set if (h,o) in counters)
                    n_countered = sum(1 for o in opp_set if (o,h) in counters)
                    # partner strength with my visible picks
                    plist = list(visible & set(mypicks[:i]))
                    if plist:
                        pw = [pair_cnt.get(tuple(sorted((h,p))),0) for p in plist]
                        partner_max = max(pw); partner_mean = float(np.mean(pw))
                    else:
                        partner_max = 0; partner_mean = 0.0
                    mylanes = {lane.get(p) for p in plist}
                    hlane = lane.get(h)
                    lane_open = 1 if (hlane and hlane not in mylanes) else 0
                    out.append(dict(
                        hero=h, pick_idx=i,
                        pop_pick=pop_pick[h], pop_ban=pop_ban[h],
                        tier=tier.get(h,1), n_counter=n_counter, n_countered=n_countered,
                        partner_max=partner_max, partner_mean=partner_mean, lane_open=lane_open,
                        truth=int(h==true)))
    return pd.DataFrame(out)

tr = build_decisions(train_g)
te = build_decisions(test_g)
print('decision rows train/test:', len(tr), len(te))

FEATS = ['pick_idx','pop_pick','pop_ban','tier','n_counter','n_countered','partner_max','partner_mean','lane_open']

def rank_metrics(df, score_col):
    # for each (game implicit group) we need group id; rebuild with group index
    pass

# Better: build with group id
def build_with_group(frame):
    rows=[]; gid=0
    for _, r in frame.iterrows():
        for side in ('blue','red'):
            opp = 'red' if side=='blue' else 'blue'
            mypicks=[int(x) for x in r[f'picks_{side}']]; oppicks=[int(x) for x in r[f'picks_{opp}']]
            mybans=[int(x) for x in r[f'bans_{side}']]; oppbans=[int(x) for x in r[f'bans_{opp}']]
            seen=set(mybans+oppbans+oppicks)
            for i in range(5):
                true=mypicks[i]; visible=set(mypicks[:i])|set(oppicks)
                cand=[h for h in heroes if h not in seen and h not in visible]
                opp_set=set(oppicks); plist=list(visible & set(mypicks[:i]))
                for h in cand:
                    nc=sum(1 for o in opp_set if (h,o) in counters)
                    nce=sum(1 for o in opp_set if (o,h) in counters)
                    pw=[pair_cnt.get(tuple(sorted((h,p))),0) for p in plist]
                    pmax=max(pw) if pw else 0; pmean=float(np.mean(pw)) if pw else 0.0
                    mylanes={lane.get(p) for p in plist}; hl=lane.get(h)
                    lopen=1 if (hl and hl not in mylanes) else 0
                    rows.append(dict(gid=gid,hero=h,pick_idx=i,pop_pick=pop_pick[h],pop_ban=pop_ban[h],
                        tier=tier.get(h,1),n_counter=nc,n_countered=nce,partner_max=pmax,partner_mean=pmean,
                        lane_open=lopen,truth=int(h==true)))
                gid+=1
    return pd.DataFrame(rows)

tr=build_with_group(train_g); te=build_with_group(test_g)

# model
m=lgb.LGBMClassifier(n_estimators=150,learning_rate=0.05,num_leaves=31,verbose=-1,n_jobs=4,random_state=13)
m.fit(tr[FEATS],tr.truth)
te['score']=m.predict_proba(te[FEATS])[:,1]
te['pop_score']=te.pop_pick

def topk(df,col):
    # rank within gid; correct if true hero is rank1 / rank3
    d=df.sort_values(['gid',col],ascending=[True,False]).copy()
    d['rk']=d.groupby('gid').cumcount()+1
    w=d[d.truth==1]
    return dict(top1=round(float((w.rk==1).mean()),4),top3=round(float((w.rk<=3).mean()),4),
                n_decisions=int(d.gid.nunique()))

res={'meta':{'train_games':len(train_g),'test_games':len(test_g),
             'hero_universe':len(heroes),'split_date':str(g.iloc[mid].date.date()),
             'task':'given visible ban/pick prefix, predict coach next pick',
             'caveat':'KPL list order assumed = BP order; no explicit per-hand order field'},
     'baseline_popularity':topk(te,'pop_score'),
     'model':topk(te,'score')}
json_dump(res,OUT+'/D11_kpl_coach_clone.json')
print('baseline',res['baseline_popularity'])
print('model',res['model'])
