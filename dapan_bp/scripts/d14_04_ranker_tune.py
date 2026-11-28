# -*- coding: utf-8 -*-
"""D14 part 4: ranker x feature-set / hyperparameter sweep + quick holdout of winner."""
from __future__ import annotations
import sys, time, json, os
import numpy as np, pandas as pd
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
import d14_features as F
from d14_features import BASE_FEATS, GROUPS
import lightgbm as lgb

OUT = 'D:/Projects/KPLBPagentRL/dapan_bp/findings/D14_ranker_tune.json'
t0=time.time(); R={'meta':dict(note='ranker hyperparam x feature sweep')}
def save():
    tmp=OUT+'.tmp'
    with open(tmp,'w',encoding='utf-8') as f: json.dump(R,f,ensure_ascii=False,indent=2,default=str)
    os.replace(tmp,OUT); assert os.path.getsize(OUT)>20

g=F.G26; mid=int(len(g)*0.6); tg,eg=g.iloc[:mid],g.iloc[mid:]
ts=F.TrainStats(tg); tr,_=F.build_decisions(tg,ts); te,_=F.build_decisions(eg,ts)
ytr=tr.truth.to_numpy(); gtr=np.bincount(tr.gid.to_numpy()).astype(int)
save()

FEATSETS={
 'base':BASE_FEATS,
 'base+combo':BASE_FEATS+GROUPS['combo'],
 'base+trend':BASE_FEATS+GROUPS['trend'],
 'base+combo+trend':BASE_FEATS+GROUPS['combo']+GROUPS['trend'],
 'safe_full':[f for k in ['base','combo','stage','ability','trend'] for f in GROUPS[k]],
}
HP={
 'ne300_nl31':dict(n_estimators=300,learning_rate=0.05,num_leaves=31),
 'ne500_nl31':dict(n_estimators=500,learning_rate=0.05,num_leaves=31),
 'ne300_nl15':dict(n_estimators=300,learning_rate=0.05,num_leaves=15),
 'ne300_nl63':dict(n_estimators=300,learning_rate=0.05,num_leaves=63),
 'ne400_lr03_nl31':dict(n_estimators=400,learning_rate=0.03,num_leaves=31),
}
R['sweep']={}
ref_hits=None
for fname,feats in FEATSETS.items():
    Xt,Xv=tr[feats].to_numpy(np.float32),te[feats].to_numpy(np.float32)
    for hname,hp in HP.items():
        m=lgb.LGBMRanker(objective='lambdarank',verbose=-1,n_jobs=4,random_state=13,**hp)
        m.fit(Xt,ytr,group=gtr); s=m.predict(Xv)
        h=F.hit_arrays(te,s)
        if fname=='base' and hname=='ne300_nl31':
            ref_hits=h
            R['reference']=F.topk(te,s)
        cmp=dict(top1=F.paired_boot(ref_hits[0],h[0]),top3=F.paired_boot(ref_hits[1],h[1]))
        key=f'{fname}|{hname}'
        R['sweep'][key]=dict(metrics=F.topk(te,s),delta_vs_ref=cmp)
        save()
    print('done',fname,flush=True)

best=max(R['sweep'],key=lambda k:R['sweep'][k]['metrics']['top1'])
R['meta']['best']=best; R['meta']['best_metrics']=R['sweep'][best]['metrics']
save()
print('BEST',best,R['meta']['best_metrics'],flush=True)

# quick holdout of winner vs reference ranker
fname,hname=best.split('|')
bfeats=FEATSETS[fname]; bhp=HP[hname]
def hold(tg_,eg_,ts_=None):
    tsx=F.TrainStats(tg_)
    tx,_=F.build_decisions(tg_,tsx); vx,_=F.build_decisions(eg_,tsx)
    yy=tx.truth.to_numpy(); gg=np.bincount(tx.gid.to_numpy()).astype(int)
    def fit(feats,hp):
        m=lgb.LGBMRanker(objective='lambdarank',verbose=-1,n_jobs=4,random_state=13,**hp)
        m.fit(tx[feats].to_numpy(np.float32),yy,group=gg)
        return m.predict(vx[feats].to_numpy(np.float32))
    s1=fit(bfeats,bhp); s0=fit(BASE_FEATS,HP['ne300_nl31'])
    h0,h3=F.hit_arrays(vx,s0); h1,h13=F.hit_arrays(vx,s1)
    return dict(best=F.topk(vx,s1),ref=F.topk(vx,s0),
                delta=dict(top1=F.paired_boot(h0,h1),top3=F.paired_boot(h3,h13)),
                n=int(vx.gid.nunique()))

g2=g.copy(); g2['month']=g2.date.dt.month; g2['is_reg']=g2.stage.isin(F.STAGES_REG)
R['holdout']={}
for name,tf,vf in [
 ('stage_cgs_to_other',g2[g2.is_reg].drop(columns=['month','is_reg']),g2[~g2.is_reg].drop(columns=['month','is_reg'])),
 ('stage_to_jhs',g2[g2.stage!='jhs'].drop(columns=['month','is_reg']),g2[g2.stage=='jhs'].drop(columns=['month','is_reg'])),
]:
    R['holdout'][name]=hold(tf,vf); save()
    print(' ',name,R['holdout'][name]['best'],R['holdout'][name]['ref'],flush=True)
for mo in sorted(g2.month.unique()):
    R['holdout'][f'lomo_{mo}']=hold(g2[g2.month!=mo].drop(columns=['month','is_reg']),
                                   g2[g2.month==mo].drop(columns=['month','is_reg']))
    save()
    print('  lomo',mo,R['holdout'][f'lomo_{mo}']['best']['top1'],R['holdout'][f'lomo_{mo}']['ref']['top1'],flush=True)
ds=[v['delta']['top1']['mean'] for k,v in R['holdout'].items() if k.startswith('lomo_')]
R['summary']=dict(lomo_delta_mean=round(float(np.mean(ds)),4),
                  lomo_positive=int(sum(x>0 for x in ds)),lomo_n=len(ds))
save(); R['meta']['total_sec']=round(time.time()-t0,1); save()
print('DONE',R['summary'],flush=True)
