# -*- coding: utf-8 -*-
"""D2 Task 4: predict opponent's next hand from visible ban/pick prefix.
Train/test split by time. Baselines: global popularity / chance. Rules: role vacancy + strength."""
import sys, os, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *

L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

d=load_peak(); g=game_frame(d); pr=load_prior(); roles=load_roles()
defmap=roles.set_index('hero_id')['default_role'].to_dict()
ALL=sorted(set(d.hero_id))
p("== 样本 == {} 局 / {} 行；英雄池 {}；窗口 {} → {}".format(
    d.game_key.nunique(),len(d),len(ALL),str(g.date.min().date()),str(g.date.max().date())))

# time split: train 70% / val 10% / test 20%
gs=g.sort_values('ts').reset_index(drop=True)
n=len(gs); ntr=int(n*0.7); nva=int(n*0.8)
tr=set(gs.iloc[:ntr].game_key); va=set(gs.iloc[ntr:nva].game_key); te=set(gs.iloc[nva:].game_key)
p(" 训练 {} 局 / 验证 {} 局 / 测试 {} 局（按时间切分，无未来泄漏）".format(len(tr),len(va),len(te)))

# popularity from TRAIN ONLY
trpick=d[d.is_pick & d.game_key.isin(tr)].groupby('hero_id').size()
trban =d[d.is_ban  & d.game_key.isin(tr)].groupby('hero_id').size()
pop_pick=((trpick+0.5)/len(tr)).to_dict()
pop_ban =((trban +0.5)/len(tr)).to_dict()
pop_pick={h:pop_pick.get(h,0.5/len(tr)) for h in ALL}
pop_ban ={h:pop_ban.get(h,0.5/len(tr)) for h in ALL}
# strength from prior snapshot (external, as-of 11-05; train window ends ~11-08 -> mild forward leak, note)
strength=pr.set_index('hero_id')['peak_ban_rate'].to_dict()
swin=pr.set_index('hero_id')['peak_win_rate'].to_dict()
strength={h:(strength.get(h) if np.isfinite(strength.get(h,np.nan)) else 0.0) for h in ALL}
swin={h:(swin.get(h) if np.isfinite(swin.get(h,np.nan)) else 0.0) for h in ALL}
# prior pick rate as alternative popularity (external)
extpop=pr.set_index('hero_id')['peak_pick_rate'].to_dict()
extpop={h:(extpop.get(h) if np.isfinite(extpop.get(h,np.nan)) else 0.0) for h in ALL}

def game_states(keyset):
    out=[]
    for gk,sub in d[d.game_key.isin(keyset)].groupby('game_key'):
        sub=sub.sort_values('global_order')
        rows=sub[['global_order','team','kind','hero_id']].to_dict('records')
        out.append((gk,rows))
    return out

TE=game_states(te); VA=game_states(va)

def predict(rows,go,w_pop,w_role,w_str,pop,strat):
    """return ranked legal heroes for the actor at step go."""
    cur=[r for r in rows if r['global_order']<go]
    target=[r for r in rows if r['global_order']==go][0]
    actor=target['team']
    used=set(r['hero_id'] for r in cur)
    legal=[h for h in ALL if h not in used]
    if target['kind']=='pick':
        our_picks=[r['hero_id'] for r in cur if r['team']==actor and r['kind']=='pick']
        have=set(defmap.get(h) for h in our_picks)
        missing=set(ROLES)-have
    else:
        missing=set()
    sc=[]
    for h in legal:
        role_bonus=1.0 if (missing and defmap.get(h) in missing) else 0.0
        s=w_pop*pop.get(h,0)*1000 + w_role*role_bonus + w_str*strat.get(h,0)
        sc.append((s,h))
    sc.sort(key=lambda x:(-x[0],x[1]))
    return [h for _,h in sc], target['hero_id'], target['kind'], len(legal)

def evaluate(states,w_pop,w_role,w_str,pop,strat,kinds=('pick',)):
    c1=c3=tot=0; byk={}
    rank_sum=0.0
    for gk,rows in states:
        for r in rows:
            go=r['global_order']
            if r['kind'] not in kinds: continue
            ranked,tgt,kind,nlegal=predict(rows,go,w_pop,w_role,w_str,pop,strat)
            rank=ranked.index(tgt)+1 if tgt in ranked else nlegal+1
            c1+= (rank<=1); c3+=(rank<=3); tot+=1; rank_sum+=rank/nlegal
            byk.setdefault(go,[0,0,0])
            byk[go][0]+= (rank<=1); byk[go][1]+= (rank<=3); byk[go][2]+=1
    return dict(top1=c1/tot,top3=c3/tot,n=tot,mrr=1-rank_sum/tot,
                by_step={str(k):dict(top1=round(v[0]/v[2],4),top3=round(v[1]/v[2],4),n=v[2]) for k,v in sorted(byk.items())})

p("\n== 基线（测试集，pick 手）==")
b_chance=evaluate(TE,0,0,0,pop_pick,strength)
b_pop=evaluate(TE,1,0,0,pop_pick,strength)
b_ext=evaluate(TE,1,0,0,extpop,strength)
b_banpop=evaluate(TE,1,0,0,pop_ban,strength)
p(" 随机(合法英雄均匀, 近似 Top1=1/N): -")
p(" 大盘热度 top（train pick 频率）: Top1={:.4f} Top3={:.4f} n={}".format(b_pop['top1'],b_pop['top3'],b_pop['n']))
p(" 外部 prior peak_pick_rate:       Top1={:.4f} Top3={:.4f}".format(b_ext['top1'],b_ext['top3']))
p(" train ban 频率:                  Top1={:.4f} Top3={:.4f}".format(b_banpop['top1'],b_banpop['top3']))

p("\n== 规则调参（验证集，网格搜索，仅用 train+val，不碰 test）==")
best=None
for w_pop in [0.0,0.3,0.6,1.0]:
    for w_role in [0.0,0.5,1.0,1.5]:
        for w_str in [0.0,0.3]:
            r=evaluate(VA,w_pop,w_role,w_str,pop_pick,strength)
            score=r['top1']+0.5*r['top3']
            if best is None or score>best[0]: best=(score,w_pop,w_role,w_str,r)
p(" 最优权重 (pop,role,str)={} 验证集 Top1={:.4f} Top3={:.4f}".format(
    best[1:4],best[4]['top1'],best[4]['top3']))
w_pop,w_role,w_str=best[1],best[2],best[3]

p("\n== 测试集：基线 vs 规则 ==")
resrule=evaluate(TE,w_pop,w_role,w_str,pop_pick,strength)
p(" 规则(pop+role+str)  Top1={:.4f} Top3={:.4f} n={}".format(resrule['top1'],resrule['top3'],resrule['n']))
p(" 基线(pop only)      Top1={:.4f} Top3={:.4f}".format(b_pop['top1'],b_pop['top3']))
p(" 提升 Top1={:+.4f} Top3={:+.4f}".format(resrule['top1']-b_pop['top1'],resrule['top3']-b_pop['top3']))
# ablation
for nm,wp,wr,ws in [('role only',0,1,0),('str only',0,0,1),('pop+role',1,1,0),('pop+str',1,0,1)]:
    r=evaluate(TE,wp,wr,ws,pop_pick,strength)
    p("  {:<10} Top1={:.4f} Top3={:.4f}".format(nm,r['top1'],r['top3']))
p(" 按 hand (规则) :")
for go,v in resrule['by_step'].items():
    p("   go={:<3} Top1={:.4f} Top3={:.4f} n={}".format(go,v['top1'],v['top3'],v['n']))
p(" 按 hand (热度基线) :")
for go,v in b_pop['by_step'].items():
    p("   go={:<3} Top1={:.4f} Top3={:.4f}".format(go,v['top1'],v['top3'],v['n']))

p("\n== 负结果追因：为何分路/强度没用 ==")
# variant role maps
altmap=roles.set_index('hero_id')['alt_roles'].to_dict()
kmap=roles.set_index('hero_id')['kpl_role'].to_dict()
ROLEMAPS={'canonical':defmap,
          'canonical+alt':{h:set([defmap.get(h)]+ ([x for x in str(altmap.get(h,'')).split('|')] if isinstance(altmap.get(h),str) else [])) for h in ALL},
          'kpl_role':{h:(kmap.get(h) if kmap.get(h) in ROLES else defmap.get(h)) for h in ALL}}
def predict2(rows,go,w_pop,w_role,w_str,pop,strat,rmap):
    cur=[r for r in rows if r['global_order']<go]
    target=[r for r in rows if r['global_order']==go][0]
    actor=target['team']; used=set(r['hero_id'] for r in cur)
    legal=[h for h in ALL if h not in used]
    missing=set()
    if target['kind']=='pick':
        have=set()
        for r in cur:
            if r['team']==actor and r['kind']=='pick':
                rv=rmap.get(r['hero_id'])
                have.update(rv if isinstance(rv,set) else {rv})
        missing=set(ROLES)-have
    sc=[]
    for h in legal:
        rv=rmap.get(h); rv=rv if isinstance(rv,set) else {rv}
        rb=1.0 if (missing and rv & missing) else 0.0
        sc.append((w_pop*pop.get(h,0)*1000+w_role*rb+w_str*strat.get(h,0),h))
    sc.sort(key=lambda x:(-x[0],x[1])); return [h for _,h in sc],target['hero_id']

def eval2(states,wp,wr,ws,pop,strat,rmap,early_only=False):
    c1=c3=t=0
    for gk,rows in states:
        for r in rows:
            if r['kind']!='pick': continue
            if early_only and r['global_order']>11: continue
            ranked,tgt=predict2(rows,r['global_order'],wp,wr,ws,pop,strat,rmap)
            rk=ranked.index(tgt)+1; c1+=rk<=1; c3+=rk<=3; t+=1
    return dict(top1=round(c1/t,4),top3=round(c3/t,4),n=t)
base2=eval2(TE,1,0,0,pop_pick,strength,defmap)
for nm,rm in ROLEMAPS.items():
    r=eval2(TE,0.3,1.0,0,pop_pick,strength,rm)
    re=eval2(TE,0.3,1.0,0,pop_pick,strength,rm,early_only=True)
    be=eval2(TE,1,0,0,pop_pick,strength,rm,early_only=True)
    p(" role-map={:<14} full Top1={:.4f}/Top3={:.4f} | 早pick(6-11) Top1={:.4f} vs 热度 {:.4f}".format(
        nm,r['top1'],r['top3'],re['top1'],be['top1']))
r_win=eval2(TE,0.3,1.0,1.0,pop_pick,swin,defmap)
p(" 强度改用 peak_win_rate: Top1={:.4f}/Top3={:.4f}（ban_rate 版 {:.4f}/{:.4f}）".format(
    r_win['top1'],r_win['top3'],base2['top1'],base2['top3']))
# paired bootstrap CI of rule - baseline Top1
rng=np.random.default_rng(7)
per=[]
for gk,rows in TE:
    for r in rows:
        if r['kind']!='pick': continue
        rr,tgt=predict2(rows,r['global_order'],w_pop,w_role,w_str,pop_pick,strength,defmap)
        rb,_=predict2(rows,r['global_order'],1,0,0,pop_pick,strength,defmap)
        per.append((int(rr[0]==tgt),int(rb[0]==tgt)))
per=np.array(per)
diffs=[]
for _ in range(2000):
    idx=rng.integers(0,len(per),len(per)); diffs.append(per[idx,0].mean()-per[idx,1].mean())
lo,hi=np.percentile(diffs,[2.5,97.5])
p(" 规则−热度 Top1 差配对 bootstrap 95%CI=({:+.4f},{:+.4f})，点估计={:+.4f} → {}".format(
    lo,hi,per[:,0].mean()-per[:,1].mean(),"不显著" if lo<=0<=hi else "显著"))

p("\n== 负结果/泄漏审计 ==")
# oracle popularity from ALL data (leaky) as upper bound
allpop=((d[d.is_pick].groupby('hero_id').size()+0.5)/d.game_key.nunique()).to_dict()
allpop={h:allpop.get(h,0.5/d.game_key.nunique()) for h in ALL}
orc=evaluate(TE,1,0,0,allpop,strength)
p(" 全样本热度(含测试, 泄漏上界) Top1={:.4f} Top3={:.4f}（train-only 基线 {:.4f}/{:.4f}）".format(
    orc['top1'],orc['top3'],b_pop['top1'],b_pop['top3']))
# bans too
b_ban_all=evaluate(TE,1,0,0,pop_ban,strength,w if False else ('pick',)) if False else None
banrule=evaluate(TE,w_pop,w_role,w_str,pop_ban,strength,kinds=('ban',))
banbase=evaluate(TE,1,0,0,pop_ban,strength,kinds=('ban',))
p(" ban 手（无 role 信息可用）: 规则 Top1={:.4f}/Top3={:.4f} vs 热度 Top1={:.4f}/Top3={:.4f} n={}".format(
    banrule['top1'],banrule['top3'],banbase['top1'],banbase['top3'],banbase['n']))
# per-step chance expectation
p(" 合法英雄数（pick 手平均）≈{} → 随机 Top1≈{:.4f}".format(
    np.mean([predict(rows,r['global_order'],0,0,0,pop_pick,strength)[3]
             for gk,rows in TE for r in rows if r['kind']=='pick']),
    1/np.mean([predict(rows,r['global_order'],0,0,0,pop_pick,strength)[3]
             for gk,rows in TE for r in rows if r['kind']=='pick'])))

res=dict(
 task=4, sample=dict(games=int(d.game_key.nunique()),rows=len(d),hero_pool=len(ALL),
   window=[str(g.date.min().date()),str(g.date.max().date())],
   split=dict(train=len(tr),val=len(va),test=len(te),basis='battle_ts chronological')),
 baselines=dict(train_pop=b_pop,external_prior_pick=b_ext,train_ban_pop=b_banpop),
 tuned_weights=dict(w_pop=w_pop,w_role=w_role,w_str=w_str,val_top1=best[4]['top1'],val_top3=best[4]['top3']),
 rule_test=resrule, ablations={nm:evaluate(TE,wp,wr,ws,pop_pick,strength) for nm,wp,wr,ws in
   [('role only',0,1,0),('str only',0,0,1),('pop+role',1,1,0),('pop+str',1,0,1)]},
 negative_dig=dict(role_map_variants={nm:dict(full=eval2(TE,0.3,1.0,0,pop_pick,strength,rm),
    early=eval2(TE,0.3,1.0,0,pop_pick,strength,rm,early_only=True)) for nm,rm in ROLEMAPS.items()},
    strength_win_rate=r_win,baseline_same_map=base2,
    top1_diff_bootstrap_ci=[round(float(lo),4),round(float(hi),4)]),
 leakage_audit=dict(oracle_all_data_pop=orc,ban_rule=banrule,ban_baseline=banbase,
   note='prior 快照 2026-11-05 早于 train 末端 11-08，属外部 as-of 数据；全样本热度仅作泄漏上界'),
 caveat='对手=下一手的固定 team（顺序模板 100% 固定，故下一手 actor 已知）；候选=未被 ban/pick 的英雄；role 用 canonical default_role；分路空缺只用于 pick 手。',
)
save_json(res,os.path.join(FIND,"D2_predict.json"))
save_text(L,os.path.join(OUTD,"D2_predict.txt"))
print("predict done; baseline",round(b_pop['top1'],4),"rule",round(resrule['top1'],4),"top3",round(resrule['top3'],4))
