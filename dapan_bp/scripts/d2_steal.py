# -*- coding: utf-8 -*-
"""D2 Task 3: 以抢代ban — ban->pick carryover, early grab vs late take, selection bias."""
import sys, os, numpy as np, pandas as pd
from scipy import stats, optimize
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *

L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

d=load_peak(); g=game_frame(d); pr=load_prior()
N=d.game_key.nunique()
p("== 样本 == {} 局；窗口 {} → {}；ban {} 手 / pick {} 手".format(
    N,str(d.battle_time.min()),str(d.battle_time.max()),int(d.is_ban.sum()),int(d.is_pick.sum())))

# ---- A. within-game ban->pick overlap ----
b=d[d.is_ban][['game_key','hero_id']]
k=d[d.is_pick][['game_key','hero_id','team','order','global_order','team_win','masterScore','player_hash']]
ov=b.merge(k,on=['game_key','hero_id'])
p("\n[A] 同局内被 ban 英雄出现在 pick 的次数: {} / {} ban 行（{:.2%}）".format(
    len(ov),len(b),len(ov)/len(b)))
p("  结论：单局内 ban 后不可能再 pick（英雄移出候选池），'以抢代ban'只能跨局/跨队比较。")

# ---- B. cross-game ban->pick carryover (time split) ----
g2=g.sort_values('ts').reset_index(drop=True)
half=len(g2)//2
H1=set(g2.iloc[:half].game_key); H2=set(g2.iloc[half:].game_key)
b1=d[d.is_ban & d.game_key.isin(H1)].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(len(H1)).rename('ban_H1')
b2=d[d.is_ban & d.game_key.isin(H2)].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(len(H2)).rename('ban_H2')
k1=d[d.is_pick & d.game_key.isin(H1)].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(len(H1)).rename('pick_H1')
k2=d[d.is_pick & d.game_key.isin(H2)].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(len(H2)).rename('pick_H2')
T=pd.concat([b1,b2,k1,k2],axis=1).fillna(0)
p("\n[B] 时间对半（各 {} 局）：英雄层面相关".format(half))
for name,x,y in [('ban_H1→pick_H2',T.ban_H1,T.pick_H2),('pick_H1→pick_H2',T.pick_H1,T.pick_H2),
                 ('ban_H1→ban_H2',T.ban_H1,T.ban_H2)]:
    r=corr_ci(x,y,'pearson'); p("  {:<16} r={:.3f} n={} CI={}".format(name,r['r'],r['n'],r['ci']))
def partial(x,y,z):
    m=np.isfinite(x)&np.isfinite(y)&np.isfinite(z); x,y,z=np.asarray(x)[m],np.asarray(y)[m],np.asarray(z)[m]
    rx=x-np.polyval(np.polyfit(z,x,1),z); ry=y-np.polyval(np.polyfit(z,y,1),z)
    return dict(n=int(len(x)),r=round(float(stats.pearsonr(rx,ry)[0]),4))
pp=partial(T.ban_H1,T.pick_H2,T.pick_H1)
p("  ban_H1→pick_H2 | pick_H1 偏相关: r={} n={}".format(pp['r'],pp['n']))

# ---- C. contested heroes: early grab vs late take ----
ban_rate=d[d.is_ban].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(N)
contested=set(ban_rate.nlargest(20).index)
p("\n[C] 抢手英雄定义：样本 ban 率 Top20（范围 {:.3f}–{:.3f}）".format(
    ban_rate.nlargest(20).min(),ban_rate.nlargest(20).max()))
pk=k.copy()
pk['contested']=pk.hero_id.isin(contested)
pk['grp']=np.where(pk.order<=1,'early',np.where(pk.order>=3,'late','mid'))
# leave-one-out player skill (exclude current game outcome -> avoid leakage)
gmap=d.groupby('game_key').agg(player=('player_hash','first'),tw=('target_won','first'))
ptw=gmap.groupby('player').tw.agg(['sum','count'])
gmap['skill_loo']=[(ptw.loc[pl,'sum']-tw)/(ptw.loc[pl,'count']-1) if ptw.loc[pl,'count']>1 else np.nan
                   for pl,tw in zip(gmap.player,gmap.tw)]
pk['player_skill']=pk.game_key.map(gmap.skill_loo)

p("\n 抢手英雄被 pick 的行分布:")
p(pd.crosstab(pk[pk.contested].grp,pk[pk.contested].team_win,margins=True).to_string())
early=pk[pk.contested & (pk.grp=='early')]; late=pk[pk.contested & (pk.grp=='late')]
for name,s in [('early',early),('late',late),('mid',pk[pk.contested&(pk.grp=='mid')])]:
    lo,hi=wilson(s.team_win.sum(),len(s))
    p(" {:<5} n={:<6} win={:.4f} CI=({:.4f},{:.4f}) 平均masterScore={:.1f} 玩家历史胜率={:.4f}".format(
        name,len(s),s.team_win.mean(),lo,hi,s.masterScore.mean(),s.player_skill.mean()))
z=(early.team_win.mean()-late.team_win.mean())/np.sqrt(early.team_win.var()/len(early)+late.team_win.var()/len(late))
p(" 差值 early−late = {:+.4f}  z={:.2f} p={:.4g}".format(
    early.team_win.mean()-late.team_win.mean(),z,2*stats.norm.sf(abs(z))))

hp=early.groupby('hero_id').team_win.agg(['mean','size']).join(late.groupby('hero_id').team_win.agg(['mean','size']),lsuffix='_e',rsuffix='_l')
hp=hp[(hp.size_e>=20)&(hp.size_l>=20)]
dif=hp.mean_e-hp.mean_l
p("\n 英雄内配对（early/late 各≥20 行）英雄数={}：early 更高 {} 个 ({:.1%})，平均差={:+.4f} Wilcoxon p={:.4g}".format(
    len(dif),int((dif>0).sum()),(dif>0).mean(),dif.mean(),stats.wilcoxon(dif).pvalue))

p("\n 分层（抢手英雄）:")
for side in ['blue','red']:
    ea=pk[pk.contested&(pk.grp=='early')&(pk.team==side)]; la=pk[pk.contested&(pk.grp=='late')&(pk.team==side)]
    p("  side={} early n={} win={:.4f} | late n={} win={:.4f} diff={:+.4f}".format(
        side,len(ea),ea.team_win.mean(),len(la),la.team_win.mean(),ea.team_win.mean()-la.team_win.mean()))
for lo_ms,hi_ms in [(0,2250),(2250,2300),(2300,9999)]:
    ea=pk[pk.contested&(pk.grp=='early')&(pk.masterScore.between(lo_ms,hi_ms))]
    la=pk[pk.contested&(pk.grp=='late')&(pk.masterScore.between(lo_ms,hi_ms))]
    p("  ms[{},{}) early n={} win={:.4f} | late n={} win={:.4f} diff={:+.4f}".format(
        lo_ms,hi_ms,len(ea),ea.team_win.mean(),len(la),la.team_win.mean(),ea.team_win.mean()-la.team_win.mean()))

p("\n 逻辑回归 team_win ~ early + 英雄ban率 + 蓝方 + masterScore + 玩家历史胜率（抢手英雄 pick 行）:")
sub=pk[pk.contested & pk.grp.isin(['early','late'])].dropna(subset=['player_skill','masterScore']).copy()
feat=np.column_stack([np.ones(len(sub)),(sub.grp=='early').astype(float),
    sub.hero_id.map(ban_rate).values,(sub.team=='blue').astype(float),
    (sub.masterScore-2280)/70,sub.player_skill])
names=['const','early','hero_ban_rate','blue','masterScore','player_skill']
y=sub.team_win.values
def nll(beta):
    z=feat@beta
    return -np.sum(y*z-np.logaddexp(0,z))+0.01*np.sum(beta[1:]**2)
beta=optimize.minimize(nll,np.zeros(feat.shape[1]),method='BFGS').x
def hess(b):
    prb=1/(1+np.exp(-(feat@b))); W=prb*(1-prb)
    return feat.T@(feat*W[:,None])+0.02*np.eye(feat.shape[1])
se=np.sqrt(np.diag(np.linalg.inv(hess(beta))))
for n,cb,cs in zip(names,beta,se):
    p("  {:<16} coef={:+.4f} se={:.4f} z={:+.2f} OR={:.3f}".format(n,cb,cs,cb/cs,np.exp(cb)))
p("  n={}（未聚类到局/玩家，标准误偏乐观）".format(len(sub)))

# ---- D. ban vs take ----
p("\n[D] '抢' vs 'ban'：同一抢手英雄在 ban 局 vs 被 pick 局的胜率")
rows=[]
for h in sorted(contested):
    banned_games=set(d[d.is_ban&(d.hero_id==h)].game_key)
    picked=d[d.is_pick&(d.hero_id==h)]
    ban_w=gmap.loc[list(banned_games),'tw'].mean() if banned_games else np.nan
    pick_w=picked.team_win.mean() if len(picked) else np.nan
    rows.append(dict(hero_id=h,ban_games=len(banned_games),pick_rows=len(picked),ban_win=ban_w,pick_win=pick_w))
BD=pd.DataFrame(rows).dropna()
p(" 英雄数={}；ban 局玩家胜率均值={:.4f}；pick 该英雄的队伍胜率均值={:.4f}".format(
    len(BD),BD.ban_win.mean(),BD.pick_win.mean()))
p(" 英雄内 pin: pick_win>ban_win 的英雄数={}/{}".format(int((BD.pick_win>BD.ban_win).sum()),len(BD)))
p(" 注：ban 局用 target_won（观测玩家胜负），pick 局用 picker team_win，主体不同，仅作方向性参考（强选择偏差）。")

res=dict(
 task=3, sample=dict(games=N,window=[str(d.battle_time.min()),str(d.battle_time.max())],
   ban_rows=int(d.is_ban.sum()),pick_rows=int(d.is_pick.sum())),
 within_game_overlap=dict(n=int(len(ov)),rate=round(float(len(ov)/len(b)),5)),
 carryover=dict(corr={"ban_H1_pick_H2":corr_ci(T.ban_H1,T.pick_H2,'pearson'),
    "pick_H1_pick_H2":corr_ci(T.pick_H1,T.pick_H2,'pearson'),
    "ban_H1_ban_H2":corr_ci(T.ban_H1,T.ban_H2,'pearson')},
    partial_banH1_pickH2_given_pickH1=pp,half_games=half),
 early_vs_late=dict(n_early=int(len(early)),n_late=int(len(late)),
   win_early=round(float(early.team_win.mean()),4),win_late=round(float(late.team_win.mean()),4),
   ci_early=[round(x,4) for x in wilson(early.team_win.sum(),len(early))],
   ci_late=[round(x,4) for x in wilson(late.team_win.sum(),len(late))],
   skill_early=round(float(early.player_skill.mean()),4),skill_late=round(float(late.player_skill.mean()),4),
   within_hero=dict(n=int(len(dif)),n_positive=int((dif>0).sum()),mean_diff=round(float(dif.mean()),4),
     wilcoxon_p=round(float(stats.wilcoxon(dif).pvalue),5)),
   logistic={n:dict(coef=round(float(b),4),se=round(float(s),4),z=round(float(b/s),2)) for n,b,s in zip(names,beta,se)}),
 ban_vs_take=dict(n_heroes=int(len(BD)),ban_win_mean=round(float(BD.ban_win.mean()),4),
   pick_win_mean=round(float(BD.pick_win.mean()),4),n_pick_better=int((BD.pick_win>BD.ban_win).sum()),
   caveat='ban 局用 target_won，pick 局用 picker team_win，主体不同，强选择偏差'),
 caveat='抢=team内order<=1；放出来再拿=order>=3；抢手英雄=样本ban率top20。ban率来自同一批局（共同信息/选择偏差）。',
)
save_json(res,os.path.join(FIND,"D2_steal.json"))
save_text(L,os.path.join(OUTD,"D2_steal.txt"))
print("steal done; early",res['early_vs_late']['win_early'],"late",res['early_vs_late']['win_late'])
