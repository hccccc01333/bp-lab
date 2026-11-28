# -*- coding: utf-8 -*-
"""D2 Task 2: Pick distribution — dapan prior pick/win rates, strength vs familiarity."""
import sys, os, numpy as np, pandas as pd
from scipy import stats
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *

L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

d=load_peak(); g=game_frame(d); pr=load_prior(zero_as_nan=False); pr_z=load_prior(zero_as_nan=True)
N=d.game_key.nunique()
p("== 样本 == {} 局 / {} 行 pick；窗口 {} → {}；玩家哈希数 {}".format(
    N,len(d[d.is_pick]),g.date.min().date(),g.date.max().date(),d.player_hash.nunique()))

pk=d[d.is_pick].drop_duplicates(['game_key','hero_id'])
pick_freq=pk.groupby('hero_id').size().div(N).rename('sample_pick')
ban_freq=d[d.is_ban].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(N).rename('sample_ban')
p("被 pick 的英雄数:",len(pick_freq),"；pick 率范围 {:.4f}–{:.4f}".format(pick_freq.min(),pick_freq.max()))

# observed hero win rate in sample (team_win)
pk2=d[d.is_pick].copy()
hero_win=pk2.groupby('hero_id')['team_win'].agg(['mean','size']).rename(columns={'mean':'sample_win','size':'n_pick_rows'})
p("每英雄 pick 行数中位:",int(hero_win.n_pick_rows.median()))

M=pr[['hero_id','hero_name','all_pick_rate','peak_pick_rate','top_pick_rate','match_pick_rate',
      'all_win_rate','peak_win_rate','top_win_rate','match_win_rate','peak_ban_rate',
      'all_t_rank','peak_t_rank','kpl_role']].copy()
M=M.merge(pick_freq.rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M=M.merge(ban_freq.rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M=M.merge(hero_win.rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M[['sample_pick','sample_ban']]=M[['sample_pick','sample_ban']].fillna(0)

p("\n== 样本 pick 率 vs 官方口径（0当真实）==")
corr={}
for c in ['all_pick_rate','peak_pick_rate','top_pick_rate','match_pick_rate']:
    r=corr_ci(M.sample_pick,M[c],'pearson'); rs=corr_ci(M.sample_pick,M[c],'spearman')
    corr[c]=dict(pearson=r,spearman=rs)
    p(" {:<16} Pearson={:.3f} CI={} n={} | Spearman={:.3f} n={}".format(c,r['r'],r['ci'],r['n'],rs['r'],rs['n']))
p("\n== 0当缺失 口径 ==")
corr_z={}
for c in ['all_pick_rate','peak_pick_rate','top_pick_rate','match_pick_rate']:
    mm=pr_z.set_index('hero_id')[[c]].copy(); mm['sp']=M.set_index('hero_id').sample_pick.reindex(mm.index)
    r=corr_ci(mm[c],mm.sp,'pearson'); corr_z[c]=r
    p(" {:<16} Pearson={:.3f} n={}".format(c,r['r'],r['n']))

p("\n== 样本 pick 率 vs 官方 win 率（强度代理）==")
corr_win={}
for c in ['all_win_rate','peak_win_rate','top_win_rate','match_win_rate']:
    r=corr_ci(M.sample_pick,M[c],'pearson'); rs=corr_ci(M.sample_pick,M[c],'spearman')
    corr_win[c]=dict(pearson=r,spearman=rs)
    p(" {:<16} Pearson={:.3f} CI={} n={} | Spearman={:.3f} n={}".format(c,r['r'],r['ci'],r['n'],rs['r'],rs['n']))

p("\n== 样本 pick 率 vs 样本内实际胜率 ==")
r=corr_ci(M.sample_pick,M.sample_win,'pearson'); p(" Pearson={:.3f} n={} CI={}".format(r['r'],r['n'],r['ci']))

def partial(x,y,z):
    m=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)
    x,y,z=np.asarray(x)[m],np.asarray(y)[m],np.asarray(z)[m]
    if len(x)<6: return dict(n=len(x),r=np.nan)
    rx=x-np.polyval(np.polyfit(z,x,1),z); ry=y-np.polyval(np.polyfit(z,y,1),z)
    rr=stats.pearsonr(rx,ry)[0]
    # bootstrap
    rng=np.random.default_rng(1); bs=[]
    for _ in range(1500):
        i=rng.integers(0,len(x),len(x))
        if len(np.unique(z[i]))<3: continue
        a=x[i]-np.polyval(np.polyfit(z[i],x[i],1),z[i]); b=y[i]-np.polyval(np.polyfit(z[i],y[i],1),z[i])
        bs.append(stats.pearsonr(a,b)[0])
    lo,hi=np.percentile(bs,[2.5,97.5])
    return dict(n=int(len(x)),r=round(float(rr),4),ci=(round(float(lo),4),round(float(hi),4)))

p("\n== 偏相关：追强度 vs 追热度（控制其一）==")
pp1=partial(M.sample_pick,M.peak_win_rate,M.peak_pick_rate)
pp2=partial(M.sample_pick,M.peak_pick_rate,M.peak_win_rate)
p(" pick~win | pick_rate 偏相关: r={} CI={} n={}".format(pp1['r'],pp1['ci'],pp1['n']))
p(" pick~pick_rate | win 偏相关: r={} CI={} n={}".format(pp2['r'],pp2['ci'],pp2['n']))
pp3=partial(M.sample_pick,M.peak_ban_rate,M.peak_pick_rate)
p(" pick~ban_rate | pick_rate 偏相关: r={} CI={} n={}".format(pp3['r'],pp3['ci'],pp3['n']))

p("\n== 高手 vs 低手：pick 与强度/热度的相关 ==")
bins=[0,2200,2280,2340,9999]; labels=['<2200','2200-2280','2280-2340','>=2340']
seg={}
for i,b in enumerate(labels):
    sel=(d.masterScore>=bins[i])&(d.masterScore<bins[i+1]) if i<3 else (d.masterScore>=bins[3])
    sub=d[sel & d.is_pick].drop_duplicates(['game_key','hero_id'])
    ng=d[sel].game_key.nunique()
    seg[b]=sub.groupby('hero_id').size().div(ng)
segM=pd.DataFrame(seg).fillna(0)
seg_corr={}
for b in labels:
    tmp=pd.concat([segM[b].rename('sp'),pr.set_index('hero_id')[['peak_win_rate','peak_pick_rate','peak_ban_rate']]],axis=1).dropna()
    rw=stats.pearsonr(tmp.sp,tmp.peak_win_rate)[0]; rp=stats.pearsonr(tmp.sp,tmp.peak_pick_rate)[0]
    seg_corr[b]=dict(n=len(tmp),r_win=round(float(rw),3),r_pickrate=round(float(rp),3))
    p(" {:<10} n英雄={} r(win)={:.3f} r(pick_rate)={:.3f}".format(b,len(tmp),rw,rp))

p("\n== 熟练度代理：同一 player_hash 在多局重复选同一英雄 ==")
phero=pk2.groupby(['player_hash','hero_id']).size().rename('g').reset_index()
pgames=d.groupby('player_hash').game_key.nunique().rename('ng')
phero=phero.merge(pgames,on='player_hash')
phero['repeat']=phero.g>=2
repeat_rows=phero[phero.repeat].g.sum()
p(" 玩家数={}；玩家-英雄组合={}；重复组合={}；重复 pick 行={} / 总 pick 行={} = {:.4f}".format(
    d.player_hash.nunique(),len(phero),int(phero.repeat.sum()),int(repeat_rows),len(pk2),repeat_rows/len(pk2)))
# chance expectation (exact binomial: prob a player picks hero h in >=2 of ng games)
p_h_early=pk.groupby('hero_id').size().div(N).to_dict()
exp_players=0.0
for player,n_game in pgames.items():
    if n_game<2: continue
    for h,ph in p_h_early.items():
        prob=1-(1-ph)**n_game-n_game*ph*(1-ph)**(n_game-1)
        exp_players+=prob
p(" 严格二项随机期望：重复英雄-玩家组合≈{:.0f}（观测 {}）".format(exp_players,int(phero.repeat.sum())))
rep_hero=phero[phero.repeat].groupby('hero_id').size().rename('n_repeat_players')
M2=M.merge(rep_hero.rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M2['n_repeat_players']=M2.n_repeat_players.fillna(0)
M2['repeat_share']=M2.n_repeat_players/M2.n_pick_rows
for c in ['peak_win_rate','peak_pick_rate','sample_pick']:
    r=corr_ci(M2.repeat_share,M2[c],'pearson')
    p(" repeat_share vs {}: r={:.3f} n={}".format(c,r['r'],r['n']))
p(" 重复 pick 最多的英雄:",dict(rep_hero.sort_values(ascending=False).head(10).astype(int)))

# within-player paired: repeat vs new picks win
pk2=pk2.merge(phero[['player_hash','hero_id','repeat']],on=['player_hash','hero_id'],how='left')
paired=pk2.groupby('player_hash').repeat.nunique()
p(" 同时有重复与首次 pick 的玩家数:",int((paired==2).sum()))
both=pk2[pk2.player_hash.isin(paired[paired==2].index)]
for val in [True,False]:
    s=both[both.repeat==val]; lo,hi=wilson(s.team_win.sum(),len(s))
    p(" repeat={} n={} win={:.4f} CI=({:.4f},{:.4f}) 平均masterScore={:.1f}".format(
        val,len(s),s.team_win.mean(),lo,hi,s.masterScore.mean()))
# within-player paired difference (eliminates player skill)
wp=both.groupby('player_hash').apply(lambda s: s[s.repeat].team_win.mean()-s[~s.repeat].team_win.mean(),include_groups=False).dropna()
p(" 同玩家内 repeat−new 胜率差: 均值={:+.4f} 中位={:+.4f} 正差占比={:.1%} n玩家={} (Wilcoxon p={:.3g})".format(
    wp.mean(),wp.median(),(wp>0).mean(),len(wp),wilcoxon(wp).pvalue))
p(" 同玩家内 repeat−new masterScore 差: 均值={:+.1f}".format(
    both.groupby('player_hash').apply(lambda s: s[s.repeat].masterScore.mean()-s[~s.repeat].masterScore.mean(),include_groups=False).dropna().mean()))

p("\n== 负结果追因：pick 相关为何弱？ban 挤压效应 ==")
M['adj_pick']=M.sample_pick/(1-M.sample_ban.clip(upper=0.95))
p(" 样本 ban 率 top10 均值={:.3f}；pick 率 top10 均值={:.3f}".format(
    M.sample_ban.nlargest(10).mean(),M.sample_pick.nlargest(10).mean()))
avail_cmp={}
for c in ['peak_pick_rate','peak_win_rate','peak_ban_rate','match_pick_rate']:
    r1=corr_ci(M.sample_pick,M[c],'pearson'); r2=corr_ci(M.adj_pick,M[c],'pearson')
    avail_cmp[c]=dict(raw=r1['r'],adj=r2['r'],n=r1['n'])
    p(" r(原始pick,{})={:.3f} → r(可用条件下pick,{})={:.3f} (n={}/{})".format(c,r1['r'],c,r2['r'],r1['n'],r2['n']))
z=pr_z.set_index('hero_id')[[ 'peak_pick_rate','peak_win_rate']].copy()
z['adj']=M.set_index('hero_id').adj_pick.reindex(z.index)
for c in ['peak_pick_rate','peak_win_rate']:
    r=corr_ci(z[c],z.adj,'pearson'); p(" 0当缺失 r(可用条件下pick,{})={:.3f} n={}".format(c,r['r'],r['n']))

p("\n== 熟练度代理 2：超额重复（扣除英雄热度带来的机械重复）==")
# expected number of players repeating hero h under binomial null, given each player's n games
p_h=M.set_index('hero_id').sample_pick.to_dict()
ng=pgames.to_dict()
exp_rep={}
for h,ph in p_h.items():
    e=0.0
    for player,n_game in ng.items():
        if n_game>1:
            e+=1-(1-ph)**n_game-n_game*ph*(1-ph)**(n_game-1)
    exp_rep[h]=e
ER=pd.Series(exp_rep)
rep_obs=M2.set_index('hero_id').n_repeat_players.reindex(ER.index).fillna(0)
excess=rep_obs-ER
EM=pd.concat([excess.rename('excess'),ER.rename('expected'),rep_obs.rename('observed'),
              pr.set_index('hero_id')[['peak_win_rate','peak_pick_rate','peak_ban_rate']]],axis=1).dropna(subset=['excess'])
p(" 全英雄 observed repeat players={} expected={} excess={}".format(int(rep_obs.sum()),int(ER.sum()),int(excess.sum())))
for c in ['peak_win_rate','peak_pick_rate','peak_ban_rate']:
    r=corr_ci(EM.excess,EM[c],'pearson'); rs=corr_ci(EM.excess,EM[c],'spearman')
    p(" excess_repeat vs {}: Pearson={:.3f} n={} | Spearman={:.3f}".format(c,r['r'],r['n'],rs['r']))
p(" 超额重复最多的英雄:",dict(EM.excess.nlargest(10).round(1)))

p("\n== 熟练度代理 3：同英雄内 repeat vs new 的胜率（控制英雄固定效应）==")
hp=pk2.groupby(['hero_id','repeat'])['team_win'].agg(['mean','size']).unstack()
valid=hp[(hp[('size',True)]>=15)&(hp[('size',False)]>=15)]
diff=(valid[('mean',True)]-valid[('mean',False)])
p(" 可比英雄数={}；repeat胜率更高英雄数={} ({:.1%})；平均差={:+.4f}".format(
    len(diff),int((diff>0).sum()),(diff>0).mean(),diff.mean()))
from scipy.stats import wilcoxon
if len(diff)>5:
    w=wilcoxon(diff); p(" Wilcoxon 符号秩 p={:.4g}".format(w.pvalue))

p("\n== 早抢 vs 晚拿：pick 顺位与英雄强度 ==")
pk2['phase_order']=pk2['order']
early=pk2[pk2.order<=1]; late=pk2[pk2.order>=3]
eh=early.groupby('hero_id').size().div(early.game_key.nunique()).rename('early')
lh=late.groupby('hero_id').size().div(late.game_key.nunique()).rename('late')
E=pr.set_index('hero_id')[['peak_win_rate','peak_pick_rate','peak_ban_rate']].join(eh).join(lh).fillna(0)
E['early_minus_late']=E.early-E.late
for c in ['peak_win_rate','peak_pick_rate','peak_ban_rate']:
    r=corr_ci(E.early_minus_late,E[c],'pearson')
    p(" (早pick率−晚pick率) vs {}: r={:.3f} n={}".format(c,r['r'],r['n']))

res=dict(
 task=2, sample=dict(games=N,pick_rows=int(len(pk2)),window=[str(g.date.min().date()),str(g.date.max().date())],
   n_heroes=int(len(pick_freq)),n_players=int(d.player_hash.nunique())),
 corr_prior_pick=corr, corr_prior_pick_zero_missing=corr_z,
 corr_prior_win=corr_win, corr_sample_pick_vs_sample_win=r,
 partial=dict(pick_win_given_pickrate=pp1,pick_pickrate_given_win=pp2,pick_banrate_given_pickrate=pp3),
 master_score_seg=dict(labels=labels,games={b:int(d[(d.masterScore>=bins[i])&(d.masterScore<bins[i+1]) if i<3 else (d.masterScore>=bins[3])].game_key.nunique()) for i,b in enumerate(labels)},
   corr=seg_corr),
 mastery_proxy=dict(n_players=int(d.player_hash.nunique()),n_player_hero=int(len(phero)),
   n_repeat_combos=int(phero.repeat.sum()),n_repeat_rows=int(repeat_rows),repeat_share=round(float(repeat_rows/len(pk2)),4),
   expected_random_combos=round(float(exp_players),0),
   corr_repeat_share={c:corr_ci(M2.repeat_share,M2[c],'pearson') for c in ['peak_win_rate','peak_pick_rate','sample_pick']},
   paired_players=int((paired==2).sum()),
   paired_win={str(val):dict(n=int(len(both[both.repeat==val])),win=round(float(both[both.repeat==val].team_win.mean()),4)) for val in [True,False]}),
 availability_adjust=avail_cmp,
 excess_mastery=dict(total_observed=int(rep_obs.sum()),total_expected=int(ER.sum()),
   corr={c:corr_ci(EM.excess,EM[c],'pearson') for c in ['peak_win_rate','peak_pick_rate','peak_ban_rate']},
   top={str(k):round(float(v),1) for k,v in EM.excess.nlargest(10).items()}),
 within_hero_repeat_win=dict(n_heroes=int(len(diff)),n_positive=int((diff>0).sum()),
   mean_diff=round(float(diff.mean()),4),
   wilcoxon_p=round(float(w.pvalue),5) if len(diff)>5 else None),
 early_vs_late={c:corr_ci(E.early_minus_late,E[c],'pearson') for c in ['peak_win_rate','peak_pick_rate','peak_ban_rate']},
 caveat="prior 快照 2026-11-05，样本窗口 10-18→11-10；match_* 口径覆盖英雄少，win_rate 中 0 值按口径分别处理；player_hash 是每局观测玩家标识，非逐手决策者。",
)
save_json(res,os.path.join(FIND,"D2_pick.json"))
save_text(L,os.path.join(OUTD,"D2_pick.txt"))
print("pick done; r_pickrate=",corr['peak_pick_rate']['pearson']['r'],"r_win=",corr_win['peak_win_rate']['pearson']['r'])
