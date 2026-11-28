# -*- coding: utf-8 -*-
"""D2 Task 1: Ban distribution — dapan prior, KPL, masterScore segments."""
import sys, os, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *

L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

d=load_peak(); g=game_frame(d); pr=load_prior(zero_as_nan=False); pr_z=load_prior(zero_as_nan=True); fresh=load_fresh()
N=d.game_key.nunique()
p("== 样本 ==")
p(" player_bp_peak 去重 {} 局 × 20 手 = {} 行；窗口 {} → {}（masterScore {}–{}）".format(
    N,len(d),g.date.min().date(),g.date.max().date(),int(g.masterScore.min()),int(g.masterScore.max())))
p(" peak_bp_fresh {} 局 / {} 行；窗口 {} → {}（独立交叉验证）".format(
    fresh.game_key.nunique(),len(fresh),fresh.date.min(),fresh.date.max()))

# ---- per-hero ban frequency ----
def ban_freq(frame,key='game_key'):
    b=frame[frame.is_ban].drop_duplicates([key,'hero_id']) if 'is_ban' in frame else frame[frame.kind=='ban'].drop_duplicates([key,'hero_id'])
    ng=frame[key].nunique()
    return b.groupby('hero_id').size().div(ng).rename('ban_rate_sample')

s_ban=ban_freq(d)
f_ban=fresh[fresh.kind=='ban'].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(fresh.game_key.nunique()).rename('ban_rate_fresh')
p("\n player_bp_peak 出现过的 ban 英雄数:",len(s_ban),"；fresh:",len(f_ban))
_ov=pd.concat([s_ban.rename('a'),f_ban.rename('b')],axis=1).dropna()
p(" 两份独立样本 ban_rate 相关 (Pearson):",round(float(stats.pearsonr(_ov.a,_ov.b)[0]),4),
  "n=",len(_ov))

# ---- KPL ban rate ----
kpl=load_kpl()
def lst(x):
    if isinstance(x,(list,tuple,np.ndarray)): return list(x)
    if isinstance(x,str):
        try: return eval(x)
        except: return []
    return []
kb={}
for subset,label in [(kpl,'all'),(kpl[kpl.year>=2025],'2025+')]:
    c={}
    for col in ['bans_blue','bans_red']:
        for x in subset[col]:
            for h in lst(x): c[int(h)]=c.get(int(h),0)+1
    kb[label]=pd.Series({h:v/len(subset) for h,v in c.items()},name=f'kpl_ban_{label}')
p("\n KPL: {} 局；每局 ban 数分布: {}".format(kpl.battle_id.nunique(),dict(kpl.ban_count.value_counts().sort_index())))
p(" KPL ban 英雄数 all={} 2025+={}".format(len(kb['all']),len(kb['2025+'])))

# ---- merge ----
M=pr[['hero_id','hero_name','all_ban_rate','peak_ban_rate','top_ban_rate','match_ban_rate',
      'all_pick_rate','peak_pick_rate','peak_win_rate','all_win_rate','kpl_role']].copy()
M=M.merge(s_ban.rename('sample_ban').rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M=M.merge(f_ban.rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M=M.merge(kb['all'].rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M=M.merge(kb['2025+'].rename('kpl_ban_2025').rename_axis('hero_id').reset_index(),on='hero_id',how='left')
M['sample_ban']=M['sample_ban'].fillna(0); M['ban_rate_fresh']=M['ban_rate_fresh'].fillna(0)
M['kpl_ban_all']=M['kpl_ban_all'].fillna(0); M['kpl_ban_2025']=M['kpl_ban_2025'].fillna(0)

p("\n== 大盘 ban_rate 与官方 prior 各口径相关（0 视为缺失）==")
corr_prior={}
for c in ['all_ban_rate','peak_ban_rate','top_ban_rate','match_ban_rate']:
    r1=corr_ci(M['sample_ban'],M[c],'pearson'); r2=corr_ci(M['sample_ban'],M[c],'spearman')
    corr_prior[c]=dict(pearson=r1,spearman=r2)
    p(" {:<16} Pearson r={:.3f} CI={} n={} p={:.2g} | Spearman={:.3f} n={}".format(
        c,r1['r'],r1['ci'],r1['n'],r1['p'],r2['r'],r2['n']))
p("\n 0=缺失 vs 0=真实 的口径对比:")
zero_cmp={}
for c in ['all_ban_rate','peak_ban_rate','top_ban_rate']:
    mm=pr.set_index('hero_id')[[c]].copy(); mm['sb']=M.set_index('hero_id')['sample_ban'].reindex(mm.index)
    r0=corr_ci(mm[c],mm['sb'],'pearson')
    mmz=pr_z.set_index('hero_id')[[c]].copy(); mmz['sb']=M.set_index('hero_id')['sample_ban'].reindex(mmz.index)
    rz=corr_ci(mmz[c],mmz['sb'],'pearson')
    p("  {:<16} 0当真实: r={:.3f} n={} | 0当缺失: r={:.3f} n={}".format(c,r0['r'],r0['n'],rz['r'],rz['n']))
    zero_cmp[c]=dict(as_real=r0['r'],n_real=r0['n'],as_missing=rz['r'],n_missing=rz['n'])

p("\n== 与 KPL ban 率相关（验证两个 meta 是否脱钩）==")
corr_kpl={}
for c in ['kpl_ban_all','kpl_ban_2025']:
    r1=corr_ci(M['sample_ban'],M[c],'pearson'); r2=corr_ci(M['sample_ban'],M[c],'spearman')
    corr_kpl[c]=dict(pearson=r1,spearman=r2)
    p(" {:<14} Pearson r={:.3f} CI={} n={} p={:.3g} | Spearman={:.3f} n={}".format(
        c,r1['r'],r1['ci'],r1['n'],r1['p'],r2['r'],r2['n']))

# Fisher z difference on common heroes (sample vs prior peak, vs KPL)
def fisher_diff(x,y1,y2):
    """Test r(x,y1) vs r(x,y2) on the same heroes (dependent overlapping correlations)."""
    x=np.asarray(x); y1=np.asarray(y1); y2=np.asarray(y2)
    m=np.isfinite(x)&np.isfinite(y1)&np.isfinite(y2)
    x,y1,y2=x[m],y1[m],y2[m]; n=m.sum()
    r1=stats.pearsonr(x,y1)[0]; r2=stats.pearsonr(x,y2)[0]
    z1=np.arctanh(np.clip(r1,-0.9999,0.9999)); z2=np.arctanh(np.clip(r2,-0.9999,0.9999))
    z=(z1-z2)/np.sqrt(2/(n-3))
    return dict(n=int(n),r_prior=round(float(r1),4),r_kpl=round(float(r2),4),z=round(float(z),3),p=round(float(2*stats.norm.sf(abs(z))),5))
fish=fisher_diff(M['sample_ban'],M['peak_ban_rate'],M['kpl_ban_all'])
fish25=fisher_diff(M['sample_ban'],M['peak_ban_rate'],M['kpl_ban_2025'])
p("\n Fisher z r(样本,官方peak) vs r(样本,KPL all):",fish)
p(" Fisher z r(样本,官方peak) vs r(样本,KPL 2025+):",fish25)
p("\n Fisher z（同英雄上 r(样本,官方peak ban) vs r(样本,KPL ban)）:",fish)

# top bans comparison
p("\n== 样本 Top-15 ban 英雄 vs 官方 peak ban rate / KPL ban rate ==")
top=M.sort_values('sample_ban',ascending=False).head(15)
p(top[['hero_id','hero_name','sample_ban','ban_rate_fresh','peak_ban_rate','all_ban_rate','kpl_ban_all','kpl_ban_2025','kpl_role']].to_string(index=False))
p("\n== KPL(2025+) Top-15 ban 英雄在样本里的 ban 率 ==")
tk=M.sort_values('kpl_ban_2025',ascending=False).head(15)
p(tk[['hero_id','hero_name','kpl_ban_2025','sample_ban','peak_ban_rate','kpl_role']].to_string(index=False))

# ---- masterScore segments ----
p("\n== 按 masterScore 分段的 ban 分布 ==")
bins=[0,2200,2280,2340,9999]; labels=['<2200','2200-2280','2280-2340','>=2340']
seg={}
for b in labels:
    idx=d.masterScore.between(*(dict(zip(labels,zip(bins[:-1],bins[1:])))[b]),inclusive='left') if b!='>=2340' else d.masterScore>=2340
    sub=d[idx & d.is_ban].drop_duplicates(['game_key','hero_id'])
    ng=d[idx].game_key.nunique()
    seg[b]=sub.groupby('hero_id').size().div(ng)
    p(" {:<10} 局数={:<5} ban 行数={:<6} 英雄数={}".format(b,ng,len(sub),len(seg[b])))
segM=pd.DataFrame(seg).fillna(0)
p("\n 各段 ban 率之间的 Spearman 相关:")
p(segM.corr(method='spearman').round(3).to_string())
p("\n 各段 top-8 ban 英雄（hero_id: rate）:")
for b in labels:
    p("  {:<10} {}".format(b, ", ".join(f"{h}:{v:.3f}" for h,v in segM[b].sort_values(ascending=False).head(8).items())))
p("\n 各段 ban 率 vs 官方 peak_ban_rate 相关:")
seg_corr={}
for b in labels:
    tmp=pd.concat([segM[b].rename('sb'),pr.set_index('hero_id')['peak_ban_rate']],axis=1).dropna()
    r=stats.spearmanr(tmp.sb,tmp.peak_ban_rate)[0]
    seg_corr[b]=dict(n=len(tmp),rho=round(float(r),3))
    p("  {:<10} rho={:.3f} n={}".format(b,r,len(tmp)))

# negative-result digging: overlap of top ban lists
p("\n== 负结果追因：两个 meta 重合度 ==")
common=set(s_ban.index)&set(kb['all'].index)
p(" 共同英雄数:",len(common))
topS=set(M.sort_values('sample_ban',ascending=False).head(20).hero_id)
topK=set(M.sort_values('kpl_ban_all',ascending=False).head(20).hero_id)
p(" 样本 top20 与 KPL top20 重合:",len(topS&topK),sorted(topS&topK))
p(" 样本 top20 中 kpl ban 率均值={:.4f}；KPL top20 中样本 ban 率均值={:.4f}".format(
    M[M.hero_id.isin(topS)].kpl_ban_all.mean(), M[M.hero_id.isin(topK)].sample_ban.mean()))
# leave-one-out influence on KPL correlation
mm=M[['sample_ban','kpl_ban_all']].dropna()
loo=[stats.pearsonr(mm.drop(i).sample_ban,mm.drop(i).kpl_ban_all)[0] for i in mm.index]
p(" leave-one-out r(样本,KPL) 范围: {:.3f} ~ {:.3f}（中位数 {:.3f}）".format(min(loo),max(loo),np.median(loo)))
p(" Jaccard(top20 样本, top20 KPL)={:.3f}".format(len(topS&topK)/len(topS|topK)))

p("\n== 负结果追因 2：去掉共同'常驻 ban'后，两个 meta 还相关吗 ==")
perm=set(M.sort_values('sample_ban',ascending=False).head(5).hero_id)|set(M.sort_values('kpl_ban_all',ascending=False).head(5).hero_id)
p(" 去掉的常驻 ban 英雄:",sorted(perm))
M2=M[~M.hero_id.isin(perm)]
for c in ['kpl_ban_all','kpl_ban_2025']:
    r=corr_ci(M2['sample_ban'],M2[c],'pearson')
    p(" 去常驻后 r(样本,{})={:.3f} CI={} n={}".format(c,r['r'],r['ci'],r['n']))
p(" 样本 top20 但 KPL ban<0.05 的英雄:",sorted(M[M.hero_id.isin(topS)&(M.kpl_ban_all<0.05)].hero_id.tolist()))
p(" KPL top20 但样本 ban<0.05 的英雄:",sorted(M[M.hero_id.isin(topK)&(M.sample_ban<0.05)].hero_id.tolist()))

p("\n== 负结果追因 3：all_ban_rate 为何与样本负相关 ==")
mm=pr_z.set_index('hero_id')
p(" all_ban_rate 有效英雄数:",mm.all_ban_rate.notna().sum(),"其中>0.1:",(mm.all_ban_rate>0.1).sum())
p(" 样本 ban 率 vs all_ban_rate 散点（all_ban_rate>0.1 的英雄）:")
t=pd.concat([M.set_index('hero_id')['sample_ban'],mm['all_ban_rate'],mm['peak_ban_rate']],axis=1).query('all_ban_rate>0.1').sort_values('all_ban_rate',ascending=False)
p(t.head(20).round(3).to_string())

p("\n== 补充：pick 侧的 meta 相关性 ==")
sp=M.set_index('hero_id')['sample_ban']*0  # placeholder
pk_freq=d[d.is_pick].drop_duplicates(['game_key','hero_id']).groupby('hero_id').size().div(N).rename('sample_pick')
kpl_pick={}
for subset,label in [(kpl,'all'),(kpl[kpl.year>=2025],'2025+')]:
    c={}
    for col in ['picks_blue','picks_red']:
        for x in subset[col]:
            for h in lst(x): c[int(h)]=c.get(int(h),0)+1
    kpl_pick[label]=pd.Series({h:v/(2*len(subset)) for h,v in c.items()})
P=pr[['hero_id','peak_pick_rate','peak_win_rate','all_pick_rate']].copy()
P=P.merge(pk_freq.rename_axis('hero_id').reset_index(),on='hero_id',how='left')
P=P.merge(kpl_pick['all'].rename('kpl_pick_all').rename_axis('hero_id').reset_index(),on='hero_id',how='left')
P=P.merge(kpl_pick['2025+'].rename('kpl_pick_2025').rename_axis('hero_id').reset_index(),on='hero_id',how='left')
P[['sample_pick','kpl_pick_all','kpl_pick_2025']]=P[['sample_pick','kpl_pick_all','kpl_pick_2025']].fillna(0)
for c in ['peak_pick_rate','kpl_pick_all','kpl_pick_2025']:
    r=corr_ci(P.sample_pick,P[c],'pearson')
    p(" r(样本 pick, {})={:.3f} n={}".format(c,r['r'],r['n']))
r_pick_ban=corr_ci(P.sample_pick,P.hero_id.map(M.set_index('hero_id').sample_ban),'pearson')
p(" r(样本 pick, 样本 ban)={:.3f} n={}".format(r_pick_ban['r'],r_pick_ban['n']))

meta_extra=dict(
 fisher_peak_vs_kpl_2025=fish25,
 jaccard_top20=round(len(topS&topK)/len(topS|topK),4),
 kpl_only_top20=sorted(M[M.hero_id.isin(topK)&(M.sample_ban<0.05)].hero_id.tolist()),
 sample_only_top20=sorted(M[M.hero_id.isin(topS)&(M.kpl_ban_all<0.05)].hero_id.tolist()),
 corr_kpl_excl_permanent={c:corr_ci(M2['sample_ban'],M2[c],'pearson') for c in ['kpl_ban_all','kpl_ban_2025']},
 zero_policy_compare=zero_cmp,
 pick_corrs={c:corr_ci(P.sample_pick,P[c],'pearson') for c in ['peak_pick_rate','kpl_pick_all','kpl_pick_2025']},
 corr_pick_vs_ban=r_pick_ban,
)
res=dict(
 task=1, sample=dict(games=N,rows=len(d),window=[str(g.date.min().date()),str(g.date.max().date())],
   master_score=[float(g.masterScore.min()),float(g.masterScore.max())],
   crosscheck_fresh_games=int(fresh.game_key.nunique()),
   r_peak_vs_fresh=round(float(stats.pearsonr(_ov.a,_ov.b)[0]),4)),
 kpl=dict(games=int(kpl.battle_id.nunique()),ban_per_game=dict(kpl.ban_count.value_counts().sort_index().items()),
   window=[str(kpl.date.min().date()),str(kpl.date.max().date())],
   n_heroes=int(len(kb['all']))),
 corr_prior=corr_prior, corr_kpl=corr_kpl, fisher=fish, meta_dig=meta_extra,
 seg_master_score=dict(bins=bins,labels=labels,
   games={b:int(d[d.masterScore.between(bins[i],bins[i+1],inclusive='left') if b!='>=2340' else d.masterScore>=bins[-2]].game_key.nunique()) for i,b in enumerate(labels)},
   rho_vs_prior=seg_corr,
   top8={b:{str(k):round(float(v),4) for k,v in segM[b].sort_values(ascending=False).head(8).items()} for b in labels},
   cross_seg_spearman=segM.corr(method='spearman').round(3).to_dict()),
 top20_overlap=dict(n=int(len(topS&topK)),heroes=sorted(topS&topK)),
 caveat="prior 快照 2026-11-05，样本窗口 10-18→11-19（时间部分重叠，非严格 as-of）；prior 中 0 值按缺失处理；KPL ban 列表来自 games.parquet（只读对照）。",
)
save_json(res,os.path.join(FIND,"D2_ban.json"))
save_text(L,os.path.join(OUTD,"D2_ban.txt"))
print("ban done; r_prior_peak=",corr_prior['peak_ban_rate']['pearson']['r'],"r_kpl=",corr_kpl['kpl_ban_all']['pearson']['r'])
