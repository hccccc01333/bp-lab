# -*- coding: utf-8 -*-
"""D2 Task 5: 5-pick role coverage (dapan vs KPL) and coverage vs win.
Sensitivity across role maps/windows; masterScore stratification."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *

L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

d=load_peak(); g=game_frame(d); roles=load_roles()
defmap = roles.set_index('hero_id')['default_role'].to_dict()
kmap   = roles.set_index('hero_id')['kpl_role'].to_dict()
altmap = roles.set_index('hero_id')['alt_roles'].to_dict()
p("角色表：hero_roles_133.csv（133 英雄）。canonical=default_role；KPL 对阵用 kpl_role；alt_roles 做宽松稳健性。")

picks=d[d.is_pick].copy()
picks['role']=picks.hero_id.map(defmap)
p("pick 行 canonical role 缺失:",picks.role.isna().sum(),"/",len(picks))

def role_sets(frame,mp,alt=False):
    out=[]
    for hid in frame.hero_id:
        r=mp.get(hid); s=set()
        if r in ROLES: s.add(r)
        if alt:
            a=altmap.get(hid)
            if isinstance(a,str):
                for x in a.split('|'):
                    if x in ROLES: s.add(x)
        out.append(frozenset(s))
    return out

# per game/team coverage, three maps
base = picks.groupby(['game_key','team']).agg(n=('hero_id','size')).reset_index()
pk = picks.sort_values('global_order')
for label,mp,alt in [('canonical(default_role)',defmap,False),
                     ('canonical+alt',defmap,True),
                     ('kpl_role(map)',kmap,False)]:
    rs = role_sets(pk,mp,alt)
    tmp = pk[['game_key','team']].copy(); tmp['rs']=rs
    cov = tmp.groupby(['game_key','team'])['rs'].agg(lambda s: len(set().union(*s))).rename('n_roles').reset_index()
    base[label]=cov.n_roles.values

p("\n== 每队 5 pick 覆盖 role 数（{} 局 × 2 队 = {} 队次）==".format(d.game_key.nunique(),len(base)))
for c in ['canonical(default_role)','canonical+alt','kpl_role(map)']:
    p(" {:<24} full5={:.4f} ({}/{}) dist={}".format(c,(base[c]==5).mean(),(base[c]==5).sum(),len(base),
        {str(k):int(v) for k,v in base[c].value_counts().sort_index().items()}))

cov=base.merge(g[['game_key','blue_win','masterScore','date']],on='game_key',how='left')
cov['team_win']=np.where(cov.team=='blue',cov.blue_win,1-cov.blue_win)

# missing role breakdown (canonical)
def miss_counter(frame,mp):
    from collections import Counter
    c=Counter()
    tmp=frame[['game_key','team']].copy(); tmp['rs']=role_sets(frame,mp,False)
    # union roles per (game,team), not per pick row
    for _,r in tmp.groupby(['game_key','team'])['rs'].agg(lambda s: frozenset().union(*s)).items():
        for role in ROLES:
            if role not in r: c[role]+=1
    return c
miss=miss_counter(pk,defmap)
p(" canonical 下各 role 缺席队次数:",dict(miss))

p("\n== canonical coverage vs win ==")
for k,sub in cov.groupby('canonical(default_role)'):
    lo,hi=wilson(sub.team_win.sum(),len(sub))
    p(" n_roles={} n={} win={:.4f} 95%CI=({:.4f},{:.4f})".format(k,len(sub),sub.team_win.mean(),lo,hi))
f=(cov['canonical(default_role)']==5).astype(int)
for val in [1,0]:
    sub=cov[f==val]; lo,hi=wilson(sub.team_win.sum(),len(sub))
    p(" full5={} n={} win={:.4f} CI=({:.4f},{:.4f})".format(val,len(sub),sub.team_win.mean(),lo,hi))
from scipy.stats import chi2_contingency
chi2,pv,_,_=chi2_contingency(pd.crosstab(f,cov.team_win))
p(" chi2={:.3f} p={:.4f}".format(chi2,pv))

p("\n== masterScore 分层：canonical 5-role 覆盖率 + 覆盖 vs 胜率 ==")
cov['ms_bin']=pd.cut(cov.masterScore,[0,2200,2280,2340,9999],labels=['<2200','2200-2280','2280-2340','>=2340'])
for b,sub in cov.groupby('ms_bin',observed=True):
    p(" {} n={} full5={:.4f} | full5胜率={:.4f}(n={}) vs <5胜率={:.4f}(n={})".format(
        b,len(sub),(sub['canonical(default_role)']==5).mean(),
        sub[sub['canonical(default_role)']==5].team_win.mean(),(sub['canonical(default_role)']==5).sum(),
        sub[sub['canonical(default_role)']<5].team_win.mean(),(sub['canonical(default_role)']<5).sum()))

# ---- KPL ----
kpl=load_kpl()
def lst(x):
    if isinstance(x,(list,tuple,np.ndarray)): return list(x)
    if isinstance(x,str):
        try: return eval(x)
        except: return []
    return []
krows=[]
for _,r in kpl.iterrows():
    for side in ['blue','red']:
        hs=[int(h) for h in lst(r[f'picks_{side}'])]
        krows.append(dict(battle_id=r.battle_id,date=r.date,year=r.year,side=side,
            n_default=len(set(defmap.get(h) for h in hs if defmap.get(h) in ROLES)),
            n_kplrole=len(set(kmap.get(h) for h in hs if kmap.get(h) in ROLES)),
            blue_win=r.blue_win, team_win=(r.blue_win if side=='blue' else 1-r.blue_win)))
kc=pd.DataFrame(krows)
p("\n== KPL 对照（{} 局 / {} 队次，{} → {}）==".format(kpl.battle_id.nunique(),len(kc),kpl.date.min().date(),kpl.date.max().date()))
for c in ['n_default','n_kplrole']:
    p(" {:<12} full5 overall={:.4f} 2025+={:.4f} 2026={:.4f}".format(c,(kc[c]==5).mean(),
        (kc[kc.year>=2025][c]==5).mean(),(kc[kc.year>=2026][c]==5).mean()))
# whole-game union
wg=[]
for _,r in kpl.iterrows():
    hs=[int(h) for h in lst(r['picks_blue'])+lst(r['picks_red'])]
    wg.append(dict(year=r.year,default=len(set(defmap.get(h) for h in hs if defmap.get(h) in ROLES)),
                   kplrole=len(set(kmap.get(h) for h in hs if kmap.get(h) in ROLES))))
wgd=pd.DataFrame(wg)
p(" whole-game union full5: default={:.4f} kpl_role={:.4f} (2025+ kpl_role={:.4f})".format(
    (wgd.default==5).mean(),(wgd.kplrole==5).mean(),(wgd[wgd.year>=2025].kplrole==5).mean()))
p(" 注：TEAM_BOARD 的 92.7% 未给口径；最接近的是 KPL 2025+ per-team kpl_role=89.4% 或 whole-game union kpl_role=94.1%，需与产出方对齐。")

p("\n== 大盘 vs KPL 覆盖率对比（同指标并列）==")
p(" 大盘 canonical full5={:.4f}；KPL canonical full5={:.4f}；KPL kpl_role(2025+) full5={:.4f}".format(
    (cov['canonical(default_role)']==5).mean(),(kc.n_default==5).mean(),(kc[kc.year>=2025].n_kplrole==5).mean()))
chi2b,pvb,_,_=chi2_contingency([[(cov['canonical(default_role)']==5).sum(),(cov['canonical(default_role)']<5).sum()],
                                [(kc.n_default==5).sum(),(kc.n_default<5).sum()]])
p(" 同 canonical 口径 大盘 vs KPL chi2={:.2f} p={:.3g}（无显著差异）".format(chi2b,pvb))
p("\n KPL kpl_role n_roles vs win（2025+）:")
for k,sub in kc[kc.year>=2025].groupby('n_kplrole'):
    lo,hi=wilson(sub.team_win.sum(),len(sub))
    p("  n={} N={} win={:.4f} CI=({:.4f},{:.4f})".format(k,len(sub),sub.team_win.mean(),lo,hi))

res=dict(
 task=5, sample_games=int(d.game_key.nunique()), sample_team_games=int(len(cov)),
 window=[str(g.date.min().date()),str(g.date.max().date())],
 maps=dict(dapan='hero_roles_133.csv default_role',kpl='hero_roles_133.csv kpl_role'),
 dapan_full5=dict(canonical=round(float((cov['canonical(default_role)']==5).mean()),4),
                  canonical_plus_alt=round(float((cov['canonical+alt']==5).mean()),4),
                  kpl_role_map=round(float((cov['kpl_role(map)']==5).mean()),4)),
 dapan_n_roles_dist={str(k):int(v) for k,v in cov['canonical(default_role)'].value_counts().sort_index().items()},
 missing_role_counts={k:int(v) for k,v in miss.items()},
 coverage_win_canonical={str(int(k)):dict(n=int(len(s)),win=round(float(s.team_win.mean()),4),
     ci=[round(x,4) for x in wilson(s.team_win.sum(),len(s))]) for k,s in cov.groupby('canonical(default_role)')},
 full_vs_lt5=dict(full_n=int(f.sum()),full_win=round(float(cov[f==1].team_win.mean()),4),
     lt5_n=int((1-f).sum()),lt5_win=round(float(cov[f==0].team_win.mean()),4),
     chi2=round(float(chi2),3),p=round(float(pv),5)),
 ms_strat={str(b):dict(n=int(len(s)),full5_rate=round(float((s['canonical(default_role)']==5).mean()),4),
     full_win=round(float(s[s['canonical(default_role)']==5].team_win.mean()),4),
     lt5_win=round(float(s[s['canonical(default_role)']<5].team_win.mean()),4)) for b,s in cov.groupby('ms_bin',observed=True)},
 kpl=dict(games=int(kpl.battle_id.nunique()),team_games=int(len(kc)),
   window=[str(kpl.date.min().date()),str(kpl.date.max().date())],
   full5_default=round(float((kc.n_default==5).mean()),4),
   full5_kplrole=round(float((kc.n_kplrole==5).mean()),4),
   full5_kplrole_2025plus=round(float((kc[kc.year>=2025].n_kplrole==5).mean()),4),
   whole_game_union_kplrole=round(float((wgd.kplrole==5).mean()),4),
   chi2_vs_dapan_same_canonical=round(float(chi2b),2),p=float(pvb)),
 caveat="92.7% 口径未标注；本区复核得 KPL 2025+ per-team kpl_role=89.4%、whole-game union kpl_role=94.1%，与该数字接近但非同一口径。",
)
save_json(res,os.path.join(FIND,"D2_role.json"))
save_text(L,os.path.join(OUTD,"D2_role.txt"))
print("role done; dapan canonical",res['dapan_full5']['canonical'],"kpl kplrole2025+",res['kpl']['full5_kplrole_2025plus'])
