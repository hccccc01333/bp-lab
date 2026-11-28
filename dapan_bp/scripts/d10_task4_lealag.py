# -*- coding: utf-8 -*-
"""D10 Task 4: KPL -> dapan ban transmission (lead-lag, a core belief).

DATA LIMITATION first: KPL games.parquet ends 2026-10-27; dapan fresh starts 10-18.
Overlap is only 24 games across 4 calendar days -> a literal 0..14-day lag correlation
has n<=4 pairs and is severely underpowered. We therefore run FIVE angles and report
power honestly:
  (a) literal lag 0..14 daily cross-correlation on the overlap (n pairs listed)
  (b) adoption test: is the D2 KPL-only cluster ever banned by dapan, and does it rise?
  (c) KPL onset month for each cluster hero from full KPL history (monthly ban rate)
  (d) does KPL's 2026-H2 preference show up MORE in dapan's late dense window than its
      early dense window? (paired bootstrap on the CHANGE in correlation)
  (e) cross-sectional r(KPL ban rate, dapan ban share) at each window (D2 replication)
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import d10_common as C

OUT = C.OUT
SEED = 20261123
KNOWN = {517:"大司命",157:"不知火舞",503:"狂铁",156:"",186:"",193:"",523:"西施",527:""}


def kpl_ban_rate(k, start, end):
    sub = k[(k.date >= start) & (k.date <= end)]
    cnt={}; N=0
    for col in ["bans_blue","bans_red"]:
        for x in sub[col]:
            if isinstance(x,(list,np.ndarray)):
                N+=len(x)
                for h in x:
                    h=int(h);cnt[h]=cnt.get(h,0)+1
    return cnt,N,len(sub)


def kpl_daily_cluster(k, heroset):
    rows={}
    for day,g in k.groupby("day"):
        nb=0; tot=0
        for col in ["bans_blue","bans_red"]:
            for x in g[col]:
                if isinstance(x,(list,np.ndarray)):
                    tot+=len(x)
                    nb+=sum(1 for h in x if int(h) in heroset)
        rows[day]=(nb/tot if tot else np.nan, nb, tot, len(g))
    return rows


def dapan_daily_cluster(f, heroset):
    rows={}
    for day,g in f[f.kind=="ban"].groupby("date"):
        nb=0;tot=len(g)
        for h in g.hero_id.dropna():
            if int(h) in heroset: nb+=1
        rows[day]=(nb/tot if tot else np.nan,nb,tot,g.game_key.nunique())
    return rows


def cross_corr(x, y, lags, B=1000, seed=0):
    """x=KPL daily, y=dapan daily; dict keyed by date string.
    corr at lag L: x[t] with y[t+L] (KPL leads by L days)."""
    out=[]
    rng=np.random.default_rng(seed)
    common=sorted(set(x)&set(y))
    xd={pd.Timestamp(d).timestamp()//86400:v[0] for d,v in x.items()}
    yd={pd.Timestamp(d).timestamp()//86400:v[0] for d,v in y.items()}
    for L in lags:
        pairs=[]
        for k,v in xd.items():
            if not np.isfinite(v):continue
            if (k+L) in yd and np.isfinite(yd[k+L]):
                pairs.append((v,yd[k+L]))
        if len(pairs)<3:
            out.append(dict(lag=L,n_pairs=len(pairs),r=np.nan,ci=[np.nan,np.nan],p=np.nan))
            continue
        a=np.array([p[0] for p in pairs]);b=np.array([p[1] for p in pairs])
        r=stats.pearsonr(a,b).statistic if a.std()>0 and b.std()>0 else np.nan
        # bootstrap CI over pairs
        vals=[]
        for _ in range(B):
            idx=rng.integers(0,len(a),len(a))
            if a[idx].std()>0 and b[idx].std()>0:
                vals.append(np.corrcoef(a[idx],b[idx])[0,1])
        ci=np.percentile(vals,[2.5,97.5]).tolist() if vals else [np.nan,np.nan]
        # permutation p under null of no lead-lag: shuffle y values
        obs=abs(r);cnt=0
        for _ in range(3000):
            bp=rng.permutation(b)
            if a.std()>0 and bp.std()>0 and abs(np.corrcoef(a,bp)[0,1])>=obs:
                cnt+=1
        out.append(dict(lag=L,n_pairs=len(pairs),r=float(r),ci=[float(ci[0]),float(ci[1])],
                        p_perm=(cnt+1)/3001))
    return out


def run():
    f=C.load_fresh(); k=C.load_kpl()
    cluster=set(C.CLUSTER)
    print(f"[coverage] fresh {f.date.min()}..{f.date.max()} {f.game_key.nunique()}g")
    print(f"[coverage] KPL {k.date.min().date()}..{k.date.max().date()} {len(k)}g")
    ko=k[(k.date>="2026-10-18")&(k.date<="2026-10-27")]
    print(f"[coverage] OVERLAP 10-18..10-27: {len(ko)} games, {ko.date.dt.date.nunique()} calendar days")
    print(f"[coverage] cluster KPL ban share full={sum(1 for c in ['bans_blue','bans_red'] for x in ko[c] if isinstance(x,(list,np.ndarray)) for h in x if int(h) in cluster)}/{sum(len(x) for c in ['bans_blue','bans_red'] for x in ko[c] if isinstance(x,(list,np.ndarray)))}")

    kd=kpl_daily_cluster(k,cluster)
    dd=dapan_daily_cluster(f,cluster)
    ov=sorted(set(kd)&set(dd))
    print(f"[overlap daily] common days={ov}")
    lagres=cross_corr(kd,dd,list(range(0,15)),B=1000,seed=SEED)
    for z in lagres:
        print(f"  lag {z['lag']:2d}: n_pairs={z['n_pairs']} r={z['r']:.3f} "
              f"CI[{z['ci'][0]:.3f},{z['ci'][1]:.3f}] p_perm={z['p_perm']:.3f}")

    # (b) adoption test: daily dapan cluster ban share, trend + window comparison
    ddays=sorted(dd)
    share=np.array([dd[d][0] for d in ddays]); ng=np.array([dd[d][3] for d in ddays])
    x=np.arange(len(ddays))- (len(ddays)-1)/2
    sl,ic,r,p,se=stats.linregress(x,share)
    print(f"[adoption] dapan cluster ban share: mean={np.nanmean(share):.5f} "
          f"max={np.nanmax(share):.5f} days={len(ddays)} slope/day={sl:.2e} p={p:.3f}")
    # early-dense vs late-dense
    da=np.array([dd[d][0] for d in ddays if "2026-10-29"<=d<="2026-11-02"])
    db=np.array([dd[d][0] for d in ddays if "2026-11-15"<=d<="2026-11-19"])
    print(f"[adoption] dense A mean={np.nanmean(da):.5f} (n={len(da)}) "
          f"dense B mean={np.nanmean(db):.5f} (n={len(db)})")

    # (c) KPL onset month for each cluster hero (from full history).
    # METRIC NOTE: D2's "ban rate" = fraction of GAMES where hero is banned (game presence),
    # NOT slot share. Use game presence on BOTH sides here for D2 comparability.
    onset=[]
    k=k.copy(); k["ym"]=k.date.dt.to_period("M").astype(str)
    fb=f[(f.date>="2026-11-15")&(f.date<="2026-11-19")&(f.kind=="ban")]
    n_games_late=fb.game_key.nunique()
    for h in C.CLUSTER:
        mrows={}
        for ym,g in k.groupby("ym"):
            nb=0
            for col in ["bans_blue","bans_red"]:
                for x in g[col]:
                    if isinstance(x,(list,np.ndarray)):
                        nb+=sum(1 for z in x if int(z)==h)
            mrows[ym]=(nb/len(g) if len(g) else np.nan,len(g))  # game presence
        months=sorted(mrows)
        onset_m=None
        for i in range(len(months)-2):
            rates=[mrows[m][0] for m in months[i:i+3]]
            if all(np.isfinite(v) for v in rates) and min(rates)>=0.10 and mrows[months[i]][1]>=15:
                onset_m=months[i];break
        dbshare=(fb.hero_id==h).sum()/n_games_late  # dapan game presence
        kp25=[mrows[m][0] for m in months if m>="2025-01" and np.isfinite(mrows[m][0])]
        onset.append(dict(hero=h,name=KNOWN.get(h,""),kpl_onset_month_ge10pct=onset_m,
                          kpl_2025plus_game_presence=float(np.mean(kp25)) if kp25 else np.nan,
                          kpl_last3m_game_presence=float(np.nanmean([mrows[m][0] for m in months[-3:]])),
                          dapan_late_game_presence=float(dbshare),
                          dapan_late_bans=int((fb.hero_id==h).sum()),
                          dapan_late_games=n_games_late))
    print("\n[KPL onset vs dapan adoption]")
    for o in onset:print(" ",o)

    # (d)+(e) KPL preference -> dapan over time, cross-sectional over all heroes
    h1c,h1N,_=kpl_ban_rate(k,"2026-01-01","2026-06-30")
    h2c,h2N,_=kpl_ban_rate(k,"2026-07-01","2026-10-27")
    krate=np.array([h2c.get(h,0)/h2N for h in range(101,651)])
    # fresh dense windows
    dof=f.drop_duplicates("game_key").set_index("game_key").date.to_dict()
    gbf={}
    for gk,g in f[f.kind=="ban"].groupby("game_key"):
        gbf[gk]=list(g.hero_id.dropna().astype(int))
    def keys(lo,hi):return [k2 for k2,d in dof.items() if lo<=d<=hi]
    def shares(keys_):
        cnt={};tot=0
        for kk in keys_:
            for h in gbf.get(kk,[]):cnt[h]=cnt.get(h,0)+1;tot+=1
        return np.array([cnt.get(h,0)/tot for h in range(101,651)]),tot
    sA,tA=shares(keys("2026-10-29","2026-11-02"))
    sB,tB=shares(keys("2026-11-15","2026-11-19"))
    mask=(krate>0)|(sA>0)|(sB>0)
    rA,ciA=C.boot_corr(krate[mask],sA[mask],"pearson",B=2000,seed=SEED+1)
    rB,ciB=C.boot_corr(krate[mask],sB[mask],"pearson",B=2000,seed=SEED+2)
    # paired bootstrap of rB-rA
    rng=np.random.default_rng(SEED+3)
    xa=krate[mask];ya=sA[mask];yb=sB[mask];n=len(xa)
    diffs=[]
    for _ in range(2000):
        i=rng.integers(0,n,n)
        if xa[i].std()==0:continue
        diffs.append(np.corrcoef(xa[i],yb[i])[0,1]-np.corrcoef(xa[i],ya[i])[0,1])
    dlo,dhi=np.percentile(diffs,[2.5,97.5])
    print(f"\n[KPL->dapan cross-sectional] r(KPL2026H2, dapan_A)={rA:.3f} CI[{ciA[0]:.3f},{ciA[1]:.3f}]")
    print(f"                          r(KPL2026H2, dapan_B)={rB:.3f} CI[{ciB[0]:.3f},{ciB[1]:.3f}]")
    print(f"                          delta rB-rA={rB-rA:.3f} CI[{dlo:.3f},{dhi:.3f}] n_heroes={n}")

    out=dict(coverage=dict(kpl_end=str(k.date.max().date()),overlap_games=len(ko),
                           overlap_days=len(ov),overlap_days_list=ov),
             lag_correlations=lagres,
             adoption=dict(mean_share=float(np.nanmean(share)),max_share=float(np.nanmax(share)),
                           slope_per_day=float(sl),p=float(p),
                           dense_A_mean=float(np.nanmean(da)),dense_B_mean=float(np.nanmean(db))),
             kpl_onset=onset,
             cross_sectional=dict(r_KPL_vs_dapanA=rA,ci_A=list(ciA),
                                  r_KPL_vs_dapanB=rB,ci_B=list(ciB),
                                  delta_rB_minus_rA=float(rB-rA),delta_ci=[float(dlo),float(dhi)],
                                  n_heroes=n))
    path=os.path.join(OUT,"findings","D10_task4_lealag.json")
    C.write_json(out,path)
    return out


if __name__=="__main__":
    run()
