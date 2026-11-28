# -*- coding: utf-8 -*-
"""D10 Task 5: does ban consensus track TRUE post-game win-rate consensus?

Uses d1_common.load_peak_games() (correct team-win label from winCamp; target_won avoided)
and d3_common.load_fresh_labeled() (fresh with recovered team win). No masterScore used.

For each hero: ban presence = games banned / games; win rate = team-wins when picked /
team-picks, shrunk toward 0.5 (m=20 as in D4). Then:
 - Pearson/Spearman ban~win with hero-bootstrap CI
 - split-half reliability of the win-rate vector (is there even a 'win consensus'?)
 - ban~win partial controlling pick popularity
 - ban~official peak_win_rate / peak_ban_rate / peak_pick_rate
 - top-10-ban heroes' mean win rate vs rest (bootstrap CI)
 - as-of: win rate from first half of games -> ban presence in second half
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import d10_common as C
import d1_common as D1
import d3_common as D3

OUT=C.OUT
SEED=20261123
HERO_LO,HERO_HI=101,650


def hero_stats(games, ban_col_pairs, pick_col_pairs, y_col, min_pick=10):
    """games: DataFrame with ban lists, pick lists, team-win y. 1 row = 1 game."""
    N=len(games)
    ban_cnt={}; pick_cnt={}; win_cnt={}
    for r in games.itertuples(index=False):
        bs=set()
        for col in ban_col_pairs:
            for h in getattr(r,col): bs.add(int(h))
        for h in bs: ban_cnt[h]=ban_cnt.get(h,0)+1
        for col in y_col:  # tuples of (pick_col, team_win_expr) handled outside
            pass
    return N,ban_cnt,pick_cnt,win_cnt


def compute(games_df, ban_cols, pick_side_cols, win_side_cols):
    """ban_cols: list of columns holding ban lists.
    pick_side_cols: [(pick_col, win_col), ...] where win_col is 1/0 team win.
    """
    N=len(games_df)
    ban_cnt={};pick_cnt={};win_cnt={}
    for _,r in games_df.iterrows():
        bs=set()
        for c in ban_cols:
            v=r[c]
            if isinstance(v,(list,np.ndarray,tuple)):
                for h in v: bs.add(int(h))
        for h in bs: ban_cnt[h]=ban_cnt.get(h,0)+1
        for pc,wc in pick_side_cols:
            v=r[pc]
            if isinstance(v,(list,np.ndarray,tuple)):
                w=int(r[wc])
                for h in v:
                    h=int(h);pick_cnt[h]=pick_cnt.get(h,0)+1;win_cnt[h]=win_cnt.get(h,0)+w
    return N,ban_cnt,pick_cnt,win_cnt


def make_vectors(N,ban_cnt,pick_cnt,win_cnt,prior):
    hs=[h for h in range(HERO_LO,HERO_HI+1) if pick_cnt.get(h,0)>=10 or ban_cnt.get(h,0)>=10]
    ban=np.array([ban_cnt.get(h,0)/N for h in hs])
    raw=np.array([win_cnt[h]/pick_cnt[h] if pick_cnt.get(h,0)>0 else np.nan for h in hs])
    shr=np.array([C.beta_shrink(win_cnt.get(h,0),pick_cnt.get(h,0),m=20) if pick_cnt.get(h,0)>0 else np.nan for h in hs])
    pick=np.array([pick_cnt.get(h,0)/(2*N) for h in hs])
    pban=np.array([prior.get(h,np.nan) for h in hs])
    pwin=np.array([prior.get(h,np.nan) for h in hs])
    return np.array(hs),ban,raw,shr,pick,pban,pwin


def reliability(games_df,ban_cols,pick_side_cols,seed=0):
    """Split-half reliability of shrunk win-rate vector. Correct team-win per side."""
    rng=np.random.default_rng(seed)
    idx=rng.permutation(len(games_df));h=len(idx)//2
    vecs=[]
    for part in [idx[:h],idx[h:]]:
        sub=games_df.iloc[part].reset_index(drop=True)
        pc={};wc={}
        for _,r in sub.iterrows():
            y=int(r.y)
            for h_ in r.picks_blue:
                h_=int(h_);pc[h_]=pc.get(h_,0)+1;wc[h_]=wc.get(h_,0)+y
            for h_ in r.picks_red:
                h_=int(h_);pc[h_]=pc.get(h_,0)+1;wc[h_]=wc.get(h_,0)+(1-y)
        hs=[x for x in range(HERO_LO,HERO_HI+1) if pc.get(x,0)>=3]
        shr=np.array([C.beta_shrink(wc.get(x,0),pc[x],m=10) if pc.get(x,0)>0 else np.nan for x in hs])
        vecs.append((np.array(hs),shr))
    common=sorted(set(vecs[0][0])&set(vecs[1][0]))
    a=vecs[0][1][[list(vecs[0][0]).index(x) for x in common]]
    b=vecs[1][1][[list(vecs[1][0]).index(x) for x in common]]
    return C.spearman(a,b),len(common)


def report_block(name,hs,ban,shr,pick,pban,pwin,raw,seed):
    out={}
    for label,y in [("win_shrunk",shr),("win_raw",raw),("pick_pop",pick),
                    ("prior_peak_ban",pban),("prior_peak_win",pwin)]:
        r,ci=C.boot_corr(ban,y,"pearson",B=2000,seed=seed+hash(label)%100)
        rs,cis=C.boot_corr(ban,y,"spearman",B=2000,seed=seed+hash(label)%101)
        out[f"ban_vs_{label}"]=dict(pearson_r=r,ci=list(ci),spearman_r=rs,spearman_ci=list(cis))
        print(f"  [{name}] ban ~ {label:15s} r={r:.3f} CI[{ci[0]:.3f},{ci[1]:.3f}] "
              f"rho={rs:.3f} CI[{cis[0]:.3f},{cis[1]:.3f}]")
    out["partial_ban_win_given_pick"]=dict(r=C.partial_corr(ban,shr,[pick]),
                                            r_given_pick_pop= C.partial_corr(ban,pwin,[pick]) if np.isfinite(pwin).any() else np.nan)
    print(f"  [{name}] partial ban~win | pick = {out['partial_ban_win_given_pick']['r']:.3f}")
    return out


def run():
    # ---- PEAK ----
    pg=D1.load_peak_games(verbose=True)
    pg=pg.reset_index(drop=True)
    # bans via compute (pick lists NOT passed there to avoid double counting);
    # picks/wins built once below with correct team-win (red = 1-y).
    N,bc,pc,wc=compute(pg,["bans_blue","bans_red"],[],[])
    pc={};wc={}
    for _,r in pg.iterrows():
        for h in r.picks_blue:
            h=int(h);pc[h]=pc.get(h,0)+1;wc[h]=wc.get(h,0)+int(r.y)
        for h in r.picks_red:
            h=int(h);pc[h]=pc.get(h,0)+1;wc[h]=wc.get(h,0)+(1-int(r.y))
    prior=D1.load_priors("new")
    prior_ban={h:prior[f"peak_ban"][h] for h in prior["peak_ban"]}
    prior_win={h:prior[f"peak_win"][h] for h in prior["peak_win"]}
    hs,ban,raw,shr,pick,pban,pwin=make_vectors(N,bc,pc,wc,prior_ban)
    # pwin needs separate map (peak_win is gain centered 0)
    pwin=np.array([prior["peak_win"].get(h,np.nan) for h in hs])
    print(f"\n[PEAK] games={N} heroes={len(hs)} ban~win analysis")
    res_peak=report_block("peak",hs,ban,shr,pick,pban,pwin,raw,SEED)
    rel,rn=reliability(pg,["bans_blue","bans_red"],[("picks_blue","y"),("picks_red","y")],seed=SEED)
    print(f"  [peak] win-rate split-half reliability rho={rel:.3f} n_heroes={rn}")
    top10=np.argsort(-ban)[:10]
    rest=np.setdiff1d(np.arange(len(ban)),top10)
    diff=float(np.nanmean(shr[top10])-np.nanmean(shr[rest]))
    rng=np.random.default_rng(SEED+11);bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(ban),len(ban))
        bs.append(np.nanmean(shr[i[np.argsort(-ban[i])[:10]]])-np.nanmean(shr[i]))
    dlo,dhi=np.percentile(bs,[2.5,97.5])
    print(f"  [peak] top10-ban mean shrunk win={np.nanmean(shr[top10]):.4f} vs rest={np.nanmean(shr[rest]):.4f} "
          f"diff={diff:.4f} CI[{dlo:.4f},{dhi:.4f}]")
    # as-of: first half win rate -> second half ban
    cut=len(pg)//2
    def hv(sub):
        n,b,p,w=compute(sub,["bans_blue","bans_red"],[("picks_blue","y"),("picks_red","y")],[])
        w={}
        for _,r in sub.iterrows():
            for h_ in r.picks_blue:w[int(h_)]=w.get(int(h_),0)+int(r.y)
            for h_ in r.picks_red:w[int(h_)]=w.get(int(h_),0)+(1-int(r.y))
        return n,b,p,w
    n1,b1,p1,w1=hv(pg.iloc[:cut]);n2,b2,p2,w2=hv(pg.iloc[cut:])
    common=[h for h in range(HERO_LO,HERO_HI+1) if p1.get(h,0)>=10 and b2.get(h,0)>=10]
    win1=np.array([C.beta_shrink(w1.get(h,0),p1[h],m=20) for h in common])
    ban2=np.array([b2.get(h,0)/n2 for h in common])
    r_as,ci_as=C.boot_corr(win1,ban2,"pearson",B=2000,seed=SEED+12)
    print(f"  [peak] as-of win(H1) -> ban(H2): r={r_as:.3f} CI[{ci_as[0]:.3f},{ci_as[1]:.3f}] n={len(common)}")

    # ---- FRESH labeled ----
    fl=D3.load_fresh_labeled()
    print(f"\n[fresh labeled] rows={len(fl)} games={fl.game_id.nunique()}")
    # bans from fresh by game_key
    f=C.load_fresh()
    banmap={}
    for gk,g in f[f.kind=="ban"].groupby("game_key"):
        banmap[gk]=list(g.hero_id.dropna().astype(int))
    fl=fl.copy()
    fl["bans"]=fl.game_id.str.rsplit("_",n=1).str[0].map(banmap)
    fl=fl[fl.bans.notna()].reset_index(drop=True)
    fl["bl"]=fl.apply(lambda r:[int(h) for h in r.bans],axis=1)
    # side 'blue' -> win; side 'red' -> 1-win
    nf,bf,pf,wf=compute(fl,["bl"],[],[])
    wf={}
    for _,r in fl.iterrows():
        for h_ in r.picks:
            h_=int(h_);pf[h_]=pf.get(h_,0)+1;wf[h_]=wf.get(h_,0)+(int(r.win) if r.side=="blue" else 1-int(r.win))
    hsf,banf,rawf,shrf,pickf,_,_=make_vectors(nf,bf,pf,wf,prior_ban)
    print(f"[FRESH] games={nf} heroes={len(hsf)}")
    res_fresh=report_block("fresh",hsf,banf,shrf,pickf,np.full_like(banf,np.nan),np.full_like(banf,np.nan),rawf,SEED+20)
    # reliability fresh
    rng=np.random.default_rng(SEED+21);idx=rng.permutation(len(fl));hh=len(idx)//2
    vecs=[]
    for part in [idx[:hh],idx[hh:]]:
        sub=fl.iloc[part]
        pcx={};wcx={}
        for _,r in sub.iterrows():
            for h_ in r.picks:
                h_=int(h_);pcx[h_]=pcx.get(h_,0)+1;wcx[h_]=wcx.get(h_,0)+(int(r.win) if r.side=="blue" else 1-int(r.win))
        hh2=[x for x in range(HERO_LO,HERO_HI+1) if pcx.get(x,0)>=3]
        vecs.append((np.array(hh2),np.array([C.beta_shrink(wcx.get(x,0),pcx[x],m=10) for x in hh2])))
    common=sorted(set(vecs[0][0])&set(vecs[1][0]))
    a=vecs[0][1][[list(vecs[0][0]).index(x) for x in common]]
    b=vecs[1][1][[list(vecs[1][0]).index(x) for x in common]]
    relf=float(C.spearman(a,b))
    print(f"  [fresh] win-rate split-half reliability rho={relf:.3f} n={len(common)}")

    out=dict(peak=dict(games=N,**res_peak,win_reliability_rho=rel,win_reliability_n=rn,
                       top10_vs_rest_win_diff=diff,top10_vs_rest_ci=[dlo,dhi],
                       asof_win_to_ban=dict(r=r_as,ci=list(ci_as),n=len(common))),
             fresh=dict(games=nf,**res_fresh,win_reliability_rho=relf,win_reliability_n=len(common)),
             caveat="peak & fresh overlap (~2976 fresh games join peak); not fully independent")
    path=os.path.join(OUT,"findings","D10_task5_ban_vs_win.json")
    C.write_json(out,path)
    return out


if __name__=="__main__":
    run()
