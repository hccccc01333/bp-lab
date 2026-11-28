# -*- coding: utf-8 -*-
"""D10 Task 3: new/exit ban heroes (count-matched dense windows) + KPL sync.

CRITICAL data caveat discovered: fresh/peak daily game counts ramp up from 1-30 games/day
(10-18..10-28) to 100-707 games/day (10-29 onward). A naive first-10-vs-last-10 comparison
is CONFOUNDED by collection density (H1=156 vs H2=1654 games), so 'new entrants' would be
a coverage artifact. We therefore use two DENSE windows of comparable size:
  A = 2026-10-29..11-02  (916 games)   B = 2026-11-15..11-19 (1155 games)
and additionally rarefy both to the smaller count via bootstrap (exact count matching).
Also report the naive comparison with the caveat, and cross-check on peak.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import d10_common as C

OUT = C.OUT
SEED = 20261123
KNOWN = {509:"盾山",585:"元流之子(辅助)",521:"海月",525:"鲁班大师",140:"关羽",519:"敖隐",
         517:"大司命",157:"不知火舞",503:"狂铁",523:"西施"}


def game_bans(df):
    d = {}
    for gk, g in df[df.kind == "ban"].groupby("game_key"):
        d[gk] = list(g.hero_id.dropna().astype(int))
    return d


def share_vector(gb, keys, universe):
    cnt = np.zeros(len(universe)); total = 0
    uidx = {h:i for i,h in enumerate(universe)}
    for k in keys:
        for h in gb.get(k, []):
            total += 1
            if h in uidx: cnt[uidx[h]] += 1
    return cnt/total if total else cnt, total


def delta_bootstrap(gb, k1, k2, universe, B=1000, seed=0, rarefy=False):
    p1, n1 = share_vector(gb, k1, universe)
    p2, n2 = share_vector(gb, k2, universe)
    rng = np.random.default_rng(seed)
    k1a = np.array(k1, dtype=object); k2a = np.array(k2, dtype=object)
    nmin = min(len(k1a), len(k2a))
    ds = np.empty((B, len(universe)))
    for b in range(B):
        if rarefy:
            s1 = rng.choice(k1a, nmin, replace=False)
            s2 = rng.choice(k2a, nmin, replace=False)
        else:
            s1 = rng.choice(k1a, len(k1a), replace=True)
            s2 = rng.choice(k2a, len(k2a), replace=True)
        a, _ = share_vector(gb, s1, universe)
        c, _ = share_vector(gb, s2, universe)
        ds[b] = c - a
    lo, hi = np.percentile(ds, [2.5, 97.5], axis=0)
    return p1, p2, p2-p1, lo, hi, n1, n2


def make_tab(universe, p1, p2, dlt, lo, hi, n1, n2):
    t = pd.DataFrame(dict(hero=universe, name=[KNOWN.get(h,"") for h in universe],
                          p_A=p1, p_B=p2, delta=dlt, lo=lo, hi=hi,
                          nban_A=[int(p1[i]*n1) for i in range(len(universe))],
                          nban_B=[int(p2[i]*n2) for i in range(len(universe))]))
    t["sig"] = (t.lo > 0) | (t.hi < 0)
    return t


def kpl_ban_rate(k, start, end):
    sub = k[(k.date >= start) & (k.date <= end)]
    cnt = {}; N = 0
    for col in ["bans_blue", "bans_red"]:
        for x in sub[col]:
            if isinstance(x, (list, np.ndarray)):
                N += len(x)
                for h in x:
                    h = int(h); cnt[h] = cnt.get(h,0)+1
    return cnt, N, len(sub)


def window_keys(date_of, lo, hi):
    return [k for k,d in date_of.items() if lo <= d <= hi]


def run():
    f = C.load_fresh()
    dof = f.drop_duplicates("game_key").set_index("game_key").date.to_dict()
    gb = game_bans(f)
    universe = sorted(set(h for bans in gb.values() for h in bans))

    # ---- primary: count-matched dense windows ----
    A_lo, A_hi = "2026-10-29", "2026-11-02"
    B_lo, B_hi = "2026-11-15", "2026-11-19"
    kA = window_keys(dof, A_lo, A_hi); kB = window_keys(dof, B_lo, B_hi)
    print(f"[primary dense] A {A_lo}..{A_hi}: {len(kA)} games; B {B_lo}..{B_hi}: {len(kB)} games")
    p1,p2,dlt,lo,hi,n1,n2 = delta_bootstrap(gb,kA,kB,universe,B=1500,seed=SEED,rarefy=True)
    tab = make_tab(universe,p1,p2,dlt,lo,hi,n1,n2)
    up = tab[tab.sig].sort_values("delta",ascending=False)
    print(f"[dense significant] n={len(up)}/{len(tab)}")
    print(up.head(15)[["hero","name","p_A","p_B","delta","lo","hi"]].to_string(index=False))
    top_up = tab.nlargest(10,"delta")[["hero","name","p_A","p_B","delta","lo","hi","sig"]].to_dict("records")
    top_dn = tab.nsmallest(10,"delta")[["hero","name","p_A","p_B","delta","lo","hi","sig"]].to_dict("records")

    # ---- secondary: naive first/last 10 days (caveat) ----
    dates = sorted(set(dof.values()))
    k1n = window_keys(dof, dates[0], dates[9])
    k2n = window_keys(dof, dates[-10], dates[-1])
    a1,a2,ad,alo,ahi,an1,an2 = delta_bootstrap(gb,k1n,k2n,universe,B=800,seed=SEED+1)
    naive = make_tab(universe,a1,a2,ad,alo,ahi,an1,an2)
    print(f"[naive first10/last10] games {len(k1n)} vs {len(k2n)}; "
          f"naive entrants(<0.0002 -> >0.002)={len(naive[(naive.p_A<0.0002)&(naive.p_B>0.002)])} "
          f"(dense entrants={len(tab[(tab.p_A<0.0002)&(tab.p_B>0.002)])})")

    # ---- peak cross-check on same dense calendar windows (peak ends 11-10) ----
    q = C.load_peak_dedup()
    pq = game_bans(q)
    doq = q.drop_duplicates("game_key").set_index("game_key").date.to_dict()
    pqa = window_keys(doq, "2026-10-29", "2026-11-02")
    pqb = window_keys(doq, "2026-11-07", "2026-11-10")  # peak's own late dense window
    print(f"[peak dense] A={len(pqa)} B={len(pqb)}")
    pp1,pp2,pdelta,plo,phi,pn1,pn2 = delta_bootstrap(pq,pqa,pqb,universe,B=1000,seed=SEED+2,rarefy=True)
    pt = make_tab(universe,pp1,pp2,pdelta,plo,phi,pn1,pn2)
    dm = tab[["hero","delta"]].merge(pt[["hero","delta"]],on="hero",suffixes=("_fresh","_peak"))
    r_d,ci_d = C.boot_corr(dm.delta_fresh,dm.delta_peak,"pearson",B=2000,seed=SEED+3)
    print(f"[cross-check] fresh dense delta vs peak dense delta r={r_d:.3f} CI[{ci_d[0]:.3f},{ci_d[1]:.3f}] n={len(dm)}")

    # ---- KPL comparison ----
    k = C.load_kpl()
    h1c,h1N,h1G = kpl_ban_rate(k,"2026-01-01","2026-06-30")
    h2c,h2N,h2G = kpl_ban_rate(k,"2026-07-01","2026-10-27")
    ovc,ovN,ovG = kpl_ban_rate(k,"2026-10-18","2026-10-27")
    print(f"[KPL] 2026H1 {h1G}g/{h1N}b; 2026H2 {h2G}g/{h2N}b; overlap {ovG}g/{ovN}b")
    focus = sorted(set(C.CLUSTER)|set([x["hero"] for x in top_up[:8]])|set([x["hero"] for x in top_dn[:8]]))
    def rate(c,N,h): return c.get(h,0)/N if N else np.nan
    rows=[]
    for h in focus:
        i = universe.index(h) if h in universe else None
        rows.append(dict(hero=h,name=KNOWN.get(h,""),
                         kpl_2026H1=rate(h1c,h1N,h),kpl_2026H2=rate(h2c,h2N,h),kpl_overlap=rate(ovc,ovN,h),
                         fresh_A=float(p1[i]) if i is not None else np.nan,
                         fresh_B=float(p2[i]) if i is not None else np.nan,
                         fresh_delta=float(dlt[i]) if i is not None else np.nan))
    kdf = pd.DataFrame(rows)
    print("\n[KPL vs fresh focus]")
    print(kdf.to_string(index=False))
    kd = kdf.dropna(subset=["fresh_delta"])
    kdelta = {}
    if len(kd)>=5:
        rk,cik = C.boot_corr(kd.kpl_2026H2-kd.kpl_2026H1,kd.fresh_delta,"pearson",B=2000,seed=SEED+4)
        print(f"[KPL delta vs fresh delta] r={rk:.3f} CI[{cik[0]:.3f},{cik[1]:.3f}] n={len(kd)}")
        kdelta=dict(r=rk,ci=list(cik),n=len(kd))

    entrants = tab[(tab.p_A<0.0002)&(tab.p_B>0.002)].to_dict("records")
    exits = tab[(tab.p_A>0.002)&(tab.p_B<0.0002)].to_dict("records")
    print(f"[dense new entrants] {len(entrants)}; [exits] {len(exits)}")

    out=dict(
        caveat="daily game count ramps 1-30/day before 10-29 to 100-707/day after; naive first/last confounded",
        primary_windows=dict(A=f"{A_lo}..{A_hi}",B=f"{B_lo}..{B_hi}",n_games=[len(kA),len(kB)],
                             n_bans=[n1,n2],rarefied_to=min(len(kA),len(kB))),
        n_heroes=len(tab),n_significant=int(tab.sig.sum()),
        top_up=top_up,top_down=top_dn,new_entrants=entrants,exits=exits,
        naive_comparison=dict(n_games=[len(k1n),len(k2n)],
                              n_entrants=int(len(naive[(naive.p_A<0.0002)&(naive.p_B>0.002)]))),
        peak_crosscheck=dict(r=r_d,ci=list(ci_d),n=len(dm)),
        kpl_summary=dict(games=dict(y2026H1=h1G,y2026H2=h2G,overlap=ovG),
                         bans=dict(y2026H1=h1N,y2026H2=h2N,overlap=ovN)),
        focus_table=kdf.to_dict("records"),kpl_delta_vs_fresh_delta=kdelta)
    path=os.path.join(OUT,"findings","D10_task3_new_exit.json")
    C.write_json(out,path)
    return out


if __name__=="__main__":
    run()
