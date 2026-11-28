# -*- coding: utf-8 -*-
r"""D11 placebo / mechanism tests. READ-ONLY sources; writes findings/D11_placebo.json.

Core question: is the 0.6575 'strength' AUC player strength, or the camp-sign x
win-biased-scraping artifact?  target_won == (acntCamp==winCamp), and skill =
masterScore*sign(acntCamp), so on target_won=1 games sign(acntCamp)==y exactly.
"""
from __future__ import annotations
import os, json, math
import numpy as np
import pandas as pd
from d11_main import load_games, wauc, auc_ci, auc_row, wilson, BASE, rng, CUT
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "dapan_bp" / "findings" / "D11_placebo.json"


def auc_quick(y, s, w=None):
    d = pd.DataFrame(dict(y=np.asarray(y), s=np.asarray(s)))
    m = d.notna().all(axis=1).values
    return wauc(d.y.values[m], d.s.values[m], None if w is None else np.asarray(w)[m])


def main():
    gm, _ = load_games()
    gm = gm.dropna(subset=["skill","y","acntCamp","masterScore"]).copy()
    gm["sign"] = np.where(gm.acntCamp==1, 1.0, -1.0)
    res = {}

    # ---------- 1. placebo features ----------
    placebo = {}
    for seg, dd in [("all",gm),("train",gm[gm.seg=="train"]),("test",gm[gm.seg=="test"])]:
        y = dd.y.values; sign = dd.sign.values; ms = dd.masterScore.values
        rng2 = np.random.default_rng(7)
        feats = {
            "skill_real": ms*sign,
            "sign_only_const": sign,                                   # camp sign, constant magnitude
            "score_unsigned": ms,                                      # pure magnitude, no sign
            "sign_x_uniform": sign*rng2.uniform(1,2,len(dd)),         # sign + random magnitude
            "sign_x_abs_permuted": sign*rng2.permutation(ms),          # sign kept, score magnitude shuffled
            "score_x_camp_permuted": ms*rng2.permutation(sign),        # score kept, camp sign shuffled
        }
        placebo[seg] = {}
        for nm, f in feats.items():
            a = auc_quick(y, f)
            lo, hi = auc_ci(y, f, nboot=1000)
            placebo[seg][nm] = dict(n=len(dd), auc=round(a,4), ci=[round(lo,4),round(hi,4)])
        # flipped sign sanity
        placebo[seg]["sign_flipped"] = dict(n=len(dd), auc=round(auc_quick(y,-sign),4))
        placebo[seg]["tw_rate"] = round(dd.target_won.mean(),4)
        placebo[seg]["camp1_share"] = round((dd.acntCamp==1).mean(),4)
    res["placebo"] = placebo

    # ---------- 2. target_won reweighting (the real gap driver) ----------
    tr = gm[gm.seg=="train"]; te = gm[gm.seg=="test"]
    p_te = te.target_won.mean(); p_tr = tr.target_won.mean()
    rw = {}
    for seg_name, dd, p_target in [("train->test_p", tr, p_te), ("test->train_p", te, p_tr),
                                   ("train->0.5", tr, 0.5), ("test->0.5", te, 0.5)]:
        p_here = dd.target_won.mean()
        w = np.where(dd.target_won.values==1, p_target/p_here, (1-p_target)/(1-p_here))
        a = wauc(dd.y.values, dd.skill.values, w)
        lo, hi = auc_ci(dd.y.values, dd.skill.values, w, nboot=2000)
        rw[seg_name] = dict(n=len(dd), from_p=round(p_here,4), to_p=round(p_target,4),
                            auc=round(a,4), ci=[round(lo,4),round(hi,4)],
                            ess=round(float(w.sum()**2/(w**2).sum()),1))
    # resample train to a grid of target_won rates (weights, same games)
    grid = []
    for p in [0.5,0.55,0.574,0.6,0.65,0.7,0.75,p_tr]:
        w = np.where(tr.target_won.values==1, p/p_tr, (1-p)/(1-p_tr))
        grid.append(dict(p=round(p,4), auc=round(wauc(tr.y.values,tr.skill.values,w),4)))
    res["targetwon_reweight"] = dict(reweight=rw, train_auc_vs_tw_rate=grid,
        note="weights preserve each game; only the target_won=1/0 mix changes")

    # ---------- 3. conditional AUC table (both segments, all combinations) ----------
    cond = {}
    for seg, dd in [("train",tr),("test",te)]:
        for tv in [1,0]:
            for camp in [1,2]:
                s = dd[(dd.target_won==tv)&(dd.acntCamp==camp)]
                if len(s)>=10:
                    cond[f"{seg}_tw{tv}_camp{camp}"] = dict(n=len(s),
                        y_rate=round(s.y.mean(),4), auc=round(auc_quick(s.y,s.skill),4))
    res["conditional"] = cond

    # ---------- 4. change point in target_won rate ----------
    daily = gm.groupby("date").agg(n=("target_won","size"), wins=("target_won","sum"))
    daily["rate"] = daily.wins/daily.n
    # scan single split; require >=30 games each side
    best = None
    dates = daily.index.tolist()
    for i in range(1,len(dates)-1):
        a = daily.iloc[:i]; b = daily.iloc[i:]
        if a.n.sum()<30 or b.n.sum()<30: continue
        pa, pb = a.wins.sum()/a.n.sum(), b.wins.sum()/b.n.sum()
        se = math.sqrt(pa*(1-pa)/a.n.sum()+pb*(1-pb)/b.n.sum())
        z = (pa-pb)/se if se>0 else 0
        if best is None or abs(z)>abs(best[2]):
            best = (dates[i], round(pa,4), z, int(a.n.sum()), int(b.n.sum()), round(pb,4))
    res["changepoint"] = dict(best_split=best,
        daily=[dict(date=d, n=int(r.n), wins=int(r.wins), rate=round(r.rate,4))
               for d,r in daily.iterrows()])

    # ---------- 5. fresh table target_won by date (independent confirmation) ----------
    p = pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
    fg = p.groupby(["game_key","date"]).agg(tw=("target_won","first")).reset_index()
    fg["seg"] = np.where(fg.date<CUT,"train","test")
    freshd = fg.groupby("date").agg(n=("tw","size"), wins=("tw","sum"))
    freshd["rate"] = freshd.wins/freshd.n
    res["fresh_tw"] = dict(overall=dict(n=len(fg), rate=round(fg.tw.mean(),4)),
        by_seg={s:dict(n=int(z.tw.size), rate=round(z.tw.mean(),4)) for s,z in fg.groupby("seg")},
        daily=[dict(date=d,n=int(r.n),rate=round(r.rate,4)) for d,r in freshd.iterrows()])

    # ---------- 6. key algebra identity check ----------
    # on tw=1 games: sign(acntCamp) == sign(winCamp)==y ; on tw=0: sign(acntCamp)==-y
    # sign is +/-1, y is 0/1 -> compare acntCamp==1 with y==1
    ident_same = int(((gm.target_won==1)&((gm.acntCamp==1)==(gm.y==1))).sum())
    ident_opp  = int(((gm.target_won==0)&((gm.acntCamp==1)!=(gm.y==1))).sum())
    n1 = int((gm.target_won==1).sum()); n0 = int((gm.target_won==0).sum())
    # row-level verification of the ledger identity
    raw = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
    ac = pd.to_numeric(raw.acntCamp, errors="coerce")
    wc = pd.to_numeric(raw.winCamp, errors="coerce")
    tw = pd.to_numeric(raw.target_won, errors="coerce")
    m = ac.notna()&wc.notna()&tw.notna()
    row_ok = int((tw[m] == (ac[m]==wc[m]).astype(float)).sum())
    res["identity_check"] = dict(
        tw1_games=n1, tw1_camp_equals_winner=ident_same, tw1_accuracy=round(ident_same/n1,6),
        tw0_games=n0, tw0_camp_differs_winner=ident_opp, tw0_accuracy=round(ident_opp/n0,6),
        row_level_n=int(m.sum()), row_level_identity_holds=row_ok,
        row_level_accuracy=round(row_ok/m.sum(),6),
        note="(acntCamp==1)==(winCamp==1) exactly on target_won=1 games; inverted on target_won=0. "
             "So sign(acntCamp) reconstructs y from the outcome-dependent capture flag.")

    with open(OUT,"w",encoding="utf-8") as f:
        json.dump(res,f,ensure_ascii=False,indent=2,default=str)
    assert os.path.getsize(OUT)>1000
    print("PLACEBO by segment:")
    for seg,v in placebo.items():
        print(" ",seg,"tw_rate",v["tw_rate"],"camp1",v["camp1_share"])
        for nm,x in v.items():
            if nm in ("tw_rate","camp1_share"): continue
            ci = x.get("ci", [float("nan"),float("nan")])
            print(f"    {nm:24s} auc={x['auc']:.4f} [{ci[0]:.4f},{ci[1]:.4f}]")
    print("\nRW:", rw)
    print("train auc vs tw rate:", grid)
    print("\nconditional:", cond)
    print("\nchangepoint:", best)
    print("\nidentity:", res["identity_check"])
    print("fresh:", res["fresh_tw"]["overall"], res["fresh_tw"]["by_seg"])
    print("written", OUT, os.path.getsize(OUT))

if __name__=="__main__":
    main()
