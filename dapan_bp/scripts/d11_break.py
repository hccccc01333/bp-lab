# -*- coding: utf-8 -*-
r"""D11: 11-05 scrape-regime break, same-account test, AUC across break. READ-ONLY."""
from __future__ import annotations
import os, json, math
import numpy as np
import pandas as pd
from d11_main import load_games, wauc, auc_ci, auc_row, wilson, BASE
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "dapan_bp" / "findings" / "D11_break.json"
BRK = "2026-11-05"


def main():
    gm, _ = load_games()
    gm = gm.dropna(subset=["skill","y"]).copy()
    gm["era"] = np.where(gm.date < BRK, "pre1105", "post1105")
    res = {}

    # AUC pre/post actual break and at D7's 11-01 cut
    auc = {}
    for nm, dd in [("pre1105",gm[gm.era=="pre1105"]),("post1105",gm[gm.era=="post1105"]),
                   ("train1101",gm[gm.seg=="train"]),("test1101",gm[gm.seg=="test"])]:
        auc[nm] = auc_row(dd, label=nm)
    res["auc_by_era"] = auc

    # target_won bias decomposition
    twdec = {}
    for nm, dd in [("pre1105",gm[gm.era=="pre1105"]),("post1105",gm[gm.era=="post1105"]),
                   ("all",gm)]:
        tw = dd.target_won.dropna()
        twdec[nm] = dict(n=int(len(dd)), tw_n=int(len(tw)), wins=int(tw.sum()),
                         rate=round(float(tw.mean()),4),
                         ci=[round(x,4) for x in wilson(int(tw.sum()),int(len(tw)))],
                         camp1_win=round(dd.y.mean(),4),
                         score_mean=round(dd.masterScore.mean(),1),
                         score_sd=round(dd.masterScore.std(),1),
                         n_user=int(dd.source_user_id.nunique()))
    res["tw_by_era"] = twdec
    pre, post = gm[gm.era=="pre1105"], gm[gm.era=="post1105"]
    share_pre = len(pre)/len(gm)
    winshare_pre = pre.target_won.sum()/gm.target_won.sum()
    res["bias_decomposition"] = dict(
        pre_share_of_games=round(share_pre,4),
        pre_share_of_wins=round(winshare_pre,4),
        excess=round(winshare_pre-share_pre,4),
        note="early era is 40.5% of games but ~49% of all scraped wins")

    # same-account跨break test: accounts with >=3 games on each side
    u = gm.dropna(subset=["target_won"]).groupby(["source_user_id","era"]).agg(
        n=("target_won","size"), wins=("target_won","sum"))
    piv = u.unstack("era")
    sac = {}
    for k in [1,2,3]:
        both = piv[(piv[("n","pre1105")]>=k)&(piv[("n","post1105")]>=k)]
        if not len(both):
            sac[f"ge{k}"] = dict(n_accounts=0); continue
        rp = both[("wins","pre1105")]/both[("n","pre1105")]
        rq = both[("wins","post1105")]/both[("n","post1105")]
        diff = (rp-rq)
        pos = int((diff>0).sum()); neg = int((diff<0).sum())
        from scipy import stats as _st
        pv = float(_st.binomtest(max(pos,neg), pos+neg, 0.5).pvalue) if pos+neg else float("nan")
        sac[f"ge{k}"] = dict(n_accounts=int(len(both)), pre_rate=round(float(rp.mean()),4),
            post_rate=round(float(rq.mean()),4), mean_diff=round(float(diff.mean()),4),
            n_pre_higher=pos, n_post_higher=neg, sign_test_p=round(pv,6))
    res["same_account_cross_break"] = sac

    # duplicates by era
    res["dup_by_era"] = {nm: dict(n=int(dd.dup.sum()), rate=round(float(dd.dup.mean()),4),
                                  games=len(dd)) for nm,dd in
                         [("pre1105",pre),("post1105",post)]}

    with open(OUT,"w",encoding="utf-8") as f:
        json.dump(res,f,ensure_ascii=False,indent=2,default=str)
    assert os.path.getsize(OUT)>500
    print("AUC by era:")
    for k,v in auc.items(): print(" ",k,v)
    print("TW by era:", json.dumps(twdec,ensure_ascii=False))
    print("bias decomp:", res["bias_decomposition"])
    print("same-account:", res.get("same_account_cross_break"))
    print("dup by era:", res["dup_by_era"])
    print("written", OUT, os.path.getsize(OUT))

if __name__=="__main__":
    main()
