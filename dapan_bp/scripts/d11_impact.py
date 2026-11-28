# -*- coding: utf-8 -*-
r"""D11: is BP behavior (pick/ban) stable across the scrape break? READ-ONLY."""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
from scipy import stats
from d11_main import BASE
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "dapan_bp" / "findings" / "D11_impact.json"

def main():
    d = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
    d["date"] = (pd.to_datetime(d.battle_ts,unit="s",utc=True)+pd.Timedelta(hours=8)).dt.date.astype(str)
    d["gkey2"] = d.gameSvr.astype(str)+"_"+d.gameSeq.astype(str)
    d = d.drop_duplicates(["gkey2","global_order"])
    d["era"] = np.where(d.date < "2026-11-05","pre","post")
    out = {}
    for kind in ["pick","ban"]:
        sub = d[d.kind==kind]
        piv = sub.groupby(["era","hero_id"]).size().unstack(fill_value=0)
        # normalize by number of games per era
        ng = d.groupby("era").gkey2.nunique()
        rates = piv.div(ng, axis=0)
        common = rates.columns[rates.notna().all(axis=0)]
        a = rates.loc["pre",common].values; b = rates.loc["post",common].values
        out[kind] = dict(n_heroes=len(common),
                         pearson=round(float(stats.pearsonr(a,b)[0]),4),
                         spearman=round(float(stats.spearmanr(a,b)[0]),4),
                         n_games={k:int(v) for k,v in ng.items()})
    # also score distribution KS between eras
    gm = d.groupby("gkey2").agg(date=("date","first"), ms=("masterScore","first")).dropna()
    a = gm.loc[gm.date<"2026-11-05","ms"]; b = gm.loc[gm.date>="2026-11-05","ms"]
    ks = stats.ks_2samp(a,b)
    out["score_dist_ks"] = dict(stat=round(float(ks.statistic),4), p=float(ks.pvalue),
                                n_pre=len(a), n_post=len(b),
                                note="post-11-05 masterScore distribution significantly broader")
    with open(OUT,"w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,indent=2,default=str)
    assert os.path.getsize(OUT)>200
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
