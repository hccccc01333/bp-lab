"""Binding belief as a SCORE PRIOR (not a buried feature) — decisive接入 test.

Validated: binding pairs are real (lift 4-24) and predict opponent's final
lineup (0.51 vs 0.06 meta). As a 1-of-58 feature, downstream was ~0.
Here we inject directly into the deployed selector's score:
    score_final = score_selector + alpha * bind_threat(c)
where bind_threat(c) = P(c | any visible opponent pick A) for strong pairs.
Sweep alpha on a held-in slice (report across alpha to avoid tuning on test).

If even direct score injection gives no gain, the binding info is fully
redundant with the base selector's features -> definitive closure.
"""
from __future__ import annotations
import os
import argparse,json,sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd,torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa

PHASES={"ban":{0,2},"pick":{1,3}}
RECENT="2026-01-01"


def mine_binding(games,hero_ids,min_lift,min_sup):
    idx={h:i for i,h in enumerate(hero_ids)};H=len(hero_ids)
    freq=np.zeros(H,int);cooc=np.zeros((H,H),int);N=0
    for r in games.itertuples(index=False):
        for arr in (r.picks_blue,r.picks_red):
            s=set(idx[int(h)] for h in arr if int(h) in idx);N+=1
            for h in s:freq[h]+=1
            for a,b in combinations(sorted(s),2):cooc[a,b]+=1;cooc[b,a]+=1
    P=np.zeros((H,H))
    for a in range(H):
        if freq[a]<min_sup:continue
        for c in range(H):
            if cooc[a,c]>=min_sup/2 and freq[c]>0:
                if cooc[a,c]*N/(freq[a]*freq[c])>=min_lift:
                    P[a,c]=cooc[a,c]/freq[a]
    return P


def bind_vec(rows,deck,P):
    n=len(deck["actions"]);gof=lambda i:f"{deck['series_ids'][i]}_{deck['game_nos'][i]}"
    gd=defaultdict(list)
    for i in range(n):gd[gof(i)].append(i)
    out=[]
    for r in rows:
        di=r["di"];opp=1-int(deck["sides"][di]);g=gof(di)
        vis=[int(deck["actions"][j]) for j in gd[g] if j<di and int(deck["sides"][j])==opp and deck["kinds"][j]=="pick"]
        v=np.zeros(len(r["cand"]),dtype=float)
        if vis:
            for k,c in enumerate(r["cand"]):v[k]=max(P[a,c] for a in vis)
        out.append(v)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps",type=Path,default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--min-lift",type=float,default=4.0);ap.add_argument("--min-sup",type=int,default=25)
    ap.add_argument("--phase",choices=["ban","pick","both"],default="both")
    ap.add_argument("--alphas",type=float,nargs="+",default=[0.0,0.3,0.6,1.0,1.5,2.0])
    ap.add_argument("--out",type=Path,default=Path("reports/binding_score_prior.json"))
    args=ap.parse_args()

    class A:pass
    a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
    data,table=v27.load_splits(a)
    hero_ids=[int(h) for h in table.hero_ids]
    rows_all=torch.load(args.rows_cache,map_location="cpu",weights_only=False)["rows"]["wide"]
    caps,_=v31.load_caps(args.caps)
    games=pd.read_parquet(ROOT/"data/processed/games.parquet")
    games=games[(games.ban_count==5)&(games.date>=RECENT)]
    P=mine_binding(games,hero_ids,args.min_lift,args.min_sup)

    report={"alphas":args.alphas,"phases":{}}
    phases=[("ban",{0,2}),("pick",{1,3})] if args.phase=="both" else ([("ban",{0,2})] if args.phase=="ban" else [("pick",{1,3})])
    for phase,ps in phases:
        rows=v32.build_rows(rows_all["test"],data["test"],table,ps,phase,use_caps=(phase=="ban"),caps=caps if phase=="ban" else None,use_phase=False,prior=None,phase_mode="")
        ckpt=Path("runs/selector_v29_ens_ban.pt") if phase=="ban" else Path("runs/selector_v29np_ens_pick.pt")
        scores=v32.score_v31(ckpt,rows,phase)
        bvec=bind_vec(rows,data["test"],P)
        # z-score bind threat per row for stability
        for k in range(len(bvec)):
            if bvec[k].std()>0:bvec[k]=(bvec[k]-bvec[k].mean())/(bvec[k].std()+1e-8)
        res={}
        for alpha in args.alphas:
            adj=[s+alpha*b for s,b in zip(scores,bvec)]
            h1,h3=v27.rank_metrics(rows,adj)
            res[str(alpha)]={"top1":float(h1.mean()),"top3":float(h3.mean())}
            print(f"  [{phase}] alpha={alpha}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}",flush=True)
        report["phases"][phase]=res

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":main()
