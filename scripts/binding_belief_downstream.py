"""Binding belief -> BP decision. THE decisive test (serves BP).

Validated: strong binding pairs (lift>=4) mined from 2026 data are real, and
seeing A predicts partner B in opponent's final lineup (0.51 vs meta 0.06).

Now: does this binding belief improve MY ban/pick decisions?

Feature: at my decision, for each candidate c, compute
  bind_threat(c) = max over opponent's visible picks A of P(c | A)  [binding lift]
i.e. how strongly c is a binding partner of something the opponent has shown.
  - For a BAN candidate: high bind_threat = banning c dismantles their combo.
  - For a PICK candidate: high bind_threat = stepping on their combo.

Append as ONE feature to the selector; A/B control vs +bind, same arch/loss/seeds.
No leakage: uses only visible prefix picks.
"""
from __future__ import annotations
import os
import argparse,copy,json,sys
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
            s=set(idx[int(h)] for h in arr if int(h) in idx)
            N+=1
            for h in s:freq[h]+=1
            for a,b in combinations(sorted(s),2):cooc[a,b]+=1;cooc[b,a]+=1
    # P(c|A) = cooc[A,c]/freq[A], but suppress low-lift noise
    P=np.zeros((H,H))
    for a in range(H):
        if freq[a]<min_sup:continue
        for c in range(H):
            if cooc[a,c]>=min_sup/2 and freq[c]>0:
                lift=cooc[a,c]*N/(freq[a]*freq[c])
                if lift>=min_lift:
                    P[a,c]=cooc[a,c]/freq[a]
    return P


def bind_threat_for_rows(rows,deck,P):
    n=len(deck["actions"])
    gof=lambda i:f"{deck['series_ids'][i]}_{deck['game_nos'][i]}"
    gd=defaultdict(list)
    for i in range(n):gd[gof(i)].append(i)
    out=[]
    for r in rows:
        di=r["di"];side=int(deck["sides"][di]);opp=1-side;g=gof(di)
        vis=[int(deck["actions"][j]) for j in gd[g] if j<i and int(deck["sides"][j])==opp and deck["kinds"][j]=="pick"]
        # for each candidate, max binding prob to any visible opponent pick
        extra=np.zeros(len(r["cand"]),dtype=np.float32)
        for j,c in enumerate(r["cand"]):
            if vis:
                extra[j]=max(P[a,c] for a in vis)
        out.append({**r,"x":torch.cat([r["x"],torch.tensor(extra).unsqueeze(1)],dim=1)})
    return out


def fit(model,tr,va,args):
    x,y,pad=v27.pack(tr);vx,vy,vpad=v27.pack(va)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.wd)
    best=(float('inf'),None);stale=0
    for ep in range(args.epochs):
        model.train();opt.zero_grad()
        loss=v27.listwise_loss(model(x,pad),y,pad,args.label_smooth)
        loss.backward();opt.step()
        if ep%5==0:
            model.eval()
            with torch.no_grad():vl=float(v27.listwise_loss(model(vx,vpad),vy,vpad,args.label_smooth))
            if vl<best[0]:best,stale=(vl,copy.deepcopy(model.state_dict())),0
            else:
                stale+=5
                if stale>=50:break
    if best[1]:model.load_state_dict(best[1])
    model.eval();return model


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps",type=Path,default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--min-lift",type=float,default=4.0)
    ap.add_argument("--min-sup",type=int,default=25)
    ap.add_argument("--epochs",type=int,default=160)
    ap.add_argument("--lr",type=float,default=1e-3);ap.add_argument("--wd",type=float,default=1e-3)
    ap.add_argument("--label-smooth",type=float,default=0.0)
    ap.add_argument("--seeds",type=int,nargs="+",default=[42,43,44,45])
    ap.add_argument("--phase",choices=["ban","pick","both"],default="both")
    ap.add_argument("--out",type=Path,default=Path("reports/binding_belief_downstream.json"))
    args=ap.parse_args()
    torch.set_num_threads(4)

    class A:pass
    a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
    data,table=v27.load_splits(a)
    hero_ids=[int(h) for h in table.hero_ids]
    rows_all=torch.load(args.rows_cache,map_location="cpu",weights_only=False)["rows"]["wide"]
    caps,_=v31.load_caps(args.caps)
    games=pd.read_parquet(ROOT/"data/processed/games.parquet")
    games=games[(games.ban_count==5)&(games.date>=RECENT)]
    P=mine_binding(games,hero_ids,args.min_lift,args.min_sup)
    print(f"[binding] P matrix nonzero: {(P>0).sum()} entries",flush=True)

    report={"seeds":args.seeds,"min_lift":args.min_lift,"phases":{}}
    phases=[("ban",{0,2}),("pick",{1,3})] if args.phase=="both" else ([("ban",{0,2})] if args.phase=="ban" else [("pick",{1,3})])
    for phase,ps in phases:
        base={k:v32.build_rows(rows_all[k],data[k],table,ps,phase,use_caps=(phase=="ban"),caps=caps if phase=="ban" else None,use_phase=False,prior=None,phase_mode="") for k in ("train","val","test")}
        plus={k:bind_threat_for_rows(base[k],data[k],P) for k in ("train","val","test")}
        arch="attn" if phase=="ban" else "mlp"
        arms={}
        for arm,rows in (("control",base),("plus_bind",plus)):
            allsc=[];perseed=[]
            for sd in args.seeds:
                torch.manual_seed(sd*100+v27.PHASE_SEED_OFFSET[phase]);np.random.seed(sd)
                m=v27.SetAttentionRanker(rows["train"][0]["x"].shape[1]) if arch=="attn" else v27.MaskedMLP(rows["train"][0]["x"].shape[1])
                m=fit(m,rows["train"],rows["val"],args)
                sc=v27.score_rows("torch",m,rows["test"]);allsc.append(sc)
                h1,h3=v27.rank_metrics(rows["test"],sc)
                perseed.append({"seed":sd,"top1":float(h1.mean()),"top3":float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}",flush=True)
            ens=[np.mean([s[i] for s in allsc],axis=0) for i in range(len(rows["test"]))]
            e1,e3=v27.rank_metrics(rows["test"],ens)
            arms[arm]={"per_seed":perseed,"ens_top1":float(e1.mean()),"ens_top3":float(e3.mean()),"h3":e3.tolist()}
        delta=v27.paired_delta(np.array(arms["control"]["h3"]),np.array(arms["plus_bind"]["h3"]))
        report["phases"][phase]={"arms":{k:{kk:vv for kk,vv in v.items() if kk!="h3"} for k,v in arms.items()},"paired_vs_control":delta}
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | +bind t3 {arms['plus_bind']['ens_top3']:.4f} | d {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]",flush=True)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":main()
