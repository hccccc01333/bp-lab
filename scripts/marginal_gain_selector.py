"""赛事 marginal win-rate gain -> selector feature. The 'serves BP' test.

Finding: 91m 赛事 (tournament) bracket per-hero win_rate, date-aligned, predicts
KPL game outcomes with AUC 0.64 (1 pick) -> 0.82 (5 picks) — a strong, clean,
leak-free lineup-value signal (user's idea validated).

Other brackets (巅峰千强/1350+/全分段/顶端排位) are all ~0.50 (solo queue, domain mismatch).

Question: does this signal improve the SELECTOR (predicting the coach's pick)?
Add per-candidate marginal win-rate gain as a feature:
  gain(c) = win_rate(c, game_date, 赛事) - 0.5
  plus: lineup_value_after(c) = current lineup gain + gain(c)  (my team's projected value)

A/B: control vs +marginal_gain, same arch/loss/seeds, series-level paired CI.
"""
from __future__ import annotations
import os
import argparse, copy, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa
from series_level_ci import paired_cluster_delta  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def build_gain_lookup(daily, bracket="赛事"):
    sub = daily[daily.bracket == bracket].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    piv = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="last")
    dd = pd.to_datetime(piv.index).values.astype("datetime64[D]")
    heroes = np.array(piv.columns)
    hcol = {int(h): i for i, h in enumerate(heroes)}
    mat = piv.values
    return dd, hcol, mat


def add_gain(rows, deck, dd, hcol, mat, strict_prior=True):
    out = []
    gdates = pd.to_datetime(deck["date"] if "date" in deck else [None]*len(deck["actions"]))
    # deck may not have date; recompute from games parquet via di->series/game
    for r in rows:
        di = r["di"]
        # get game date from deck (load_splits stores 'dates'? check)
        gd = None
        for key in ("dates", "date"):
            if key in deck:
                gd = deck[key][di]; break
        extra = np.zeros((len(r["cand"]), 2), dtype=np.float32)
        if gd is not None:
            gdn = pd.to_datetime(str(gd)).to_datetime64().astype("datetime64[D]")
            j = np.searchsorted(dd, np.array([gdn]), side="left" if strict_prior else "right")[0] - 1
            if j >= 0:
                for k, c in enumerate(r["cand"]):
                    ci_ = hcol.get(int(c))
                    if ci_ is not None and np.isfinite(mat[j, ci_]):
                        extra[k, 0] = float(mat[j, ci_]) - 0.5  # marginal gain
                        extra[k, 1] = 1.0  # available
        out.append({**r, "x": torch.cat([r["x"], torch.tensor(extra)], dim=1)})
    return out


def fit(model, tr, va, args):
    x,y,pad = v27.pack(tr); vx,vy,vpad = v27.pack(va)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best=(float('inf'),None); stale=0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = v27.listwise_loss(model(x,pad), y, pad, args.label_smooth)
        loss.backward(); opt.step()
        if ep%5==0:
            model.eval()
            with torch.no_grad(): vl=float(v27.listwise_loss(model(vx,vpad),vy,vpad,args.label_smooth))
            if vl<best[0]: best,stale=(vl,copy.deepcopy(model.state_dict())),0
            else:
                stale+=5
                if stale>=50: break
    if best[1]: model.load_state_dict(best[1])
    model.eval(); return model


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps",type=Path,default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--daily",type=Path,default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--epochs",type=int,default=160)
    ap.add_argument("--lr",type=float,default=1e-3);ap.add_argument("--wd",type=float,default=1e-3)
    ap.add_argument("--label-smooth",type=float,default=0.0)
    ap.add_argument("--seeds",type=int,nargs="+",default=[42,43,44,45])
    ap.add_argument("--phase",choices=["ban","pick","both"],default="both")
    ap.add_argument("--out",type=Path,default=Path("reports/marginal_gain_selector.json"))
    args=ap.parse_args()
    torch.set_num_threads(4)

    class A: pass
    a=A(); a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"); a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"); a.ranked_meta=Path("data/processed/camp_ranked_meta.npz"); a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"; a.train_start="2026-08-01"; a.train_end="2026-09-01"; a.val_start="2026-09-01"; a.val_end="2026-10-01"; a.test_start="2026-10-01"; a.test_end="2026-11-01"; a.label_smooth=0.0
    data,table=v27.load_splits(a)
    rows_all=torch.load(args.rows_cache,map_location="cpu",weights_only=False)["rows"]["wide"]
    caps,_=v31.load_caps(args.caps)
    daily=pd.read_parquet(args.daily)
    dd,hcol,mat=build_gain_lookup(daily,"赛事")
    print(f"[gain] 赛事 lookup: {len(dd)} dates, {len(hcol)} heroes",flush=True)

    report={"seeds":args.seeds,"phases":{}}
    phases=[("ban",{0,2}),("pick",{1,3})] if args.phase=="both" else ([("ban",{0,2})] if args.phase=="ban" else [("pick",{1,3})])
    for phase,ps in phases:
        base={k:v32.build_rows(rows_all[k],data[k],table,ps,phase,use_caps=(phase=="ban"),caps=caps if phase=="ban" else None,use_phase=False,prior=None,phase_mode="") for k in ("train","val","test")}
        plus={k:add_gain(base[k],data[k],dd,hcol,mat) for k in ("train","val","test")}
        arch="attn" if phase=="ban" else "mlp"
        ser_test=[str(data["test"]["series_ids"][r["di"]]) for r in base["test"]]
        arms={}
        for arm,rows in (("control",base),("plus_gain",plus)):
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
            arms[arm]={"per_seed":perseed,"ens_top1":float(e1.mean()),"ens_top3":float(e3.mean()),"h3":e3}
        byser_c=defaultdict(list);byser_a=defaultdict(list)
        for s,h in zip(ser_test,arms["control"]["h3"]):byser_c[s].append(h)
        for s,h in zip(ser_test,arms["plus_gain"]["h3"]):byser_a[s].append(h)
        common=sorted(set(byser_c)&set(byser_a))
        delta=paired_cluster_delta([np.array(byser_c[s]) for s in common],[np.array(byser_a[s]) for s in common])
        report["phases"][phase]={"arms":{k:{kk:vv for kk,vv in v.items() if kk!="h3"} for k,v in arms.items()},"paired_series_delta":delta}
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | +gain t3 {arms['plus_gain']['ens_top3']:.4f} "
              f"| series d {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]",flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":main()
