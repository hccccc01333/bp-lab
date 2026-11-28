"""Rerank deployed selector by 赛事 win-rate gain — does it improve pick accuracy?

Earlier: within the selector's candidate pool, coach's pick ranks 0.065 by
win-rate gain (very strong). Against all 130 heroes it ranks 0.34-0.5. The
selector's candidate pool already encodes plausibility (role need, meta).
So test: take selector scores, rerank candidates by win-rate gain, compare
top1/top3 accuracy. This is a genuine 'value rerank' with a NEW strong signal.
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v31_capabilities as v31
import evaluate_selector_v32_phase as v32
from series_level_ci import paired_cluster_delta
from bp_decision_aid import LineupAid

PHASES={"ban":{0,2},"pick":{1,3}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--out",type=Path,default=Path("reports/value_rerank_gain.json"))
    args=ap.parse_args()
    torch.set_num_threads(4)

    class A:pass
    a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
    data,table=v27.load_splits(a)
    rows_all=torch.load(args.rows_cache,map_location="cpu",weights_only=False)["rows"]["wide"]
    caps,_=v31.load_caps(Path("data/kb/hero_capabilities_133.csv"))
    aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")
    # build date index per decision
    dates=data["test"]["dates"]
    for di in range(len(dates)):
        pass

    report={"phases":{}}
    for phase,ps in PHASES.items():
        rows=v32.build_rows(rows_all["test"],data["test"],table,ps,phase,use_caps=(phase=="ban"),caps=caps if phase=="ban" else None,use_phase=False,prior=None,phase_mode="")
        ckpt=Path("runs/selector_v31raw_ens_ban.pt") if phase=="ban" else Path("runs/selector_v29np_ens_pick.pt")
        scores=v32.score_v31(ckpt,rows,phase)
        # precompute valid rows + gains once
        valid=[]
        for r,s in zip(rows,scores):
            di=r["di"];label=r["label"]
            if label is None or label<0 or label>=len(r["cand"]): continue
            aid.set_date(str(dates[di])[:10])
            gains=np.array([(aid.gain(int(c)) or 0.0) for c in r["cand"]])
            base_rank=int(np.where(np.argsort(-s)==label)[0][0])
            valid.append((r,s,gains,label,str(data["test"]["series_ids"][di]),base_rank))
        # rerank by alpha * win-rate gain
        for alpha in [0.0,0.25,0.5,1.0,2.0]:
            h1=[];h3=[];baseh3=[]
            ser=[]
            for r,s,gains,label,se,base_rank in valid:
                s2=s+alpha*gains
                rank=int(np.where(np.argsort(-s2)==label)[0][0])
                h1.append(rank==0);h3.append(rank<3);baseh3.append(base_rank<3);ser.append(se)
            byser_b=defaultdict(list);byser_a=defaultdict(list)
            for se,bh,ah in zip(ser,baseh3,h3):
                byser_b[se].append(float(bh));byser_a[se].append(float(ah))
            common=sorted(set(byser_b)&set(byser_a))
            delta=paired_cluster_delta([np.array(byser_b[x]) for x in common],[np.array(byser_a[x]) for x in common])
            report["phases"].setdefault(phase,{})[str(alpha)]={"top3":float(np.mean(h3)),"top1":float(np.mean(h1)),
                "base_top3":float(np.mean(baseh3)),"delta_top3":delta["delta"],"ci":delta["ci95"],"n":len(h3)}
            print(f"[{phase}] alpha={alpha}: base t3 {np.mean(baseh3):.4f} -> t3 {np.mean(h3):.4f} top1 {np.mean(h1):.4f} "
                  f"delta {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]",flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":main()
