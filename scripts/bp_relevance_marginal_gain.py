"""Is the 赛事 marginal-gain metric BP-relevant? Test if coaches pick high-value heroes.

For each test decision, compare the lineup value of the coach's actual pick vs
all legal candidates. If coaches systematically pick above-average-value heroes,
the metric captures something coaches care about (BP relevance), even though it
cannot improve pick-imitation (base logits already encode it).

Also: does picking higher-value heroes lead to more game wins in the data?
"""
from __future__ import annotations
import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27

class A: pass
a=A(); a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"); a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"); a.ranked_meta=Path("data/processed/camp_ranked_meta.npz"); a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"; a.train_start="2026-08-01"; a.train_end="2026-09-01"; a.val_start="2026-09-01"; a.val_end="2026-10-01"; a.test_start="2026-10-01"; a.test_end="2026-11-01"; a.label_smooth=0.0

data,table=v27.load_splits(a)
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=rows_all["test"]
deck=data["test"]

daily=pd.read_parquet("data/processed/91m/hero_daily.parquet")
sub=daily[daily.bracket=="赛事"].copy()
piv=sub.pivot_table(index="date",columns="hero_id",values="win_rate",aggfunc="last")
dd=pd.to_datetime(piv.index).values.astype("datetime64[D]")
heroes=np.array(piv.columns); hcol={int(h):i for i,h in enumerate(heroes)}; mat=piv.values

report={}
for phase,ps in [("ban",{0,2}),("pick",{1,3})]:
    ranks=[]; expert_z=[]; expert_vs_mean=[]
    for r in rows:
        if r["ph"] not in ps: continue
        gd=str(deck["dates"][r["di"]]); gdn=pd.to_datetime(gd).to_datetime64().astype("datetime64[D]")
        j=np.searchsorted(dd,np.array([gdn]),side="left")[0]-1
        if j<0: continue
        vals=[]
        for c in r["cand"]:
            ci_=hcol.get(int(c))
            vals.append(float(mat[j,ci_])-0.5 if ci_ is not None and np.isfinite(mat[j,ci_]) else 0.0)
        vals=np.array(vals)
        if (vals==0).all(): continue
        ev=vals[r["label"]]
        # rank of expert among candidates (0=best)
        rank=(vals>ev).sum()
        n=len(vals)
        ranks.append(rank/max(n-1,1))
        expert_z.append((ev-vals.mean())/(vals.std()+1e-8))
        expert_vs_mean.append(ev-vals.mean())
    ranks=np.array(ranks); ez=np.array(expert_z); evm=np.array(expert_vs_mean)
    report[phase]={"n_decisions":len(ranks),
                   "expert_rank_pct_mean":float(ranks.mean()),
                   "expert_rank_top3_rate":float((ranks<=0.1).mean()),
                   "expert_above_mean_rate":float((evm>0).mean()),
                   "expert_value_z":float(ez.mean()),
                   "expert_minus_candidate_mean":float(evm.mean())}
    print(f"[{phase}] n={len(ranks)} expert rank pct {ranks.mean():.3f} (0=best) "
          f"top10% rate {(ranks<=0.1).mean():.3f} above-mean {(evm>0).mean():.3f} "
          f"value z {ez.mean():+.3f} Δ {evm.mean():+.4f}",flush=True)

Path("reports/bp_relevance_marginal_gain.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/bp_relevance_marginal_gain.json")
