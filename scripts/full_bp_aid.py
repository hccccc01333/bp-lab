"""Full-BP decision aid: role-need constraint + win-rate gain ranking.

Finding: coaches pick a missing-role hero ~100% of the time at every pick stage;
92.7% of final lineups have all 5 canonical roles. The first aid ranked by
win-rate alone and matched coaches only at pick1 — because it ignored this
hard constraint. This version:
  1. restrict candidates to heroes whose canonical role is still unfilled
  2. rank those by 赛事 win-rate marginal gain (the calibrated model)

Validate coach alignment at all 5 pick stages vs the unconstrained aid.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bp_decision_aid import LineupAid, make_names

h = pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role_by_id = dict(zip(h.hero_id.astype(int), h.role.astype(str)))
ALL_ROLES = ["对抗路","中路","发育路","打野","游走"]
aid = LineupAid(ROOT/"data/models/lineup_win_model.json", ROOT/"data/processed/91m/hero_daily.parquet")
names=make_names();allh=sorted(names)

g = pd.read_parquet(ROOT/"data/processed/games.parquet")
g = g[(g["ban_count"]==5)&(g["date"]>="2026-10-01")&(g["date"]<"2026-11-01")]

report={"n_games":len(g),"stages":{}}
ranks_unconstrained={k:[] for k in range(1,6)}
ranks_constrained={k:[] for k in range(1,6)}
n_fallback=0
for r in g.itertuples(index=False):
    aid.set_date(str(r.date)[:10])
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    bans=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
    for k in range(1,6):
        my=bp[:k-1];opp=br[:k-1]
        my_roles=set(role_by_id.get(x,"unknown") for x in my)
        missing=[x for x in ALL_ROLES if x not in my_roles]
        # unconstrained
        base,rank_u=aid.rank(my,opp,allh,bans+my+opp)
        ids_u=[c for c,_,_ in rank_u];actual=bp[k-1]
        if actual in ids_u:
            ranks_unconstrained[k].append((ids_u.index(actual))/max(len(ids_u)-1,1))
        # constrained: only missing-role heroes
        pool_c=[c for c in allh if role_by_id.get(c,"unknown") in missing]
        base,rank_c=aid.rank(my,opp,pool_c,bans+my+opp)
        ids_c=[c for c,_,_ in rank_c]
        if not ids_c:  # no valid missing-role candidate (rare) -> fallback to all
            n_fallback+=1; ids_c=ids_u
        if actual in ids_c:
            ranks_constrained[k].append((ids_c.index(actual))/max(len(ids_c)-1,1))

for k in range(1,6):
    u=np.array(ranks_unconstrained[k]);c=np.array(ranks_constrained[k])
    report["stages"][str(k)]={
        "unconstrained":{"n":len(u),"rank_pct":float(u.mean()),"top10":float((u<=0.1).mean())},
        "constrained":{"n":len(c),"rank_pct":float(c.mean()),"top10":float((c<=0.1).mean())},
    }
    print(f"pick{k}: unconstr rank {u.mean():.3f} top10 {(u<=0.1).mean():.3f} "
          f"| constrained rank {c.mean():.3f} top10 {(c<=0.1).mean():.3f} (n={len(c)})",flush=True)
report["n_fallback"]=n_fallback
Path(ROOT/"reports/full_bp_aid.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print(f"[out] fallback={n_fallback}",flush=True)
