"""Clean game-level test: is the coach's role choice a real decision?

From games.parquet (actual BP order, no deck index issues):
  - at each pick, compute missing roles from own team's prior picks (canonical role)
  - if only 1 missing role -> role choice is deterministic (no decision)
  - if >1 missing -> which role does the coach pick, and is it predictable from
    the strength of available heroes in each role (91m win-rate gain)?

If coach picks the role with the strongest available hero, then "role decision"
is reducible to hero strength, which the selector already captures -> joint
modeling adds nothing. If not, there is a genuine role-level decision.
"""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(ROOT/"scripts")) if False else sys.path.insert(0,"scripts")
from bp_decision_aid import LineupAid,make_names

ROOT=Path(__file__).resolve().parents[1]
h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL=["对抗路","中路","发育路","打野","游走"]
names=make_names();rname={v:k for k,v in names.items()}
aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")

g=pd.read_parquet(ROOT/"data/processed/games.parquet")
g=g[(g["ban_count"]==5)&(g["date"]>="2026-10-01")&(g["date"]<"2026-11-01")]

stats={"n":0,"single_missing":0,"multi_missing":0,"multi_pick_strongest_role":0,"multi_pick_maxgain_role":0}
role_dist={r:0 for r in ALL}
for r in g.itertuples(index=False):
    aid.set_date(str(r.date)[:10])
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    bans=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
    for side,picks in [("blue",bp),("red",br)]:
        for k in range(1,6):
            myroles=set(role.get(x,"?") for x in picks[:k-1])
            missing=[x for x in ALL if x not in myroles]
            if len(missing)<=1:
                stats["single_missing"]+=1;continue
            stats["multi_missing"]+=1
            actual=picks[k-1];arole=role.get(actual,"?")
            role_dist[arole]=role_dist.get(arole,0)+1
            # among missing roles, compute max hero gain available in that role
            # (proxy: best gain among all heroes of that role, ignoring bans/limits)
            best_by_role={}
            for rr in missing:
                gains=[aid.gain(hid) or 0.0 for hid,nm in names.items() if role.get(hid,"?")==rr]
                best_by_role[rr]=max(gains) if gains else 0.0
            strongest=max(best_by_role,key=best_by_role.get)
            if arole==strongest:stats["multi_pick_strongest_role"]+=1
            # rank of coach's role by best-gain
            ranked=sorted(best_by_role,key=best_by_role.get,reverse=True)
            rk=ranked.index(arole)+1 if arole in ranked else -1
            stats["multi_pick_maxgain_role"]+= (rk==1)
            stats["n"]+=1

n=stats["multi_missing"]
print(f"total pick decisions: single-missing {stats['single_missing']}, multi-missing {n}")
print(f"coach picks the strongest-available-hero role: {stats['multi_pick_strongest_role']/n:.3f}")
print(f"coach role rank by best gain: top1 {stats['multi_pick_maxgain_role']/n:.3f}")
print(f"coach role dist among multi-missing: {role_dist}")
Path(ROOT/"reports/role_choice_analysis.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/role_choice_analysis.json")
