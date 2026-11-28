"""Role-completeness analysis for full-BP decision aid.

KPL BP pick slots are NOT roles (user: any hero can be picked at slot 0). But
each hero has a canonical role (heroes.parquet.role: 对抗/中路/发育/打野/游走).
A composed lineup should cover all 5 roles. Questions:
  1. Do KPL lineups cover 5 distinct roles, and does coverage predict wins?
  2. At each pick stage, does the coach pick a hero whose role is still missing
     ("role need")? If yes, this is the missing piece for the decision aid.
  3. Combine role-need with the 赛事 win-rate gain -> full-BP candidate score.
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
names = make_names(); allh = sorted(names)

g = pd.read_parquet(ROOT/"data/processed/games.parquet")
g = g[(g["ban_count"]==5)&(g["date"]>="2024-10-01")].copy()

# 1. role coverage of final lineups
cov_stats=[]
for r in g.itertuples(index=False):
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    rb=[role_by_id.get(x,"unknown") for x in bp];rr=[role_by_id.get(x,"unknown") for x in br]
    cov_stats.append((len(set(rb)),len(set(rr)),float(r.blue_win),
                      sum(1 for x in rb if x in ALL_ROLES),sum(1 for x in rr if x in ALL_ROLES)))
cov=np.array(cov_stats)
print("final lineup distinct-role counts (blue):",dict(zip(*np.unique(cov[:,0],return_counts=True))))
print("frac with all 5 roles known:",(cov[:,3]==5).mean(),(cov[:,4]==5).mean())
# does more role coverage predict win? (blue distinct - red distinct)
d=cov[:,0]-cov[:,1]
for dv in [-2,-1,0,1,2]:
    m=d==dv
    if m.sum()>30:print(f"  role-cov diff {dv:+d}: n={m.sum()} blue win rate {cov[m,2].mean():.3f}")

# 2. role-need at each pick stage (test 2026-10)
te=g[(g["date"]>="2026-10-01")&(g["date"]<"2026-11-01")]
stage_stats={k:{"n":0,"picked_missing_role":0,"missing_role_in_top5":0,"candidate_missing_frac":0.0} for k in range(1,6)}
for r in te.itertuples(index=False):
    aid.set_date(str(r.date)[:10])
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    bans=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
    for k in range(1,6):
        # my roles already picked (before this pick), using canonical roles
        my_roles=set(role_by_id.get(x,"unknown") for x in bp[:k-1])
        missing=[x for x in ALL_ROLES if x not in my_roles]
        actual=bp[k-1];act_role=role_by_id.get(actual,"unknown")
        st=stage_stats[k];st["n"]+=1
        if act_role in missing: st["picked_missing_role"]+=1
        # does aid top-5 (by winrate gain) contain a missing-role hero?
        base,rank=aid.rank(bp[:k-1],br[:k-1],allh,bans+bp[:k-1]+br[:k-1])
        top5=[c for c,_,_ in rank[:5]]
        if any(role_by_id.get(c,"unknown") in missing for c in top5): st["missing_role_in_top5"]+=1
        cand_missing=sum(1 for c,_,_ in rank if role_by_id.get(c,"unknown") in missing)/max(len(rank),1)
        st["candidate_missing_frac"]+=cand_missing
for k in range(1,6):
    st=stage_stats[k]
    print(f"pick{k}: coach picks missing-role {(st['picked_missing_role']/st['n']):.3f} "
          f"| top5 has missing-role {(st['missing_role_in_top5']/st['n']):.3f} "
          f"| candidate pool missing-role frac {st['candidate_missing_frac']/st['n']:.3f}")

Path(ROOT/"reports/role_completeness.json").write_text(json.dumps({
    "final_distinct_role_coverage":{str(k):int(v) for k,v in dict(zip(*np.unique(cov[:,0],return_counts=True))).items()},
    "role_coverage_vs_win":{str(dv):{"n":int((d==dv).sum()),"blue_win":float(cov[d==dv,2].mean())} for dv in [-2,-1,0,1,2] if (d==dv).sum()>30},
    "pick_stage_role_need":{str(k):{kk:float(vv/stage_stats[k]["n"]) if kk!="n" else stage_stats[k]["n"] for kk,vv in stage_stats[k].items()} for k in range(1,6)},
},ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/role_completeness.json")
