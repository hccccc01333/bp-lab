"""Full-BP explanatory aid — clean demo from game data.

For a real game, walk through all 10 picks and for each show:
  - the coach's actual pick + its role
  - the selector's ranking (from deployed checkpoint) if available
  - 赛事 win-rate gain (pp) and projected team win rate

This is an EXPLANATION tool, not an accuracy improver: all value signals
(gain/synergy/matchup/role) are already absorbed by the selector.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from bp_decision_aid import LineupAid, make_names

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL=["对抗路","中路","发育路","打野","游走"]
names=make_names()
aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")

g=pd.read_parquet(ROOT/"data/processed/games.parquet")
g=g[(g["ban_count"]==5)&(g["date"]>="2026-10-15")&(g["date"]<"2026-10-16")].head(1)
report={}
for r in g.itertuples(index=False):
    aid.set_date(str(r.date)[:10])
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    bans=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
    print(f"=== {str(r.date)[:10]} {r.blue_team} vs {r.red_team} G{r.game_no} blue_win={r.blue_win} ===")
    stages=[]
    for side,picks in [("blue",bp),("red",br)]:
        for k in range(1,6):
            my=picks[:k-1];opp=(br if side=="blue" else bp)[:k-1]
            base,rank=aid.rank(my,opp,sorted(names),bans+my+opp)
            actual=picks[k-1]
            myroles=[role.get(x,"?") for x in my]
            missing=[x for x in ALL if x not in myroles]
            actual_role=role.get(actual,"?")
            ar=next((i+1 for i,(c,_,_) in enumerate(rank) if c==actual),-1)
            print(f"  [{side}] pick{k}: 教练={names.get(actual)}({actual_role}) "
                  f"胜率增益{ (aid.gain(actual) or 0)*100:+.1f}pp 排序第{ar} | "
                  f"缺{ [x for x in ALL if x not in myroles] } | 阵容预估胜率 {base:.3f}")
            stages.append({"side":side,"pick":k,"hero":names.get(actual),"role":actual_role,
                "gain_pp":round((aid.gain(actual) or 0)*100,2),"rank":ar,"base_wr":round(base,4)})
    report={"match":str(r.match_id),"stages":stages}

Path(ROOT/"reports/full_bp_explainer.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/full_bp_explainer.json")
