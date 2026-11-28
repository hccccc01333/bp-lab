"""Validate the decision aid across all 2026-10 games: coach alignment per stage.

For each pick stage k=1..5, measure where the coach's actual pick ranks among
all candidates by the aid's projected win-rate gain. Lower rank = better match.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bp_decision_aid import LineupAid, make_names

aid = LineupAid(ROOT/"data/models/lineup_win_model.json", ROOT/"data/processed/91m/hero_daily.parquet")
names = make_names(); allh = sorted(names)
g = pd.read_parquet(ROOT/"data/processed/games.parquet")
g = g[(g["ban_count"]==5)&(g["date"]>="2026-10-01")&(g["date"]<"2026-11-01")]

report={"n_games":len(g),"stages":{},"n_filtered_coach_picks":0,"n_total_coach_picks":0}
ranks_by_stage={k:[] for k in range(1,6)}
for r in g.itertuples(index=False):
    aid.set_date(str(r.date)[:10])
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    bans=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
    for k in range(1,6):
        base,rank=aid.rank(bp[:k-1],br[:k-1],allh,bans+bp[:k-1]+br[:k-1])
        ranked_ids=[c for c,_,_ in rank]
        actual=bp[k-1]
        report["n_total_coach_picks"]+=1
        if actual not in ranked_ids:
            report["n_filtered_coach_picks"]+=1
            continue
        pos=ranked_ids.index(actual)+1
        pct=(pos-1)/max(len(ranked_ids)-1,1)
        ranks_by_stage[k].append(pct)

for k in range(1,6):
    a=np.array(ranks_by_stage[k])
    if len(a)==0: continue
    report["stages"][str(k)]={"n":len(a),"rank_pct_mean":float(a.mean()),
        "top10_rate":float((a<=0.1).mean()),"top25_rate":float((a<=0.25).mean()),
        "median_rank_pct":float(np.median(a))}
    s=report["stages"][str(k)]
    print(f"pick{k}: n={len(a)} rank_pct {a.mean():.3f} top10 {(a<=0.1).mean():.3f} top25 {(a<=0.25).mean():.3f}",flush=True)

Path(ROOT/"reports/validate_bp_aid.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print(f"[out] n_filtered={report['n_filtered_coach_picks']}/{report['n_total_coach_picks']}",flush=True)
