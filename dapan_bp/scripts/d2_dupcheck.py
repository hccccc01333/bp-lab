# -*- coding: utf-8 -*-
"""D2: check within-game duplicate bans/picks and ban->pick overlap (data integrity)."""
import pandas as pd, numpy as np, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
OUT = ROOT / "dapan_bp" / "reports" / "D2_dupcheck.txt"
lines=[]
def p(*a): lines.append(" ".join(str(x) for x in a))

df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
df['game_key'] = df['gameSvr'].astype(str)+"_"+df['gameSeq'].astype(str)
d = df.drop_duplicates(['game_key','global_order'], keep='first').copy()

for kind in ['ban','pick']:
    k = d[d.kind==kind]
    per = k.groupby('game_key')['hero_id'].agg(n='size', nu='nunique')
    p(f"== {kind}: rows={len(k)}, games={len(per)}, dup-hero games={(per.n>per.nu).sum()} ({(per.n>per.nu).mean():.3f}) ==")
    p("n slots per game:", dict(per.n.value_counts().sort_index()))
    p("n unique heroes per game:", dict(per.nu.value_counts().sort_index()))
    p("top duplicated (game, hero) counts:", k.groupby(['game_key','hero_id']).size().value_counts().sort_index().to_dict())

# ban -> later pick overlap
bans = d[d.kind=='ban'][['game_key','global_order','team','hero_id']]
picks= d[d.kind=='pick'][['game_key','global_order','team','hero_id']]
m = bans.merge(picks, on=['game_key','hero_id'], how='inner', suffixes=('_ban','_pick'))
p("\n== ban->pick same hero same game ==", len(m), "pairs")
p("by global_order ban<pick:", (m.global_order_ban<m.global_order_pick).sum(), "ban>pick:", (m.global_order_ban>m.global_order_pick).sum())
p("same team:", (m.team_ban==m.team_pick).sum(), "opposite team:", (m.team_ban!=m.team_pick).sum())
p("unique games affected:", m.game_key.nunique(), "of", d.game_key.nunique())

# if unique bans first
bu = bans.sort_values('global_order').drop_duplicates(['game_key','hero_id'], keep='first')
mu = bu.merge(picks, on=['game_key','hero_id'], how='inner', suffixes=('_ban','_pick'))
p("\nusing UNIQUE bans: overlap pairs", len(mu), "games", mu.game_key.nunique())
p("by order ban<pick:", (mu.global_order_ban<mu.global_order_pick).sum(), "ban>pick:", (mu.global_order_ban>mu.global_order_pick).sum())
p("same team:", (mu.team_ban==mu.team_pick).sum(), "opp team:", (mu.team_ban!=mu.team_pick).sum())

# check if pick heroes duplicate with ban heroes at all (regardless order)
p("\n== pick heroes that were banned (unique) ==", len(mu), "distinct pick rows")
# distribution over hero ids
p("top heroes picked after ban:\n", mu.groupby('hero_id').size().sort_values(ascending=False).head(20).to_string())

with open(OUT,"w",encoding="utf-8") as f: f.write("\n".join(lines))
print("written")
