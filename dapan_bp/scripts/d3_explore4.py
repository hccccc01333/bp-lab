# D3 exploration 4: target_won semantics in player_bp_peak + hero id sanity
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
q = pd.read_parquet(BASE + "\\player_bp_peak.parquet")
# take one full game under key (battle_index, gameSeq)
pk = q[q.kind == "pick"]
sizes = pk.groupby(["battle_index", "gameSeq"]).size()
key = sizes[sizes == 10].index[0]
print("sample game key:", key)
sub = q[(q.battle_index == key[0]) & (q.gameSeq == key[1])]
cols = ["team", "kind", "order", "hero_id", "target_won", "acntCamp", "AcntCamp",
        "winCamp", "gameresult", "masterScore", "source_role_id", "player_hash"]
print(sub[cols].to_string())

# cross-tab of target_won with team and AcntCamp
q2 = q.copy()
q2["AcntCamp_f"] = pd.to_numeric(q2.AcntCamp, errors="coerce").fillna(-1)
q2["is_acntcamp"] = ((q2.team == "blue") & (q2.AcntCamp_f == 2)) | ((q2.team == "red") & (q2.AcntCamp_f == 1))
print("\ntarget_won by team:", pd.crosstab(q2.team, q2.target_won, dropna=False).to_string())
print("target_won by is_acntcamp:", pd.crosstab(q2.is_acntcamp, q2.target_won, dropna=False).to_string())
# per-game consistency of target_won
keycols = ["battle_index", "gameSeq"]
nuniq = q.groupby(keycols).target_won.nunique()
print("target_won unique per game:", nuniq.value_counts(dropna=False).to_dict())

# Does target_won equal (team == winCamp-mapped)?
print("\nwinCamp counts:", q.winCamp.value_counts(dropna=False).to_dict())
print("acntCamp counts:", q.acntCamp.value_counts(dropna=False).to_dict())

# KPL picks ids sanity
g = pd.read_parquet(BASE + "\\games.parquet")
allids = set()
for col in ["picks_blue", "picks_red"]:
    for lst in g[col]:
        allids.update(lst)
print("\nKPL hero ids in picks:", len(allids), "min/max:", min(allids), max(allids))
roles = pd.read_csv(str(ROOT / "dapan_bp" / "data" / "kb" / "hero_roles_133.csv"))
print("KPL ids not in roles-133:", sorted(allids - set(roles.hero_id))[:30])
