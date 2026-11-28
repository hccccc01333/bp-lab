# D3 exploration 3: resolve game keys, hash meaning, name->id mapping
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"

q = pd.read_parquet(BASE + "\\player_bp_peak.parquet")
pk = q[q.kind == "pick"]
for keys in [["gameSeq"], ["gameSeq", "battle_ts"], ["gameSeq", "battle_index"],
             ["battle_time_text", "gameSeq"]]:
    print(keys, "nunique:", q[keys].drop_duplicates().shape[0],
          "picks/group dist:", pk.groupby(keys).size().value_counts().to_dict())

# hash meaning
h = q.groupby("battle_ts").player_hash.nunique()
print("player_hash per battle_ts:", h.value_counts().to_dict())
h2 = q.groupby("gameSeq").player_hash.nunique()
print("player_hash per gameSeq:", h2.value_counts().to_dict())
print("player_hash -> #gameSeq:", q.groupby("player_hash").gameSeq.nunique().value_counts().to_dict())
# target_won per game by camp
sub = q[q.kind == "pick"]
for key in ["gameSeq", "battle_ts"]:
    g = sub.groupby([key, "team"]).target_won.nunique()
    print(key, "target_won unique per game-team:", g.value_counts(dropna=False).to_dict())
    # relationship blue/red
    tw = sub.groupby([key, "team"]).target_won.first().unstack()
    if {"blue", "red"}.issubset(tw.columns):
        ok = (tw["blue"].fillna(-1) + tw["red"].fillna(-1) == 1).mean()
        print(key, "blue+red==1 frac:", ok)

# name -> id maps from KB
lanes = pd.read_csv(KB + "\\hero_lanes_143.csv")
print("\nlanes 元流 rows:\n", lanes[lanes["name"].astype(str).str.contains("元流", na=False)].to_string())
roles = pd.read_csv(KB + "\\hero_roles_133.csv")
print("roles 元流 rows:\n", roles[roles.hero_name.astype(str).str.contains("元流", na=False)].to_string())
rel = pd.read_csv(KB + "\\hero_relations_official.csv")
abil = pd.read_csv(KB + "\\hero_abilities_official.csv")
for nm in ["元流之子_射手", "元流之子_刺客", "元流之子_辅助", "元流之子_坦克"]:
    hits = []
    for src, df, c in [("lanes", lanes, "name"), ("roles", roles, "hero_name"),
                       ("rel", rel, "hero_name"), ("abil", abil, "hero_name")]:
        m = df[df[c].astype(str) == nm]
        if len(m):
            hits.append((src, m.iloc[0].hero_id))
    print(nm, "->", hits)
