# D3 exploration 2: grouping keys, hero name mapping, KB coverage
import pandas as pd
import numpy as np

BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"

# ---- KPL games ----
g = pd.read_parquet(BASE + "\\games.parquet")
print("KPL games:", len(g), "year counts:\n", g.year.value_counts().sort_index().to_string())
print("date range:", g.date.min(), g.date.max())
print("blue_win mean:", g.blue_win.mean())
print("picks_blue len counts:", g.picks_blue.apply(len).value_counts().to_dict())
print("picks_red len counts:", g.picks_red.apply(len).value_counts().to_dict())
print("ban_count counts:", g.ban_count.value_counts().to_dict())
print("teams:", g.team1.nunique(), "distinct battle_id", g.battle_id.nunique())

# ---- peak_bp_fresh ----
p = pd.read_parquet(BASE + "\\peak_bp_fresh.parquet")
print("\npeak_bp_fresh games:", p.game_key.nunique(), "rows:", len(p))
print("date range:", p.date.min(), p.date.max())
print("kind counts:", p.kind.value_counts().to_dict())
print("team counts:", p.team.value_counts().to_dict())
print("target_won counts:", p.target_won.value_counts().to_dict())
gk = p.groupby("game_key")
print("rows/game:", gk.size().describe().to_dict())
picks = p[p.kind == "pick"]
pg = picks.groupby(["game_key", "team"]).size()
print("picks per game-team:", pg.value_counts().to_dict())
print("games with 10 picks:", (picks.groupby('game_key').size() == 10).sum())
tw = p.groupby("game_key").target_won.nunique()
print("target_won unique per game:", tw.value_counts().to_dict())
print("master_score range:", p.master_score.min(), p.master_score.max())

# ---- player_bp_peak ----
q = pd.read_parquet(BASE + "\\player_bp_peak.parquet")
print("\nplayer_bp_peak rows:", len(q))
for key in ["battle_ts", "gameSeq", "battle_index"]:
    print(f"  unique {key}:", q[key].nunique())
print("kind:", q.kind.value_counts().to_dict())
print("hero_id null:", q.hero_id.isna().sum())
print("bp_complete:", q.bp_complete.value_counts(dropna=False).to_dict())
print("target_won:", q.target_won.value_counts(dropna=False).to_dict())
print("global_order range:", q.global_order.min(), q.global_order.max())
gp = q[q.kind == "pick"].groupby("battle_ts")
print("picks/game(battle_ts):", gp.size().value_counts().to_dict())
print("player_hash unique:", q.player_hash.nunique(), "null:", q.player_hash.isna().sum())
# does a player_hash appear on more than one hero in same game?
ph = q[q.kind == "pick"].groupby(["battle_ts", "player_hash"]).hero_id.nunique()
print("hash with >1 hero in same game:", (ph > 1).sum(), "of", len(ph))
print("hash appearing in >1 game:", (q.groupby("player_hash").battle_ts.nunique() > 1).sum())

# ---- KB files ----
rel = pd.read_csv(KB + "\\hero_relations_official.csv")
print("\nrelations rows:", len(rel), "heroes:", rel.hero_id.nunique(),
      "relation types:", rel.relation.value_counts().to_dict())
print("other_id null:", rel.other_id.isna().sum())
abil = pd.read_csv(KB + "\\hero_abilities_official.csv")
print("abilities cols:", list(abil.columns))
print("difficulty 上手难度 describe:", abil["上手难度"].describe().to_dict())
roles = pd.read_csv(KB + "\\hero_roles_133.csv")
print("roles cols:", list(roles.columns), "n:", len(roles))
print("kpl_role counts:", roles.kpl_role.value_counts(dropna=False).to_dict())
print("default_role counts:", roles.default_role.value_counts(dropna=False).to_dict())
for fn in ["hero_lanes_143.csv", "hero_lao_133.csv"]:
    t = pd.read_csv(KB + "\\" + fn)
    print(fn, t.shape, list(t.columns))
    print(t.head(3).to_string())

# ---- 91m names coverage ----
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
txt = open(str(ROOT / "dapan_bp" / "reports" / "91m_matchups.md"), encoding="utf-8").read()
names = set(re.findall(r"### ([^（]+)（", txt)) | set(re.findall(r"\| ([^|]+?) \| \d+ \| [\d.]+% \|", txt))
names = {n.strip() for n in names if n.strip()}
kn = set(roles.hero_name.astype(str)) | set(abil.hero_name.astype(str)) | set(rel.hero_name.astype(str))
print("\n91m distinct names:", len(names))
print("91m names NOT in KB-133:", sorted(names - kn))
