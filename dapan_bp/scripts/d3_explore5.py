# D3 exploration 5: winCamp/acntCamp semantics in player_bp_peak
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
q = pd.read_parquet(str(ROOT / "dapan_bp" / "data" / "processed" / "player_bp_peak.parquet"))
q["key"] = q.battle_index.astype(str) + "_" + q.gameSeq.astype(str)
g = q.groupby("key").first()
for c in ["acntCamp", "winCamp", "gameresult", "target_won"]:
    g[c] = pd.to_numeric(g[c], errors="coerce")
print("game-level count:", len(g))
print("acntCamp==winCamp vs target_won:\n", pd.crosstab(g.acntCamp == g.winCamp, g.target_won, dropna=False))
print("\nwinCamp vs target_won:\n", pd.crosstab(g.winCamp, g.target_won, dropna=False))
print("\nacntCamp vs target_won:\n", pd.crosstab(g.acntCamp, g.target_won, dropna=False))
print("\ngameresult vs target_won:\n", pd.crosstab(g.gameresult, g.target_won, dropna=False))
# infer blue camp: check masterScore or columns unique per team? try acntCamp==2 & winCamp==1 sample
print("\nblue team label sample check: rows where team=blue, unique acntCamp per game:")
print(q.groupby(["key", "team"]).acntCamp.nunique().value_counts().to_dict())
