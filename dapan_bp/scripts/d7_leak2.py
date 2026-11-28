# -*- coding: utf-8 -*-
"""D7 leak audit: prove/disprove that master_score is post-game; test as-of 10-player skill.
READ-ONLY on sources; stdout only."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
peak = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
cpr = pd.read_parquet(os.path.join(BASE, "camp_player_roles.parquet"))

# map peak<->cpr as before
p = peak.dropna(subset=["player_hash", "masterScore", "battle_ts"]).copy()
p["et"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
c = cpr.dropna(subset=["player_hash", "master_score", "event_time"]).copy()
keys = p[["battle_ts", "player_hash", "masterScore", "et", "AcntCamp", "winCamp"]].drop_duplicates()
m = keys.merge(c[["player_hash", "master_score", "event_time", "game_key", "camp", "won", "hero_id"]],
               left_on=["player_hash", "masterScore", "et"],
               right_on=["player_hash", "master_score", "event_time"], how="inner")
gk_per = m.groupby("battle_ts").game_key.nunique()
m = m[m.battle_ts.isin(set(gk_per[gk_per == 1].index))].drop_duplicates(["battle_ts", "player_hash"])
lab = m.groupby("battle_ts").agg(game_key=("game_key", "first"), win_camp=("winCamp", "first")).reset_index()
lab["y"] = (pd.to_numeric(lab.win_camp) == 1).astype(int)

print("=" * 80)
print("### 1. Within-game separation of post-game master_score by RESULT")
c10 = c[c.game_key.isin(set(m.game_key))].copy()
rows = []
for gk, sub in c10.groupby("game_key"):
    w = sub[sub.won == 1].master_score
    l = sub[sub.won == 0].master_score
    if len(w) and len(l):
        rows.append((gk, len(w), len(l), w.min() - l.max(), w.mean() - l.mean()))
sep = pd.DataFrame(rows, columns=["game_key", "nw", "nl", "minwin_maxlose", "mean_diff"])
print("games:", len(sep))
print("  min(winner score) > max(loser score):", (sep.minwin_maxlose > 0).mean())
print("  mean(winner) > mean(loser):", (sep.mean_diff > 0).mean())
print("  minwin-maxlose quantiles:", sep.minwin_maxlose.quantile([0, .01, .1, .5, .9, 1]).round(2).to_dict())
print("  examples:")
print(sep.head(6).to_string(index=False))

print("\n" + "=" * 80)
print("### 2. Score change between CONSECUTIVE games of the same player (proper alignment)")
cc = c.drop_duplicates(["player_hash", "game_key"]).copy()
cc["dt"] = pd.to_datetime("2026-" + cc.event_time, format="%m-%d %H:%M", errors="coerce")
cc = cc.sort_values(["player_hash", "dt"])
cc["prev_score"] = cc.groupby("player_hash").master_score.shift(1)
cc["prev_dt"] = cc.groupby("player_hash").dt.shift(1)
cc["gap_h"] = (cc.dt - cc.prev_dt).dt.total_seconds() / 3600
cc["delta"] = cc.master_score - cc.prev_score
obs = cc.dropna(subset=["delta", "gap_h"])
for lo, hi, tag in [(0, 6, "gap<6h"), (0, 24, "gap<24h"), (0, 24 * 7, "gap<7d")]:
    o = obs[(obs.gap_h >= 0) & (obs.gap_h < hi)]
    w = o[o.won == 1].delta
    l = o[o.won == 0].delta
    print(f"  {tag}: n={len(o)}, after WIN mean={w.mean():.2f} median={w.median():.1f} (n={len(w)}); "
          f"after LOSS mean={l.mean():.2f} median={l.median():.1f} (n={len(l)})")

print("\n" + "=" * 80)
print("### 3. AS-OF 10-player skill: previous-game score of each player (pre-game proxy)")
# cpr has all games; for each (hash, game_key) take the score in the player's previous cpr game
cc["prev_gk"] = cc.groupby("player_hash").game_key.shift(1)
asof = cc.dropna(subset=["prev_score"]).copy()
# need previous game's camp/won too
prev_info = c.drop_duplicates(["player_hash", "game_key"])[["player_hash", "game_key", "camp"]].rename(
    columns={"game_key": "prev_gk", "camp": "prev_camp"})
asof = asof.merge(prev_info, on=["player_hash", "prev_gk"], how="left")
# as-of skill advantage = prev_score * (prev_camp==1 ? +1 : -1)  -- sign by camp in the PREVIOUS game
asof["asof_skill"] = asof.prev_score * np.where(asof.prev_camp == 1, 1, -1)
agg = (asof.groupby("game_key")
       .agg(n_asof=("asof_skill", "size"),
            mean_skill=("asof_skill", "mean"))
       .reset_index())
# also camp-aware team mean of prev scores (use camp of CURRENT game for sign)
asof["cur_signed"] = asof.prev_score * np.where(asof.camp == 1, 1, -1)
agg2 = asof.groupby("game_key").cur_signed.mean().rename("team_asof_diff").reset_index()
agg = agg.merge(agg2, on="game_key")
d = agg.merge(lab, on="game_key", how="inner")
print("mapped games with as-of coverage:", len(d), "of", len(lab))
print("  n_asof distribution:", d.n_asof.value_counts().sort_index().head(12).to_dict())
for thr in [10, 8, 6]:
    s = d[d.n_asof >= thr]
    if len(s) < 30: continue
    a = roc_auc_score(s.y, s.team_asof_diff)
    print(f"  n_asof>={thr}: games={len(s)}, asof team diff AUC={a:.4f}")
# compare with same games' single-source post-game skill
sub = m.merge(d[["game_key"]], on="game_key", how="inner")
sub["src_skill"] = pd.to_numeric(sub.masterScore) * np.where(pd.to_numeric(sub.AcntCamp) == 1, 1, -1)
sub = sub.merge(lab[["game_key", "y"]], on="game_key", how="inner").drop_duplicates("game_key")
print(f"  same-games single-source POST-game skill AUC: {roc_auc_score(sub.y, sub.src_skill):.4f} (n={len(sub)})")
