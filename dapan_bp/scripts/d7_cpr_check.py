# -*- coding: utf-8 -*-
"""D7: validate peak <-> camp_player_roles join, recover both sides' 10 players,
and audit whether 10-player master_score is a PRE- or POST-game variable.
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

# ---- 1. map peak game -> cpr game via (hash, score, minute) ----
p = peak.dropna(subset=["player_hash", "masterScore", "battle_ts"]).copy()
p["et"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
c = cpr.dropna(subset=["player_hash", "master_score", "event_time"]).copy()
keys = p[["battle_ts", "player_hash", "masterScore", "et", "AcntCamp", "winCamp", "target_won"]].drop_duplicates()
m = keys.merge(c[["player_hash", "master_score", "event_time", "game_key", "team", "camp", "won", "hero_id"]],
               left_on=["player_hash", "masterScore", "et"],
               right_on=["player_hash", "master_score", "event_time"], how="inner")
# one cpr game per peak game?
gk_per = m.groupby("battle_ts").game_key.nunique()
good_ts = set(gk_per[gk_per == 1].index)
amb_ts = set(gk_per[gk_per > 1].index)
print("peak games total:", peak.battle_ts.nunique())
print("peak games with >=1 exact (hash,score,minute) match:", m.battle_ts.nunique())
print("  uniquely mapped:", len(good_ts), "ambiguous:", len(amb_ts))
m = m[m.battle_ts.isin(good_ts)].drop_duplicates(["battle_ts", "player_hash"])

# ---- 2. validate camp / win / hero consistency ----
m["peak_camp"] = pd.to_numeric(m.AcntCamp, errors="coerce")
m["peak_win"] = pd.to_numeric(m.winCamp, errors="coerce")
ok = m.dropna(subset=["peak_camp", "peak_win"])
print("\nvalidation rows:", len(ok), "games:", ok.battle_ts.nunique())
print("  cpr.camp == peak.AcntCamp:", (ok.camp == ok.peak_camp).mean())
print("  cpr.won  == (peak winCamp==camp):", (ok.won == (ok.peak_win == ok.camp).astype(int)).mean())
print("  cpr.won  == peak.target_won:", (ok.won == pd.to_numeric(ok.target_won, errors="coerce")).mean())
# source player's hero must be one of camp's 5 picks in peak
picks = peak[peak.kind == "pick"]
src = ok.merge(picks[["battle_ts", "team", "hero_id"]].rename(columns={"team": "peak_team"}),
               left_on=["battle_ts", "hero_id"], right_on=["battle_ts", "hero_id"], how="inner")
print("  source hero found in peak picks (of any team):", src.battle_ts.nunique(), "/", ok.battle_ts.nunique())

# ---- 3. build 10-player table for uniquely mapped games ----
gk_map = m.set_index("battle_ts").game_key.to_dict()
c10 = c[c.game_key.isin(set(gk_map.values()))].copy()
print("\ncpr rows for mapped games:", len(c10), "games:", c10.game_key.nunique())
print("players/game distribution:", c10.groupby("game_key").player_hash.nunique().value_counts().sort_index().to_dict())
print("camps/game:", c10.groupby("game_key").camp.nunique().value_counts().to_dict())

agg = (c10.groupby(["game_key", "camp"])
       .agg(n=("player_hash", "size"), mean_ms=("master_score", "mean"),
            max_ms=("master_score", "max"), min_ms=("master_score", "min"),
            mean_cwr=("career_win_rate", "mean"), mean_cas=("career_avg_score", "mean"))
       .reset_index())
w = agg.pivot(index="game_key", columns="camp", values=["mean_ms", "max_ms", "min_ms", "mean_cwr", "mean_cas"])
w.columns = [f"{a}_{b}" for a, b in w.columns]
w = w.reset_index()
# camp1 = blue
w["ms_diff_10"] = w["mean_ms_1"] - w["mean_ms_2"]
w["cwr_diff_10"] = w["mean_cwr_1"] - w["mean_cwr_2"]
w["cas_diff_10"] = w["mean_cas_1"] - w["mean_cas_2"]
# labels from peak
lab = m.groupby("battle_ts").agg(win_camp=("peak_win", "first"), source_ms=("masterScore", "first"),
                                 source_camp=("peak_camp", "first"), game_key=("game_key", "first"),
                                 date=("et", "first")).reset_index()
lab["y"] = (lab.win_camp == 1).astype(int)  # y=1 iff camp1(blue) wins
lab["source_skill"] = lab.source_ms * np.where(lab.source_camp == 1, 1, -1)
d = lab.merge(w, on="game_key", how="inner")
print("analysis games:", len(d), "date range:", d.date.min(), "..", d.date.max(), "y mean:", d.y.mean())
print("ms_diff_10 quantiles:", d.ms_diff_10.quantile([0, .01, .1, .5, .9, .99, 1]).round(2).to_dict())
print("source_skill quantiles:", d.source_skill.quantile([0, .01, .1, .5, .9, .99, 1]).round(1).to_dict())
print("corr(ms_diff_10, source_skill):", d.ms_diff_10.corr(d.source_skill).round(4))

# ---- 4. AUC audit: pre vs post-game leak check ----
def auc_ci(y, s, nboot=2000, seed=42):
    y = np.asarray(y); s = np.asarray(s); a = roc_auc_score(y, s)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2: continue
        bs.append(roc_auc_score(y[ix], s[ix]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

for split, sub in [("all", d), ("train<11-01", d[d.date < "11-01"]), ("test>=11-01", d[d.date >= "11-01"])]:
    print(f"\n-- {split}: n={len(sub)}, y={sub.y.mean():.4f}")
    for col in ["ms_diff_10", "source_skill", "cwr_diff_10", "cas_diff_10"]:
        if sub[col].notna().sum() < 20: continue
        a, lo, hi = auc_ci(sub.y, sub[col])
        print(f"   {col:14s} AUC={a:.4f} [{lo:.4f},{hi:.4f}]")

# ---- 5. post-game leak probe: within-player score change vs win ----
# cpr master_score by (hash, game_key); if a hash appears in 2+ mapped games,
# does its score rise after a win relative to a loss? (score is battleStats = post-game)
pp = c10[["player_hash", "game_key", "camp", "won", "master_score"]].drop_duplicates()
lab2 = d.set_index("game_key")
pp["date"] = pp.game_key.map(lab2.date.to_dict())
pp = pp.sort_values(["player_hash", "date"])
pp["prev_score"] = pp.groupby("player_hash").master_score.shift(1)
pp["prev_won"] = pp.groupby("player_hash").won.shift(1)
pp["delta"] = pp.master_score - pp.prev_score
obs = pp.dropna(subset=["delta", "prev_won"])
print("\npost-game score-change probe:", len(obs), "transitions")
print("  mean delta after WIN:", obs[obs.prev_won == 1].delta.mean().round(2),
      " after LOSS:", obs[obs.prev_won == 0].delta.mean().round(2))
