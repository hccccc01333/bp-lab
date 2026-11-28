# -*- coding: utf-8 -*-
"""D7: quantify post-game leak in masterScore and measure true AS-OF skill signal.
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

def auc_ci(y, s, nboot=2000, seed=11):
    y = np.asarray(y); s = np.asarray(s)
    if len(np.unique(y)) < 2: return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2: continue
        bs.append(roc_auc_score(y[ix], s[ix]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

# ---- map ----
p = peak.dropna(subset=["player_hash", "masterScore", "battle_ts"]).copy()
p["et"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
c = cpr.dropna(subset=["player_hash", "master_score", "event_time"]).copy()
keys = p[["battle_ts", "player_hash", "masterScore", "et", "AcntCamp", "winCamp"]].drop_duplicates()
m = keys.merge(c[["player_hash", "master_score", "event_time", "game_key", "camp", "won", "hero_id"]],
               left_on=["player_hash", "masterScore", "et"],
               right_on=["player_hash", "master_score", "event_time"], how="inner")
gk_per = m.groupby("battle_ts").game_key.nunique()
m = m[m.battle_ts.isin(set(gk_per[gk_per == 1].index))].drop_duplicates(["battle_ts", "player_hash"])
lab = m.groupby("battle_ts").agg(game_key=("game_key", "first"), win_camp=("winCamp", "first"),
                                 date=("et", "first")).reset_index()
lab["y"] = (pd.to_numeric(lab.win_camp) == 1).astype(int)

# ---- previous-game score for every cpr player-game ----
cc = c.drop_duplicates(["player_hash", "game_key"]).copy()
cc["dt"] = pd.to_datetime("2026-" + cc.event_time, format="%Y-%m-%d %H:%M", errors="coerce")
cc = cc.sort_values(["player_hash", "dt"])
cc["prev_dt"] = cc.groupby("player_hash").dt.shift(1)
cc["prev_score"] = cc.groupby("player_hash").master_score.shift(1)
cc["gap_h"] = (cc.dt - cc.prev_dt).dt.total_seconds() / 3600
cc["delta"] = cc.master_score - cc.prev_score
obs = cc.dropna(subset=["delta", "gap_h"])
print("### score-change probe (corrected parse), parsed dt rows:", cc.dt.notna().sum(), "of", len(cc))
for hi, tag in [(6, "gap<6h"), (24, "gap<24h"), (168, "gap<7d"), (1e9, "any gap")]:
    o = obs[(obs.gap_h >= 0) & (obs.gap_h < hi)]
    if len(o) < 20:
        print(f"  {tag}: n={len(o)} (too few)"); continue
    print(f"  {tag}: n={len(o)}, delta after WIN {o[o.won==1].delta.mean():.2f} (n={(o.won==1).sum()}), "
          f"after LOSS {o[o.won==0].delta.mean():.2f} (n={(o.won==0).sum()})")

# ---- source-player: post-game vs as-of skill on SAME games ----
s = m.copy()
s["camp"] = pd.to_numeric(s.AcntCamp, errors="coerce")
s["post_skill"] = pd.to_numeric(s.masterScore) * np.where(s.camp == 1, 1, -1)
s = s.merge(cc[["player_hash", "game_key", "prev_score", "prev_dt", "gap_h"]],
            on=["player_hash", "game_key"], how="left")
s["asof_skill"] = s.prev_score * np.where(s.camp == 1, 1, -1)
s = s.merge(lab[["game_key", "y", "date"]], on="game_key", how="inner")
so = s.dropna(subset=["asof_skill"])
print("\n### source-player skill: POST-game vs AS-OF on the same games")
print("games with as-of source score:", len(so), "of", len(s))
for tag, sub in [("all", so), ("train<11-01", so[so.date < "11-01"]), ("test>=11-01", so[so.date >= "11-01"])]:
    a1, l1, h1 = auc_ci(sub.y, sub.post_skill)
    a2, l2, h2 = auc_ci(sub.y, sub.asof_skill)
    print(f"  {tag:12s} n={len(sub):5d} | POST {a1:.4f}[{l1:.4f},{h1:.4f}] | ASOF {a2:.4f}[{l2:.4f},{h2:.4f}] | "
          f"inflation {a1-a2:+.4f}")

# ---- 10-player as-of team skill ----
cc["asof_signed"] = cc.prev_score * np.where(cc.camp == 1, 1, -1)
cc["player_median"] = cc.groupby("player_hash").master_score.transform("median")
cc["median_signed"] = cc.player_median * np.where(cc.camp == 1, 1, -1)
g10 = cc.groupby("game_key").agg(n_asof=("asof_skill" if "asof_skill" in cc else "prev_score", "count"),
                                  asof_mean=("asof_signed", "mean"),
                                  median_mean=("median_signed", "mean")).reset_index()
# missing as-of -> impute with player median signed
cc["imputed_signed"] = cc.asof_signed.fillna(cc.median_signed)
g10b = cc.groupby("game_key").imputed_signed.mean().rename("imputed_mean").reset_index()
g10 = g10.merge(g10b, on="game_key")
d = g10.merge(lab, on="game_key", how="inner")
print("\n### 10-player AS-OF team skill")
for thr in [10, 9, 8, 6]:
    sub = d[d.n_asof >= thr]
    if len(sub) < 30: continue
    for col in ["asof_mean", "imputed_mean"]:
        a, lo, hi = auc_ci(sub.y, sub[col])
        print(f"  n_asof>={thr}: n={len(sub):4d} {col:12s} AUC={a:.4f}[{lo:.4f},{hi:.4f}]")
