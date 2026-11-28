# -*- coding: utf-8 -*-
"""D7.1: robustness of the 'skill axis' AUC.
Recompute on (a) peak 2,968 games, (b) fresh-labeled 2,976 games, (c) union, with
time split train<11-01 / test>=11-01. Uses d1_common / d3_common label logic.
READ-ONLY sources; stdout only (JSON results emitted by d7_final.py)."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d1_common import load_peak_games
from d3_common import load_fresh_labeled

def auc_ci(y, s, nboot=2000, seed=7):
    y = np.asarray(y); s = np.asarray(s)
    if len(np.unique(y)) < 2: return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2: continue
        bs.append(roc_auc_score(y[ix], s[ix]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def report(tag, df, ycol, scol, datecol=None):
    print(f"\n-- {tag}: n={len(df)}, base rate={df[ycol].mean():.4f}")
    parts = [("all", df)]
    if datecol is not None:
        parts += [("train<11-01", df[df[datecol] < "2026-11-01"]),
                  ("test>=11-01", df[df[datecol] >= "2026-11-01"])]
    out = {}
    for nm, sub in parts:
        if len(sub) < 30: continue
        a, lo, hi = auc_ci(sub[ycol], sub[scol])
        print(f"   {nm:12s} n={len(sub):5d} AUC={a:.4f} [{lo:.4f},{hi:.4f}]")
        out[nm] = (len(sub), a, lo, hi)
    return out

# ---------------- peak ----------------
pk = load_peak_games(verbose=True)
pk["key"] = pk.game_key  # peak_<battle_ts>
pk["skill"] = pk.master_score * np.where(pk.acnt_camp == 1, 1, -1)
print("peak skill nonnull:", pk.skill.notna().sum(), "of", len(pk),
      "acnt_camp values:", pk.acnt_camp.value_counts(dropna=False).to_dict())
report("PEAK skill -> camp1 win", pk.dropna(subset=["skill"]), "y", "skill", "date")

# ---------------- fresh labeled ----------------
fr = load_fresh_labeled()
print("\n[fresh_labeled] rows:", len(fr), "columns:", list(fr.columns))
print("  sample:", fr.head(2).to_dict("records"))
print("  source_won == expected_source_won:", (fr.source_won == fr.expected_source_won).mean())
print("  games (team rows):", fr.game_id.nunique(), "distinct game triples:",
      fr.groupby(["gameSeq", "gameSvr", "relaySvr"]).ngroups)
g = fr.groupby(["gameSeq", "gameSvr", "relaySvr"]).agg(
    blue_win=("blue_win", "first"), master_score=("master_score", "first"),
    acntCamp=("acntCamp", "first"), source_won=("source_won", "first"),
    expected=("expected_source_won", "first"), date=("date", "first"),
    n_side=("side", "nunique")).reset_index()
g["key"] = g.gameSeq.astype(str) + "-" + g.gameSvr.astype(str) + "-" + g.relaySvr.astype(str)
g = g[g.n_side == 2].copy()
g["acntCamp"] = pd.to_numeric(g.acntCamp, errors="coerce")
g["skill"] = g.master_score * np.where(g.acntCamp == 1, 1, -1)
g["date"] = pd.to_datetime(g.date).dt.strftime("%Y-%m-%d")
print("fresh game-level:", len(g), "date", g.date.min(), "..", g.date.max(),
      "blue_win mean", g.blue_win.mean(), "skill nonnull", g.skill.notna().sum(),
      "acntCamp vals", g.acntCamp.value_counts(dropna=False).to_dict())
report("FRESH-LABELED skill -> blue win", g.dropna(subset=["skill"]), "blue_win", "skill", "date")

# ---------------- overlap / union ----------------
pk_keys = set(pk.game_key.dropna())
fr_keys = set(g.key)
print("\nkey overlap peak vs fresh:", len(pk_keys & fr_keys), "peak only", len(pk_keys - fr_keys),
      "fresh only", len(fr_keys - pk_keys))
a = pk[["key", "date", "y", "skill"]].rename(columns={"y": "blue_win"})
b = g[["key", "date", "blue_win", "skill"]]
union = pd.concat([a, b], ignore_index=True).dropna(subset=["skill"]).drop_duplicates("key")
print("union games:", len(union), "date", union.date.min(), "..", union.date.max())
report("UNION skill -> blue win", union, "blue_win", "skill", "date")

# ---- source camp drop: does sign convention matter? ----
print("\nsanity: skill sign vs outcome by source camp")
for nm, df, ycol, scol in [("peak", pk.dropna(subset=["skill"]), "y", "skill"),
                           ("fresh", g.dropna(subset=["skill"]), "blue_win", "skill")]:
    campcol = "acnt_camp" if nm == "peak" else "acntCamp"
    for camp in [1, 2]:
        s = df[df[campcol] == camp]
        if len(s) > 30:
            print(f"  {nm} camp{camp}: n={len(s)} AUC(raw score)={roc_auc_score(s[ycol], s.master_score):.4f} "
                  f"(should be {'high' if camp==1 else 'low'})")
