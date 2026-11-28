# -*- coding: utf-8 -*-
"""D7.4: does hero-strength V signal change across masterScore segments?
Cross-check D4's t_rank all<->peak = -0.14. READ-ONLY sources; stdout only."""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d1_common import load_peak_games, load_priors, lineup_V

BASE = os.path.join(os.path.dirname(HERE), "data", "processed")
games = load_peak_games().copy()
ms = pd.to_numeric(games.master_score, errors="coerce")
ac = pd.to_numeric(games.acnt_camp, errors="coerce")
games["skill"] = np.where(ac == 1, ms, -ms)
games = games.dropna(subset=["skill", "master_score"]).reset_index(drop=True)
priors = load_priors("new")

# ---- D4 cross-check: tier correlations across segments ----
pr = pd.read_parquet(os.path.join(BASE, "dapan_prior.parquet"))
rk = {"T0": 3.0, "T1": 2.0, "T2": 1.0, "T3": 0.0}
for a, b in [("all_t_rank", "peak_t_rank"), ("all_t_rank", "top_t_rank"),
             ("peak_t_rank", "top_t_rank"), ("all_win_rate", "peak_win_rate"),
             ("all_ban_rate", "peak_ban_rate")]:
    x = pr[a].map(rk) if "t_rank" in a else pr[a]
    y = pr[b].map(rk) if "t_rank" in b else pr[b]
    ok = x.notna() & y.notna()
    rho, p = stats.spearmanr(x[ok], y[ok])
    print(f"D4 cross-check {a:14s} vs {b:14s}: rho={rho:+.3f} p={p:.3g} n={ok.sum()}")

# ---- build V variants ----
cols = {}
for name in ["peak_win", "all_win", "top_win", "match_win", "peak_ban", "peak_trank", "all_trank"]:
    cols["V_" + name] = lineup_V(games, priors[name])
V = pd.DataFrame(cols)
games = pd.concat([games, V], axis=1)

# ---- segment by absolute masterScore tertiles ----
games["seg"] = pd.qcut(games.master_score, 3, labels=["low", "mid", "high"])
print("\nmasterScore segment boundaries:",
      games.groupby("seg", observed=True).master_score.agg(["min", "max", "count"]).to_dict("index"))
print("time split available: train", (games.date < "2026-11-01").sum(),
      "test", (games.date >= "2026-11-01").sum())

def auc_ci(y, s, nboot=1500, seed=31):
    y = np.asarray(y); s = np.asarray(s)
    if len(np.unique(y)) < 2: return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s); rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2: continue
        bs.append(roc_auc_score(y[ix], s[ix]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

print("\n### V (hero strength) AUC by masterScore segment  [ALL dates]")
print(f"{'feature':<16}" + "".join(f"{s:>28}" for s in ["low", "mid", "high"]))
for col in ["V_peak_win", "V_all_win", "V_top_win", "V_match_win", "V_peak_ban", "V_peak_trank", "V_all_trank"]:
    line = f"{col:<16}"
    for seg in ["low", "mid", "high"]:
        sub = games[games.seg == seg]
        a, lo, hi = auc_ci(sub.y, sub[col])
        line += f"  {a:.4f}[{lo:.3f},{hi:.3f}] n={len(sub):4d}"
    print(line)

print("\n### V signal on TEST only (>=11-01), same segments")
for col in ["V_peak_win", "V_all_win", "V_peak_ban"]:
    line = f"{col:<16}"
    for seg in ["low", "mid", "high"]:
        sub = games[(games.seg == seg) & (games.date >= "2026-11-01")]
        a, lo, hi = auc_ci(sub.y, sub[col])
        line += f"  {a:.4f}[{lo:.3f},{hi:.3f}] n={len(sub):4d}"
    print(line)

# ---- interaction term on test ----
print("\n### interaction test: y ~ skill + V + skill*V (standardized, test set)")
te = games[games.date >= "2026-11-01"].copy()
for col in ["V_peak_win", "V_all_win", "V_peak_ban"]:
    X = np.c_[te.skill, te[col], te.skill * te[col]]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=1, max_iter=3000).fit(sc.transform(X), te.y)
    # simple: fitted coef of interaction (in-sample test, descriptive only)
    print(f"  {col:<16} interaction coef={clf.coef_[0, 2]:+.4f} (in-sample descriptive, no CI)")

# ---- multiplicity check on the 21 segment AUCs ----
print("\n### multiplicity check (BH-FDR over 7 V-variants x 3 segments, ALL dates)")
pv = []
for col in ["V_peak_win", "V_all_win", "V_top_win", "V_match_win", "V_peak_ban", "V_peak_trank", "V_all_trank"]:
    for seg in ["low", "mid", "high"]:
        sub = games[games.seg == seg]
        a, lo, hi = auc_ci(sub.y, sub[col], nboot=1)
        # normal approx SE for AUC
        n1, n0 = int(sub.y.sum()), int((1 - sub.y).sum())
        se = np.sqrt((a * (1 - a) + (n1 - 1) * (0.5 - a ** 2) + (n0 - 1) * (0.5 - (1 - a) ** 2)) / (n1 * n0)) if n1 > 1 and n0 > 1 else 0.5
        z = (a - 0.5) / se if se > 0 else 0
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        pv.append((col, seg, a, p))
order = np.argsort([x[3] for x in pv])
m = len(pv); prev = 1.0; sig = [False] * m
for rank, idx in reversed(list(enumerate(order))):
    pval = pv[idx][3]
    prev = min(prev, pval * m / (rank + 1))
    sig[idx] = prev <= 0.05
print("  nominal p<0.05:", sum(x[3] < 0.05 for x in pv), "of", m,
      "| BH-FDR significant:", sum(sig))
for i in np.argsort([x[3] for x in pv])[:5]:
    print(f"    {pv[i][0]:<16} {pv[i][1]:<5} AUC={pv[i][2]:.4f} p={pv[i][3]:.4f} BH={sig[i]}")

# stability of the one nominal positive: V_peak_ban in high segment, split test by date
sub = games[(games.seg == "high") & (games.date >= "2026-11-01")]
for lo_d, hi_d, tag in [("2026-11-01", "2026-11-06", "11-01..11-05"),
                        ("2026-11-06", "2026-11-12", "11-06..11-11")]:
    x = sub[(sub.date >= lo_d) & (sub.date < hi_d)]
    if len(x) > 40:
        a, l, h = auc_ci(x.y, x.V_peak_ban)
        print(f"  V_peak_ban high-seg {tag}: n={len(x)} AUC={a:.4f}[{l:.3f},{h:.3f}]")

# ---- correlation of segment-level hero rankings ----
print("\n### hero-level strength ranking: high-skill vs low-skill games (as-of empirical)")
from collections import defaultdict
def emp_gain(sub):
    w = defaultdict(lambda: [0, 0])
    for r in sub.itertuples(index=False):
        for h in r.picks_blue: w[h][0] += r.y; w[h][1] += 1
        for h in r.picks_red: w[h][0] += 1 - r.y; w[h][1] += 1
    return {h: (nw + 0.5 * 20) / (n + 20) - 0.5 for h, (nw, n) in w.items() if n >= 20}
g_low = emp_gain(games[games.seg == "low"])
g_high = emp_gain(games[games.seg == "high"])
common = sorted(set(g_low) & set(g_high))
print("common heroes with n>=20 in both segments:", len(common))
if len(common) > 5:
    rho, p = stats.spearmanr([g_low[h] for h in common], [g_high[h] for h in common])
    print(f"  Spearman(low-skill hero wr, high-skill hero wr) = {rho:+.4f} p={p:.4f}")
