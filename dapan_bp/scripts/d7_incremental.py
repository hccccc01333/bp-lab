# -*- coding: utf-8 -*-
"""D7.3: incremental AUC over the skill main model. Features: lineup V, ban decisions,
lane coverage, BP-order side, proficiency proxy (separate cpr subset).
Paired bootstrap CI on delta AUC. READ-ONLY sources; stdout only."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d1_common import load_peak_games, load_priors, lineup_V
from d3_common import load_hero_kb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
SPLIT = "2026-11-01"

games = load_peak_games().copy()
games["skill"] = np.where(pd.to_numeric(games.acnt_camp, errors="coerce") == 1,
                          pd.to_numeric(games.master_score, errors="coerce"),
                          -pd.to_numeric(games.master_score, errors="coerce"))
games = games.dropna(subset=["skill"]).reset_index(drop=True)
priors = load_priors("new")
prior = priors["peak_win"]
prior_ban = priors["peak_ban"]

# ---- feature builders ----
hero_role = pd.read_parquet(os.path.join(BASE, "heroes.parquet"))
role_map = dict(zip(hero_role.hero_id.astype(int), hero_role.role.astype(str)))
try:
    kb = load_hero_kb()
    lane_kb = kb["lane_by_id"]
except Exception as e:
    print("[warn] hero KB load failed:", e)
    lane_kb = {}
print("role_map size:", len(role_map), "lane_kb size:", len(lane_kb))

ban_prior_df = pd.read_parquet(os.path.join(BASE, "dapan_prior.parquet"))
top_ban = set(ban_prior_df.nlargest(20, "peak_ban_rate").hero_id.astype(int))

def build_feats(g):
    out = pd.DataFrame(index=g.index)
    out["skill"] = g.skill.values
    out["V_lineup"] = lineup_V(g, prior)
    ban_diff, ban_top_diff, own_top, opp_top = [], [], [], []
    lane_diff, full5_diff = [], []
    order_side = []
    src_camp = pd.to_numeric(g.acnt_camp, errors="coerce").values
    for i, r in enumerate(g.itertuples(index=False)):
        b1, b2 = list(r.bans_blue), list(r.bans_red)
        p1, p2 = list(r.picks_blue), list(r.picks_red)
        def bv(h):
            v = prior_ban.get(h, 0)
            return v if pd.notna(v) else 0.0
        s1 = sum(bv(h) for h in b1)
        s2 = sum(bv(h) for h in b2)
        ban_diff.append(s1 - s2)
        t1, t2 = sum(h in top_ban for h in b1), sum(h in top_ban for h in b2)
        ban_top_diff.append(t1 - t2)
        # source-perspective: own vs opponent strong bans
        own_top.append(t1 if src_camp[i] == 1 else t2)
        opp_top.append(t2 if src_camp[i] == 1 else t1)
        # lane coverage: distinct roles among 5 picks
        l1 = {role_map.get(h, lane_kb.get(h, "?")) for h in p1}
        l2 = {role_map.get(h, lane_kb.get(h, "?")) for h in p2}
        lane_diff.append(len(l1) - len(l2))
        full5_diff.append(int(len(l1) == 5) - int(len(l2) == 5))
        # BP order: which side acts first on ban1 / pick1 (global_order 0,6)
        firsts = {o: tm for o, tm, k, h in r.seq if o in (0, 6)}
        order_side.append(1 if firsts.get(0) == "blue" else -1)
    out["ban_strength_diff"] = ban_diff
    out["ban_top20_diff"] = ban_top_diff
    out["own_ban_top20"] = own_top
    out["opp_ban_top20"] = opp_top
    out["lane_div_diff"] = lane_diff
    out["full5_diff"] = full5_diff
    out["order_side"] = order_side
    return out

F = build_feats(games)
print("\norder_side distribution (BP first-mover):", F.order_side.value_counts().to_dict())
print("ban_top20_diff distribution:", F.ban_top20_diff.value_counts().sort_index().to_dict())
print("full5_diff distribution:", F.full5_diff.value_counts().sort_index().to_dict())

tr = games.date < SPLIT
te = games.date >= SPLIT
ytr, yte = games.y.values[tr.values], games.y.values[te.values]
print(f"\ntrain={tr.sum()} test={te.sum()}  base rate train={ytr.mean():.4f} test={yte.mean():.4f}")

def fit_auc(cols, rng_seed=0):
    Xtr, Xte = F.loc[tr, cols].values.astype(float), F.loc[te, cols].values.astype(float)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=100, solver="lbfgs", max_iter=3000).fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))[:, 1]
    return roc_auc_score(yte, p), p, clf

def paired_boot(base_cols, new_cols, nboot=2000, seed=23):
    _, pb, _ = fit_auc(base_cols)
    _, pn, _ = fit_auc(new_cols)
    base_a = roc_auc_score(yte, pb); new_a = roc_auc_score(yte, pn)
    rng = np.random.default_rng(seed); ds = []
    for _ in range(nboot):
        ix = rng.integers(0, len(yte), len(yte))
        if len(np.unique(yte[ix])) < 2: continue
        ds.append(roc_auc_score(yte[ix], pn[ix]) - roc_auc_score(yte[ix], pb[ix]))
    lo, hi = np.percentile(ds, 2.5), np.percentile(ds, 97.5)
    return base_a, new_a, new_a - base_a, lo, hi

print(f"\n{'feature':<22} {'base':>7} {'new':>7} {'delta':>8} {'95% CI':>22} {'uniAUC':>8}")
results = {}
for col in ["V_lineup", "ban_strength_diff", "ban_top20_diff", "own_ban_top20",
            "opp_ban_top20", "lane_div_diff", "full5_diff", "order_side"]:
    b, n, d, lo, hi = paired_boot(["skill"], ["skill", col])
    ua = roc_auc_score(yte, F.loc[te, col].values)
    print(f"{col:<22} {b:>7.4f} {n:>7.4f} {d:>+8.4f} [{lo:>+7.4f},{hi:>+7.4f}] {ua:>8.4f}")
    results[col] = dict(base=b, new=n, delta=d, ci=[lo, hi], uni_auc=ua)

# combined non-skill features
multi = ["V_lineup", "ban_strength_diff", "ban_top20_diff", "lane_div_diff", "full5_diff"]
b, n, d, lo, hi = paired_boot(["skill"], ["skill"] + multi)
print(f"{'ALL non-skill':<22} {b:>7.4f} {n:>7.4f} {d:>+8.4f} [{lo:>+7.4f},{hi:>+7.4f}]")
results["ALL"] = dict(base=b, new=n, delta=d, ci=[lo, hi])

# ---- diagnostic: feature-y correlation train vs test ----
print("\n### diagnostic: corr(feature, y) and corr(feature, skill) by split")
for col in ["skill", "V_lineup", "ban_top20_diff", "ban_strength_diff", "lane_div_diff", "full5_diff"]:
    c_tr = np.corrcoef(F.loc[tr, col], ytr)[0, 1]
    c_te = np.corrcoef(F.loc[te, col], yte)[0, 1]
    cs = np.corrcoef(F.loc[tr, col], F.loc[tr, "skill"])[0, 1]
    print(f"  {col:<20} corr(y) train={c_tr:+.4f} test={c_te:+.4f}  corr(skill) train={cs:+.4f}")

# ---- regularization sensitivity: is the negative delta noise overfitting? ----
print("\n### regularization sensitivity (delta AUC vs skill-only, C sweep)")
Xtr, Xte = F.loc[tr, ["skill"]].values.astype(float), F.loc[te, ["skill"]].values.astype(float)
for C in [0.001, 0.01, 0.1, 1.0, 100.0]:
    s0 = StandardScaler().fit(Xtr)
    p0 = LogisticRegression(C=C, max_iter=3000).fit(s0.transform(Xtr), ytr).predict_proba(s0.transform(Xte))[:, 1]
    a0 = roc_auc_score(yte, p0)
    line = [f"  C={C:<7} base={a0:.4f}"]
    for col in ["V_lineup", "ban_top20_diff", "lane_div_diff"]:
        xx = F.loc[tr, ["skill", col]].values.astype(float)
        yy = F.loc[te, ["skill", col]].values.astype(float)
        s1 = StandardScaler().fit(xx)
        p1 = LogisticRegression(C=C, max_iter=3000).fit(s1.transform(xx), ytr).predict_proba(s1.transform(yy))[:, 1]
        a1 = roc_auc_score(yte, p1)
        line.append(f"{col}={a1-a0:+.4f}")
    print("  ".join(line))

# ---- proficiency proxy on cpr subset (source player repeated hero) ----
print("\n" + "=" * 80)
print("### proficiency proxy (D2 repeat pick) on cpr-mapped subset")
cpr = pd.read_parquet(os.path.join(BASE, "camp_player_roles.parquet"))
p = games.dropna(subset=["skill"]).copy()
p["et"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
cc = cpr.dropna(subset=["player_hash", "hero_id", "event_time"]).copy().drop_duplicates(["player_hash", "game_key", "hero_id"])
cc["dt"] = pd.to_datetime("2026-" + cc.event_time, format="%Y-%m-%d %H:%M", errors="coerce")
cc = cc.sort_values(["player_hash", "dt"])
# set of heroes seen strictly before current game
seen = {}
rep_flags = []
for r in cc.itertuples(index=False):
    h = int(r.hero_id); ph = r.player_hash
    prior_set = seen.get(ph, set())
    rep_flags.append(int(h in prior_set))
    prior_set.add(h); seen[ph] = prior_set
cc["repeat"] = rep_flags
rep_team = cc.groupby(["game_key", "camp"]).repeat.mean().unstack().fillna(0)
rep_team["rep_diff"] = rep_team.get(1, 0) - rep_team.get(2, 0)
# map cpr game_key -> peak game via hash/score/minute (unique only)
kg = p[["battle_ts", "player_hash", "master_score" if "master_score" in p else "skill", "et", "acnt_camp", "y"]].copy()
# games DataFrame has 'master_score' from d1_common
m = p[["battle_ts", "player_hash", "master_score", "et", "acnt_camp", "y"]].drop_duplicates().merge(
    cpr[["player_hash", "master_score", "event_time", "game_key"]].dropna(),
    left_on=["player_hash", "master_score", "et"],
    right_on=["player_hash", "master_score", "event_time"], how="inner")
gk_cnt = m.groupby("battle_ts").game_key.nunique()
m = m[m.battle_ts.isin(set(gk_cnt[gk_cnt == 1].index))].drop_duplicates("battle_ts")
d = m.merge(rep_team[["rep_diff"]], left_on="game_key", right_index=True, how="inner")
d["src_skill"] = np.where(pd.to_numeric(d.acnt_camp) == 1, d.master_score, -d.master_score)
print("cpr subset games:", len(d), "date range", d.et.min(), "..", d.et.max())
if len(d) > 100:
    trd = d.et < "11-01"; ted = ~trd
    Xtr = np.c_[d.src_skill.values[trd.values], d.rep_diff.values[trd.values]]
    Xte = np.c_[d.src_skill.values[ted.values], d.rep_diff.values[ted.values]]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=100, max_iter=2000).fit(sc.transform(Xtr), d.y.values[trd.values])
    pred = clf.predict_proba(sc.transform(Xte))[:, 1]
    a_new = roc_auc_score(d.y.values[ted.values], pred)
    sc0 = StandardScaler().fit(Xtr[:, :1])
    clf0 = LogisticRegression(C=100, max_iter=2000).fit(sc0.transform(Xtr[:, :1]), d.y.values[trd.values])
    a_base = roc_auc_score(d.y.values[ted.values], clf0.predict_proba(sc0.transform(Xte[:, :1]))[:, 1])
    print(f"  base skill AUC={a_base:.4f}, +repeat_diff AUC={a_new:.4f}, delta={a_new-a_base:+.4f}, n_test={ted.sum()}")
    print("  repeat_diff distribution:", d.rep_diff.round(2).value_counts().head(8).to_dict())
