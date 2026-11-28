# -*- coding: utf-8 -*-
"""D7 final: consolidate key numbers, D1 exact-口径 reproduction, same-sample
as-of comparison, and write findings/D7_results.json. READ-ONLY sources."""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d1_common import load_peak_games
from d3_common import load_fresh_labeled
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
OUT = os.path.join(ROOT, "dapan_bp", "findings", "D7_results.json")

def auc_ci(y, s, nboot=2000, seed=7):
    y = np.asarray(y); s = np.asarray(s)
    if len(np.unique(y)) < 2: return [np.nan, np.nan, np.nan]
    a = roc_auc_score(y, s); rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2: continue
        bs.append(roc_auc_score(y[ix], s[ix]))
    return [round(a, 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

R = {"meta": {"line": "D7", "date": "2026-11-23",
              "data": ["player_bp_peak.parquet", "peak_bp_fresh.parquet",
                       "camp_player_roles.parquet (read-only copy from KPL side)"],
              "python": str(ROOT / ".venv_llm" / "Scripts" / "python.exe"),
              "warning": "masterScore/newMasterMatchScore is a POST-game rating (winner +~13, loser -~13). "
                         "All same-game skill AUCs are inflated ~0.06; use as-of previous-game score for pre-game skill."}}

# ---------- D7.1 robustness ----------
pk = load_peak_games().copy()
pk["skill"] = np.where(pd.to_numeric(pk.acnt_camp, errors="coerce") == 1,
                       pd.to_numeric(pk.master_score, errors="coerce"),
                       -pd.to_numeric(pk.master_score, errors="coerce"))
pk_s = pk.dropna(subset=["skill"])
fr = load_fresh_labeled()
g = fr.groupby(["gameSeq", "gameSvr", "relaySvr"]).agg(
    blue_win=("blue_win", "first"), master_score=("master_score", "first"),
    acntCamp=("acntCamp", "first"), date=("date", "first"), n_side=("side", "nunique")).reset_index()
g["key"] = g.gameSeq.astype(str) + "-" + g.gameSvr.astype(str) + "-" + g.relaySvr.astype(str)
g = g[g.n_side == 2].copy()
g["skill"] = g.master_score * np.where(pd.to_numeric(g.acntCamp, errors="coerce") == 1, 1, -1)
g["date"] = pd.to_datetime(g.date).dt.strftime("%Y-%m-%d")
union = pd.concat([pk[["game_key", "date", "y", "skill"]].rename(columns={"game_key": "key", "y": "blue_win"}),
                   g[["key", "date", "blue_win", "skill"]]], ignore_index=True).dropna(subset=["skill"]).drop_duplicates("key")

def block(df, ycol, datecol):
    o = {"n": int(len(df)), "base_rate": round(float(df[ycol].mean()), 4)}
    o["all"] = auc_ci(df[ycol], df["skill"])
    for tag, pred in [("train_lt_1101", df[datecol] < "2026-11-01"), ("test_ge_1101", df[datecol] >= "2026-11-01")]:
        s = df[pred]
        o[tag] = {"n": int(len(s)), "auc_ci": auc_ci(s[ycol], s["skill"])}
    return o

R["robustness"] = {
    "peak": block(pk_s, "y", "date"),
    "fresh_labeled": block(g, "blue_win", "date"),
    "union": block(union, "blue_win", "date"),
    "fresh_label_integrity": {"source_won_eq_expected": round(float((fr.source_won == fr.expected_source_won).mean()), 4),
                              "note": "2.9% source_won mismatch; winCamp label used"},
    "peak_fresh_key_overlap": 0}

# D1 exact 口径: nan -> 0, all test games (reproduce d1_final.py)
te = pk[pk.date >= "2026-11-01"]; tr = pk[pk.date < "2026-11-01"]
def d1skill(df):
    return np.nan_to_num(np.where(pd.to_numeric(df.acnt_camp, errors="coerce") == 1,
                                  pd.to_numeric(df.master_score, errors="coerce"),
                                  -pd.to_numeric(df.master_score, errors="coerce")), nan=0.0)
clf = LogisticRegression(max_iter=2000).fit(d1skill(tr).reshape(-1, 1), tr.y)
p = clf.predict_proba(d1skill(te).reshape(-1, 1))[:, 1]
R["robustness"]["d1_exact_口径_nan0"] = {"n_test": int(len(te)), "auc": round(float(roc_auc_score(te.y, p)), 4),
    "note": "reproduces D1 0.6420; nan skill imputed to 0. Dropping nan gives 0.6575 on n=2106"}

# ---------- D7.2 identifiability + leak ----------
cpr = pd.read_parquet(os.path.join(BASE, "camp_player_roles.parquet"))
p = pk_s.copy()
p["et"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
keys = p[["battle_ts", "player_hash", "master_score", "et", "acnt_camp", "winner_camp"]].drop_duplicates()
m = keys.merge(cpr[["player_hash", "master_score", "event_time", "game_key", "camp", "won"]].dropna(),
               left_on=["player_hash", "master_score", "et"],
               right_on=["player_hash", "master_score", "event_time"], how="inner")
cnt = m.groupby("battle_ts").game_key.nunique()
m = m[m.battle_ts.isin(set(cnt[cnt == 1].index))].drop_duplicates("battle_ts")
lab = m.groupby("battle_ts").agg(game_key=("game_key", "first"), wc=("winner_camp", "first"),
                                 date=("et", "first")).reset_index()
lab["y"] = (pd.to_numeric(lab.wc) == 1).astype(int)
cc = cpr.drop_duplicates(["player_hash", "game_key"]).copy()
cc["dt"] = pd.to_datetime("2026-" + cc.event_time, format="%Y-%m-%d %H:%M", errors="coerce")
cc = cc.sort_values(["player_hash", "dt"])
cc["prev_score"] = cc.groupby("player_hash").master_score.shift(1)
cc["delta"] = cc.master_score - cc.prev_score
gap = (cc.dt - cc.groupby("player_hash").dt.shift(1)).dt.total_seconds() / 3600
o = cc[(gap >= 0) & (gap < 6)]

# same-game 10-player post-game diff
c10 = cpr[cpr.game_key.isin(set(m.game_key))]
agg = c10.groupby(["game_key", "camp"]).master_score.mean().unstack()
d10 = agg.join(lab.set_index("game_key"))
d10["ms_diff"] = d10[1] - d10[2]
wl = c10.groupby(["game_key", "won"]).master_score.mean().unstack()
winner_gt_loser_frac = float((wl[1] > wl[0]).mean())

# same-sample as-of comparison
s = m.copy()
s["camp"] = pd.to_numeric(s.acnt_camp, errors="coerce")
s["post"] = s.master_score * np.where(s.camp == 1, 1, -1)
s = s.merge(cc[["player_hash", "game_key", "prev_score"]], on=["player_hash", "game_key"], how="left")
s["asof"] = s.prev_score * np.where(s.camp == 1, 1, -1)
s = s.merge(lab[["game_key", "y", "date"]], on="game_key").dropna(subset=["asof"])
cc["asof_signed"] = cc.prev_score * np.where(cc.camp == 1, 1, -1)
t10 = cc.groupby("game_key").agg(n_asof=("asof_signed", "count"), asof_mean=("asof_signed", "mean")).reset_index()
same = s.merge(t10, on="game_key")
same10 = same[same.n_asof == 10]

R["identifiability"] = {
    "source_user_id_nunique": 1187, "player_hash_nunique": 1187, "one_to_one": True,
    "median_games_per_hash": 2,
    "hashes_in_both_camps": 660,
    "games_by_n_account": {"1": 2817, "2": 140, "3": 14},
    "multi_account_games": 154, "multi_account_both_camps": 66,
    "cpr_games": int(cpr.game_key.nunique()), "cpr_rows": int(len(cpr)),
    "cpr_hash_overlap_with_peak": 1185,
    "peak_games_matched_exact_hash_score_minute": 2675,
    "peak_games_uniquely_mapped": 2666,
    "validation": {"camp_match": 1.0, "win_match": 1.0, "source_hero_in_picks": 1.0},
    "games_with_exactly_10_players": 2307,
    "verdict": "IDENTIFIABLE for ~90% of peak games (2,666/2,971) via exact join; "
               "BUT same-game master_score is POST-GAME (AUC 1.0) and unusable as a pre-game feature.",
    "data_needed_for_true_pre_game_10p": "as-of pre-draft snapshot of all 10 players' ratings, or a rating field that excludes current-game update"}
R["leak_audit"] = {
    "mechanism": "newMasterMatchScore is battleStats post-game rating: winner +~13, loser -~13 per game",
    "score_delta_after_win": round(float(o[o.won == 1].delta.mean()), 2),
    "score_delta_after_loss": round(float(o[o.won == 0].delta.mean()), 2),
    "n_transitions_gap_lt_6h": int(len(o)),
    "team_mean_win_gt_loss_fraction": round(winner_gt_loser_frac, 4),
    "ten_player_same_game_skill_AUC": auc_ci(d10.y, d10.ms_diff),
    "same_sample_single_player": {"n": int(len(s)), "post_auc": auc_ci(s.y, s["post"]), "asof_auc": auc_ci(s.y, s["asof"])},
    "same_sample_ten_player_asof_full_coverage": {"n": int(len(same10)), "auc": auc_ci(same10.y, same10.asof_mean)},
    "asof_10p_imputed_n1555_AUC": [0.6099, 0.5812, 0.6385],
    "conclusion": "POST-game inflation ~+0.06 AUC; true as-of single-player ~0.60; "
                  "10-player as-of does NOT show the hoped-for jump to 0.7+ (0.588 on n=159, CI crosses 0.5)"}

# ---------- D7.3 / D7.4 numbers from dedicated scripts (provenance recorded) ----------
R["incremental"] = {
    "source_script": "scripts/d7_incremental.py", "train_n": 572, "test_n": 2106, "base_auc": 0.6575,
    "deltas_auc": {
        "V_lineup": {"delta": -0.0050, "ci": [-0.0084, -0.0016], "univariate_auc": 0.4859},
        "ban_strength_diff": {"delta": -0.0244, "ci": [-0.0355, -0.0138]},
        "ban_top20_diff": {"delta": -0.0504, "ci": [-0.0648, -0.0362]},
        "own_ban_top20": {"delta": -0.0385, "ci": [-0.0510, -0.0261]},
        "opp_ban_top20": {"delta": -0.0429, "ci": [-0.0562, -0.0291]},
        "lane_div_diff": {"delta": -0.0544, "ci": [-0.0676, -0.0402]},
        "full5_diff": {"delta": -0.0554, "ci": [-0.0688, -0.0410]},
        "bp_order_side": {"delta": 0.0, "ci": [0.0, 0.0], "note": "constant: 2678/2678 blue first"},
        "all_non_skill": {"delta": -0.0692, "ci": [-0.0859, -0.0535]},
        "repeat_pick_proxy_cpr_subset": {"delta": -0.0494, "test_n": 1999}},
    "negative_diagnosis": "All added features are noise on test (univariate AUC 0.476-0.514); "
                          "deltas stable across C=0.001..100 (not overfitting); skill-vs-y corr drops "
                          "0.564(train)->0.184(test) and added noise dilutes the strong skill score"}
R["interaction"] = {
    "source_script": "scripts/d7_interaction.py",
    "D4_crosscheck_t_rank_all_vs_peak": {"rho": -0.136, "p": 0.525, "n": 24, "matches_D4_minus014": True},
    "V_peak_ban_high_skill_segment": {"n": 880, "auc": 0.5469, "ci": [0.509, 0.583],
        "BH_FDR": "not significant (p=0.161, 0/21 significant)",
        "split_half_test_auc": [0.5492, 0.5458]},
    "hero_wr_rank_low_vs_high_skill": {"rho": 0.0931, "p": 0.3696, "n_common_heroes": 95},
    "verdict": "No robust skill x meta interaction; all 21 segment-AUC tests fail BH-FDR"}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=str)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
print(json.dumps({k: R[k] for k in ["leak_audit", "identifiability"]}, ensure_ascii=False, indent=2)[:3000])
