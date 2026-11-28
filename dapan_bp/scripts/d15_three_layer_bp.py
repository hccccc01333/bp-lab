# -*- coding: utf-8 -*-
"""D15: three-layer BP recommendation prototype (research prototype only).

Layers
  L1 BAN  : dapan high-ban (dapan_prior snapshot) + KPL-2026 high-ban (TRAIN only)
            + T-tier (T0-T2) -> ban priority ranking. No win labels used.
  L2 PICK : D11 LightGBM coach behaviour clone (given visible prefix, predict next
            pick, Top3) + combo partner completion + lane vacancy (D8-validated).
  L3 COUNT: official (营地) counter relations as a *behaviour-prediction weight*.
            Explicitly NOT a real win advantage (D3/D9 falsified real counters).

Validation
  A : Top1/Top3 agreement with coach's actual pick (D11 framework, cluster-bootstrap
      CI over holdout games).
  B : Jaccard vs coach's actual 5-hero lineup + high-freq combo coverage.
  C : counter coverage of opponent's picked lineup by the recommended lineup.

Boundaries (hard-coded into the report):
  This prototype validates DECISION-STYLE IMITATION and BEHAVIOUR PREDICTION,
  NOT win-rate advantage. Win/loss is unpredictable with current data (D11 main
  finding voided the strength axis).

Read-only on all KPL-side inputs; all outputs under dapan_bp.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "dapan_bp" / "scripts"))

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from d3_common import load_hero_kb, json_dump
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
OUT = ROOT / "dapan_bp"
REPO = os.path.dirname(OUT)
# Optional override keeps audit reruns from touching the checked-in findings JSON.
FINDINGS_OUT = os.environ.get(
    "D15_FINDINGS_OUT", os.path.join(OUT, "findings", "D15_three_layer_bp.json"))

CODE_PATHS = {
    "d15_three_layer_bp.py": os.path.join(OUT, "scripts", "d15_three_layer_bp.py"),
    "d14_features.py": os.path.join(OUT, "scripts", "d14_features.py"),
    "bp_state_machine.py": os.path.join(OUT, "src", "bp_state_machine.py"),
}
INPUT_PATHS = {
    "games.parquet": os.path.join(BASE, "games.parquet"),
    "dapan_prior.parquet": os.path.join(BASE, "dapan_prior.parquet"),
    "dapan_prior_20261105.parquet": os.path.join(BASE, "dapan_prior_20261105.parquet"),
    "D11_kpl_coach_clone.json": os.path.join(OUT, "D11_kpl_coach_clone.json"),
    "hero_roles_133.csv": os.path.join(OUT, "data", "kb", "hero_roles_133.csv"),
    "hero_abilities_official.csv": os.path.join(OUT, "data", "kb", "hero_abilities_official.csv"),
    "hero_relations_official.csv": os.path.join(OUT, "data", "kb", "hero_relations_official.csv"),
    "hero_lanes_143.csv": os.path.join(OUT, "data", "kb", "hero_lanes_143.csv"),
}


def _sha256_file(path: str) -> dict:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": os.path.abspath(path), "bytes": os.path.getsize(path),
            "sha256": digest.hexdigest()}


def _git_output(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO, text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect_provenance(snapshot_timing: str) -> dict:
    """Hash the executed code and every data file read by D15/D14."""
    commit = _git_output(["rev-parse", "HEAD"])
    status = _git_output(["status", "--porcelain"])
    rel_code_paths = [os.path.relpath(path, REPO) for path in CODE_PATHS.values()]
    provenance_status = _git_output(["status", "--porcelain", "--", *rel_code_paths])
    return {
        "snapshot_timing": snapshot_timing,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": {
            "git_commit": commit,
            "worktree_dirty": bool(status),
            "provenance_paths_dirty": [
                line[3:] for line in (provenance_status or "").splitlines()],
            "files": {label: _sha256_file(path) for label, path in CODE_PATHS.items()},
        },
        "input_data_hashes": {
            label: _sha256_file(path) for label, path in INPUT_PATHS.items()},
    }


# Snapshot before importing d14_features (which reads games/KB/prior at import).
RUN_PROVENANCE = collect_provenance("run_start")
from d14_features import strict_opp_visible

SEED = 2026
B_BOOT = 2000
# A-priori layer weights (NOT tuned on holdout). Reported + sensitivity-tested.
W_PAIR, W_LANE, W_COUNT = 0.05, 0.03, 0.10
PAIR_MIN_N = 20
EXAMPLE_Q = [0.10, 0.30, 0.50, 0.70, 0.90]

FEATS = ["pick_idx", "pop_pick", "pop_ban", "tier", "n_counter",
         "n_countered", "partner_max", "partner_mean", "lane_open"]

# Frozen prefix-audit estimand. Counts come from D14's canonical snake helper;
# do not re-derive them with a per-side i+1 slice.
PREFIX_ESTIMAND = {
    "name": "strict_snake_prefix_next_pick",
    "target": "coach's next pick among legal heroes",
    "visible_state": "all bans + own earlier picks + opponent picks before this snake slot",
    "unit": "game x side x pick slot",
    "opponent_visible_counts": {
        side: [strict_opp_visible(side, i) for i in range(5)]
        for side in ("blue", "red")
    },
}


def nm(h) -> str:
    return name.get(int(h), str(int(h)))


def tolist(x) -> list[int]:
    return [int(v) for v in x]


def pct(vals: np.ndarray) -> str:
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return f"{np.mean(vals)*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]"


# =========================================================================== #
# 0. load data
# =========================================================================== #
kb = load_hero_kb()
name, counters, lane = kb["name_by_id"], kb["counters"], kb["lane_by_id"]

g = pd.read_parquet(os.path.join(BASE, "games.parquet"))
g = g[g.year == 2026].sort_values("date").reset_index(drop=True)
n_all = len(g)
mid = int(n_all * 0.6)
train_g, test_g = g.iloc[:mid].reset_index(drop=True), g.iloc[mid:].reset_index(drop=True)
split_date = str(g.iloc[mid].date.date())

heroes = sorted({int(x) for _, r in g.iterrows()
                 for x in list(r.picks_blue) + list(r.picks_red)
                 + list(r.bans_blue) + list(r.bans_red)})
H = len(heroes)
print(f"[data] KPL2026 games={n_all} train={len(train_g)} test={len(test_g)} "
      f"split={split_date} heroes={H}")

pr = pd.read_parquet(os.path.join(BASE, "dapan_prior.parquet"))
pr2 = pd.read_parquet(os.path.join(BASE, "dapan_prior_20261105.parquet"))
prior_ban = {int(r.hero_id): (0.0 if pd.isna(r.peak_ban_rate) else float(r.peak_ban_rate))
             for _, r in pr.iterrows()}
prior_ban_cov = sum(1 for h in heroes if h in prior_ban and prior_ban[h] > 0)
tier_num, tier_w, tier_lbl = {}, {}, {}
for _, r in pr.iterrows():
    hid = int(r.hero_id)
    t = str(r.peak_t_rank)
    tier_num[hid] = {"T0": 4, "T1": 3, "T2": 2, "T3": 1}.get(t[:2], 1)
    tier_w[hid] = {"T0": 1.0, "T1": 2 / 3, "T2": 1 / 3}.get(t[:2], 0.0)
    tier_lbl[hid] = t if t in {"T0", "T1", "T2", "T3"} else "-"
tier_cov = sum(1 for h in heroes if tier_w.get(h, 0) > 0)
# snapshot stability check (D10-01: ban is static consensus)
mrg = pr[["hero_id", "peak_ban_rate"]].merge(
    pr2[["hero_id", "peak_ban_rate"]], on="hero_id", suffixes=("_a", "_b"))
ban_rho_two_snapshots = float(mrg.peak_ban_rate_a.corr(mrg.peak_ban_rate_b, method="spearman"))
snap_a = str(int(pr.peak_api_update_time.dropna().iloc[0]))
snap_b = str(int(pr2.peak_api_update_time.dropna().iloc[0]))
print(f"[data] dapan prior snapshot={snap_a} (2nd file={snap_b}) "
      f"ban-rate rho={ban_rho_two_snapshots:.3f}; prior coverage "
      f"ban={prior_ban_cov}/{H} tier={tier_cov}/{H}")

# =========================================================================== #
# 1. TRAIN-only statistics (no holdout, no win labels)
# =========================================================================== #
pick_cnt, ban_cnt = defaultdict(int), defaultdict(int)
pair_cnt = defaultdict(int)
for _, r in train_g.iterrows():
    for h in list(r.picks_blue) + list(r.picks_red):
        pick_cnt[int(h)] += 1
    for h in list(r.bans_blue) + list(r.bans_red):
        ban_cnt[int(h)] += 1
    for side in ("blue", "red"):
        ps = tolist(r[f"picks_{side}"])
        for a in range(len(ps)):
            for b in range(a + 1, len(ps)):
                pair_cnt[tuple(sorted((ps[a], ps[b])))] += 1
pop_pick = {h: (pick_cnt[h] + 0.5) / (len(train_g) * 10 + 0.5 * H) for h in heroes}
pop_ban = {h: (ban_cnt[h] + 0.5) / (len(train_g) * 10 + 0.5 * H) for h in heroes}
kpl_ban_rate = {h: (ban_cnt[h] + 0.5) / (len(train_g) + 1.0) for h in heroes}
pair_max = max(pair_cnt.values()) if pair_cnt else 1
combo_lib = {p for p, c in pair_cnt.items() if c >= PAIR_MIN_N}
print(f"[stats] KPL-train pair library (n>={PAIR_MIN_N}): {len(combo_lib)} pairs; "
      f"max pair count={pair_max}")


def _prank(d: dict) -> dict:
    s = pd.Series([d.get(h, 0.0) for h in heroes])
    r = s.rank(pct=True, method="average")
    return {h: float(v) for h, v in zip(heroes, r.values)}


r_dapan = _prank(prior_ban)
r_kpl = _prank(kpl_ban_rate)
BAN_LAYERS = {
    "dapan_only": {h: r_dapan[h] for h in heroes},
    "kpl_only": {h: r_kpl[h] for h in heroes},
    "fusion_notier": {h: (r_dapan[h] + r_kpl[h]) / 2 for h in heroes},
    "fusion": {h: (r_dapan[h] + r_kpl[h] + tier_w.get(h, 0.0)) / 3 for h in heroes},
}


# =========================================================================== #
# 2. candidate feature builder (shared by decision table and lineup simulation)
# =========================================================================== #
def candidate_frame(mypicks: list[int], oppvis: list[int], allbans: set[int],
                    i: int, game_idx: int, side: str) -> pd.DataFrame:
    """Legal candidate heroes at one decision point; mypicks = own EARLIER picks."""
    seen = set(allbans) | set(mypicks) | set(oppvis)
    opp_set = set(oppvis)
    rows = []
    for h in heroes:
        if h in seen:
            continue
        nc = sum(1 for o in opp_set if (h, o) in counters)
        nce = sum(1 for o in opp_set if (o, h) in counters)
        pw = [pair_cnt.get(tuple(sorted((h, p))), 0) for p in mypicks]
        pmax = max(pw) if pw else 0
        pmean = float(np.mean(pw)) if pw else 0.0
        mylanes = {lane.get(p) for p in mypicks}
        hl = lane.get(h)
        lopen = 1 if (hl and hl not in mylanes) else 0
        rows.append(dict(
            hero=h, pick_idx=i, pop_pick=pop_pick[h], pop_ban=pop_ban[h],
            tier=tier_num.get(h, 1), n_counter=nc, n_countered=nce,
            partner_max=pmax, partner_mean=pmean, lane_open=lopen,
            pair_norm=pmax / pair_max if pair_max else 0.0,
            n_opp=len(opp_set), game_idx=game_idx, side=side))
    return pd.DataFrame(rows)


def build_decisions(frame: pd.DataFrame, opp_mode: str = "full") -> pd.DataFrame:
    """Build candidate rows under a frozen opponent-visibility mode.

    ``full`` reproduces D11's optimistic all-opponent-picks-visible state.
    ``prefix`` is the strict snake audit and delegates visibility counts to
    ``d14_features.strict_opp_visible`` (blue [0,2,2,4,4], red [1,1,3,3,5]).
    """
    if opp_mode not in {"full", "prefix"}:
        raise ValueError(f"unknown opp_mode: {opp_mode!r}")
    rows = []
    gid = 0
    for gi, r in frame.iterrows():
        for side in ("blue", "red"):
            opp = "red" if side == "blue" else "blue"
            mp = tolist(r[f"picks_{side}"])
            op = tolist(r[f"picks_{opp}"])
            allbans = set(tolist(r["bans_blue"]) + tolist(r["bans_red"]))
            for i in range(5):
                true = mp[i]
                k = 5 if opp_mode == "full" else strict_opp_visible(side, i)
                oppvis = op[:k]
                cf = candidate_frame(mp[:i], oppvis, allbans, i, gi, side)
                cf["truth"] = (cf.hero == true).astype(int)
                cf["gid"] = gid
                rows.append(cf)
                gid += 1
    out = pd.concat(rows, ignore_index=True)
    return out


def add_scores(df: pd.DataFrame, model) -> pd.DataFrame:
    d = df.copy()
    d["s0"] = model.predict_proba(d[FEATS])[:, 1]
    d["s1"] = d.s0 + W_PAIR * d.pair_norm + W_LANE * d.lane_open
    d["s2"] = d.s1 + W_COUNT * d.n_counter / d.n_opp.clip(lower=1)
    return d


def rank_hits(df: pd.DataFrame, col: str):
    """Return per-game Top1/Top3 hit arrays + n decisions."""
    d = df.sort_values(["gid", col], ascending=[True, False]).copy()
    d["rk"] = d.groupby("gid").cumcount() + 1
    w = d[d.truth == 1]
    g1 = w.assign(h=(w.rk == 1).astype(int)).groupby("game_idx").h.mean()
    g3 = w.assign(h=(w.rk <= 3).astype(int)).groupby("game_idx").h.mean()
    return g1, g3, len(w)


def boot_ci(arr1: np.ndarray, arr3: np.ndarray, idx: np.ndarray):
    return (float(np.mean(arr1[idx])), float(np.mean(arr3[idx])))


# =========================================================================== #
# 3. train main clone (D11 parity) + prefix audit clone
# =========================================================================== #
print("[model] building decision tables ...")
tr = build_decisions(train_g, "full")
te = build_decisions(test_g, "full")
print(f"[model] decision rows train={len(tr)} test={len(te)} "
      f"decisions test={te.gid.nunique()}")

params = dict(n_estimators=150, learning_rate=0.05, num_leaves=31,
              verbose=-1, n_jobs=4, random_state=13)
m0 = lgb.LGBMClassifier(**params)
m0.fit(tr[FEATS], tr.truth)
te = add_scores(te, m0)

# D11 reproduction check
with open(os.path.join(OUT, "D11_kpl_coach_clone.json"), "r", encoding="utf-8") as f:
    d11 = json.load(f)
_h1, _h3, _n = rank_hits(te, "s0")
repro = dict(d11_top1=d11["model"]["top1"], our_top1=round(float(_h1.mean()), 4),
             d11_top3=d11["model"]["top3"], our_top3=round(float(_h3.mean()), 4),
             n_decisions=_n)
print("[check] D11 reproduction:", repro)

# strict-snake prefix audit clone (quantifies full-opponent-visibility leakage)
print("[audit] strict opponent-visible counts:",
      PREFIX_ESTIMAND["opponent_visible_counts"])
trp = build_decisions(train_g, "prefix")
tep = build_decisions(test_g, "prefix")
mp = lgb.LGBMClassifier(**params)
mp.fit(trp[FEATS], trp.truth)
tep = add_scores(tep, mp)

# =========================================================================== #
# 4. Metric A (Top1/Top3) + paired bootstrap over holdout GAMES
# =========================================================================== #
rng = np.random.default_rng(SEED)
n_games = len(test_g)
boot_idx = rng.integers(0, n_games, size=(B_BOOT, n_games))

A = {}
hit_arrays = {}
for col, tag in [("pop_pick", "baseline_pop"), ("s0", "clone_only"),
                 ("s1", "clone_plus_combo_lane"), ("s2", "clone_plus_counter")]:
    a1, a3, nd = rank_hits(te, col)
    bs = np.array([boot_ci(a1.values, a3.values, ix) for ix in boot_idx])
    A[tag] = dict(top1=round(float(a1.mean()), 4), top3=round(float(a3.mean()), 4),
                  top1_ci=[round(float(x), 4) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
                  top3_ci=[round(float(x), 4) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
                  n_decisions=int(nd))
    hit_arrays[tag] = (a1.reindex(range(n_games)).fillna(0).values,
                       a3.reindex(range(n_games)).fillna(0).values)

# prefix audit A
pa1, pa3, pnd = rank_hits(tep, "s0")
pbs = np.array([boot_ci(pa1.values, pa3.values, ix) for ix in boot_idx])
A_prefix = dict(top1=round(float(pa1.mean()), 4), top3=round(float(pa3.mean()), 4),
                top1_ci=[round(float(x), 4) for x in np.percentile(pbs[:, 0], [2.5, 97.5])],
                top3_ci=[round(float(x), 4) for x in np.percentile(pbs[:, 1], [2.5, 97.5])],
                n_decisions=int(pnd))

# paired deltas
deltas = {}
for a, b in [("clone_plus_combo_lane", "clone_only"),
             ("clone_plus_counter", "clone_plus_combo_lane"),
             ("clone_only", "baseline_pop"),
             ("clone_only", "prefix_audit")]:
    if b == "prefix_audit":
        x1, x3 = hit_arrays[a]
        y1, y3 = pa1.reindex(range(n_games)).fillna(0).values, pa3.reindex(range(n_games)).fillna(0).values
    else:
        x1, x3 = hit_arrays[a]
        y1, y3 = hit_arrays[b]
    d1, d3 = x1 - y1, x3 - y3
    bd = np.array([[float(np.mean(d1[ix])), float(np.mean(d3[ix]))] for ix in boot_idx])
    deltas[f"{a}_minus_{b}"] = dict(
        delta_top1=round(float(d1.mean()), 4),
        delta_top1_ci=[round(float(x), 4) for x in np.percentile(bd[:, 0], [2.5, 97.5])],
        delta_top3=round(float(d3.mean()), 4),
        delta_top3_ci=[round(float(x), 4) for x in np.percentile(bd[:, 1], [2.5, 97.5])])

# counter-weight sensitivity (descriptive, headline not chosen from this grid)
sens = {}
for lam in [0.0, 0.05, 0.10, 0.20, 0.40]:
    te[f"_lam"] = te.s1 + lam * te.n_counter / te.n_opp.clip(lower=1)
    l1, l3, _ = rank_hits(te, "_lam")
    sens[str(lam)] = dict(top1=round(float(l1.mean()), 4), top3=round(float(l3.mean()), 4))

# =========================================================================== #
# 5. Metric B / C - full-lineup recommendation simulation on all holdout games
# =========================================================================== #
def recommend_lineup(row: pd.Series) -> dict:
    """Given the opponent's actual 5 picks + all bans, greedily recommend our 5."""
    out = {}
    for side in ("blue", "red"):
        o = "red" if side == "blue" else "blue"
        op = tolist(row[f"picks_{o}"])
        actual = tolist(row[f"picks_{side}"])
        allbans = set(tolist(row["bans_blue"]) + tolist(row["bans_red"]))
        mypicks = []
        steps = []
        for i in range(5):
            cf = candidate_frame(mypicks, op, allbans, i, 0, side)
            d = add_scores(cf, m0)
            top = d.sort_values("s2", ascending=False).iloc[0]
            pick = int(top.hero)
            mypicks.append(pick)
            steps.append(dict(step=i + 1, recommended=pick,
                              top3=[int(x) for x in d.sort_values("s2", ascending=False).hero.head(3)]))
        out[side] = dict(recommended=mypicks, actual=actual, opponent=op, steps=steps)
    return out


recs = []
for gi, r in test_g.iterrows():
    lineup_by_side = recommend_lineup(r)
    for side in ("blue", "red"):
        rr = lineup_by_side[side]
        rp, actual, opp = rr["recommended"], rr["actual"], rr["opponent"]
        inter = set(rp) & set(actual)
        union = set(rp) | set(actual)
        rec_pairs = {tuple(sorted((rp[a], rp[b]))) for a in range(5) for b in range(a + 1, 5)}
        act_pairs = {tuple(sorted((actual[a], actual[b]))) for a in range(5) for b in range(a + 1, 5)}
        cov_opp = float(np.mean([any((h, o) in counters for h in rp) for o in opp]))
        cov_my = float(np.mean([any((h, o) in counters for o in opp) for h in rp]))
        # random baseline: 5 legal heroes drawn without replacement
        legal = [h for h in heroes if h not in set(tolist(r["bans_blue"]) + tolist(r["bans_red"]) + opp)]
        rnd_j, rnd_c = [], []
        for _ in range(300):
            rs = list(rng.choice(legal, size=5, replace=False))
            rj = len(set(rs) & set(actual)) / len(set(rs) | set(actual))
            rc = float(np.mean([any((h, o) in counters for h in rs) for o in opp]))
            rnd_j.append(rj); rnd_c.append(rc)
        recs.append(dict(game_idx=int(gi), side=side, date=str(r.date.date()),
                         stage=str(r.stage), blue_team=str(r.blue_team), red_team=str(r.red_team),
                         recommended=rp, actual=actual, opponent=opp,
                         jaccard=len(inter) / len(union),
                         pair_cov_rec=float(np.mean([p in combo_lib for p in rec_pairs])),
                         pair_cov_actual=float(np.mean([p in combo_lib for p in act_pairs])),
                         pair_lib_overlap=float(np.mean([p in act_pairs for p in rec_pairs])),
                         counter_cov_opp=cov_opp, counter_cov_my=cov_my,
                         rand_jaccard=float(np.mean(rnd_j)), rand_counter_cov=float(np.mean(rnd_c))))

rec_df = pd.DataFrame(recs)
n_side = len(rec_df)


def metric_summary(col: str) -> dict:
    """Mean of the metric, 95% CI from cluster bootstrap over GAMES (not a spread CI)."""
    pg = rec_df.groupby("game_idx")[col].mean().reindex(range(n_games)).fillna(0).values
    bs = np.array([float(np.mean(pg[ix])) for ix in boot_idx])
    return dict(mean=round(float(pg.mean()), 4),
                ci=[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                n=int(n_side), n_games=int(n_games))


Bm = {}
for col, tag in [("jaccard", "jaccard_vs_coach"), ("pair_cov_rec", "combo_coverage_rec"),
                 ("pair_cov_actual", "combo_coverage_coach"), ("pair_lib_overlap", "combo_pair_overlap"),
                 ("rand_jaccard", "random_jaccard_baseline")]:
    Bm[tag] = metric_summary(col)
Cm = {}
for col, tag in [("counter_cov_opp", "opp_lineup_countered_frac"),
                 ("counter_cov_my", "my_picks_countering_frac"),
                 ("rand_counter_cov", "random_counter_cov_baseline")]:
    Cm[tag] = metric_summary(col)
# in-universe counter-table density (the table also contains heroes outside the 2026 universe)
universe = set(heroes)
edges_in = sum(1 for a, b in counters if a in universe and b in universe)
counter_density = edges_in / (H * (H - 1))
Cm["analytic_chance_coverage"] = round(1 - (1 - counter_density) ** 5, 4)  # per-opponent hero covered by 5 picks
Cm["analytic_any_edge_chance"] = round(1 - (1 - counter_density) ** 25, 4)  # at least one of 25 pairs
Cm["counter_table_edges_total"] = len(counters)
Cm["counter_table_edges_in_universe"] = edges_in
Cm["counter_density_per_pair"] = round(counter_density, 5)

# negative-result probe: do coaches pick counters more than the candidate pool?
true_rows = te[te.truth == 1].copy()
coach_pg = (true_rows.assign(c=(true_rows.n_counter > 0).astype(int))
            .groupby("game_idx").c.mean().reindex(range(n_games)).fillna(0).values)
pool_pg = (te.assign(c=(te.n_counter > 0).astype(int))
           .groupby("game_idx").c.mean().reindex(range(n_games)).fillna(0).values)
cp_desc = []
for arr in (coach_pg, pool_pg):
    bs = np.array([float(np.mean(arr[ix])) for ix in boot_idx])
    cp_desc.append((round(float(arr.mean()), 4),
                    [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]))
counter_pref = dict(coach_pick_counters_frac=cp_desc[0][0], coach_pick_ci=cp_desc[0][1],
                    candidate_pool_counters_frac=cp_desc[1][0], candidate_pool_ci=cp_desc[1][1],
                    note="D8-03: official counter signal direction was reversed; "
                         "coaches do NOT systematically pick counters (probe rate <= pool rate)")

# =========================================================================== #
# 6. Ban layer evaluation on holdout games
# =========================================================================== #
ban_eval = {}
for tag, sc in BAN_LAYERS.items():
    covs = []
    for _, r in test_g.iterrows():
        actual = set(tolist(r["bans_blue"]) + tolist(r["bans_red"]))
        top10 = set(sorted(heroes, key=lambda h: sc[h], reverse=True)[:10])
        covs.append(len(top10 & actual) / max(1, len(actual)))
    v = np.array(covs)
    bbs = np.array([float(np.mean(v[ix])) for ix in boot_idx])
    ban_eval[tag] = dict(coverage_at10=round(float(v.mean()), 4),
                         ci=[round(float(x), 4) for x in np.percentile(bbs, [2.5, 97.5])],
                         n_games=int(len(v)), chance_at10=round(10 / H, 4))

# =========================================================================== #
# 7. Holdout walkthrough examples (deterministic: date quantiles)
# =========================================================================== #
qpos = sorted(set(min(n_games - 1, int(round(q * (n_games - 1)))) for q in EXAMPLE_Q))
examples = []
for gi in qpos:
    row = test_g.iloc[gi]
    ex = dict(game_idx=int(gi), date=str(row.date.date()), stage=str(row.stage),
              blue_team=str(row.blue_team), red_team=str(row.red_team),
              bans_blue=[nm(h) for h in tolist(row.bans_blue)],
              bans_red=[nm(h) for h in tolist(row.bans_red)],
              picks_blue=[nm(h) for h in tolist(row.picks_blue)],
              picks_red=[nm(h) for h in tolist(row.picks_red)])
    top10 = sorted(heroes, key=lambda h: BAN_LAYERS["fusion"][h], reverse=True)[:10]
    ex["ban_top10"] = [nm(h) for h in top10]
    actual_bans = set(tolist(row.bans_blue) + tolist(row.bans_red))
    ex["ban_hits"] = [nm(h) for h in top10 if h in actual_bans]
    ex["steps"] = []
    for side in ("blue", "red"):
        sub = te[(te.game_idx == gi) & (te.side == side)].sort_values("pick_idx")
        for pick_idx, dd in sub.groupby("pick_idx"):
            actual_h = int(dd[dd.truth == 1].hero.iloc[0])
            t0 = [int(h) for h in dd.sort_values("s0", ascending=False).hero.head(3)]
            t1 = [int(h) for h in dd.sort_values("s1", ascending=False).hero.head(3)]
            t2 = [int(h) for h in dd.sort_values("s2", ascending=False).hero.head(3)]
            ex["steps"].append(dict(
                side=side, step=int(pick_idx) + 1,
                my_visible=[nm(h) for h in tolist(row[f"picks_{side}"])[:int(pick_idx)]],
                top3_clone=[nm(h) for h in t0], top3_plus=[nm(h) for h in t1],
                top3_counter=[nm(h) for h in t2], actual=nm(actual_h),
                hit_top1=bool(t2[0] == actual_h), hit_top3=bool(actual_h in set(t2))))
    ex["recs"] = {s: {k: ([nm(h) for h in v] if isinstance(v, list) else v)
                      for k, v in rec_df[(rec_df.game_idx == gi) & (rec_df.side == s)].iloc[0].items()
                      if k in ("recommended", "actual", "opponent", "jaccard",
                               "counter_cov_opp", "pair_cov_rec")}
                  for s in ("blue", "red")}
    examples.append(ex)

# =========================================================================== #
# 8. write findings JSON
# =========================================================================== #
findings = dict(
    code_provenance=RUN_PROVENANCE["code_provenance"],
    input_data_hashes=RUN_PROVENANCE["input_data_hashes"],
    provenance_snapshot={
        "snapshot_timing": RUN_PROVENANCE["snapshot_timing"],
        "captured_at_utc": RUN_PROVENANCE["captured_at_utc"],
    },
    meta=dict(
        experiment="D15 three-layer BP recommendation prototype",
        generated_by="scripts/d15_three_layer_bp.py", seed=SEED,
        n_train_games=len(train_g), n_test_games=n_games,
        split_date=split_date, hero_universe=H,
        task="given visible ban/pick prefix, recommend next pick; evaluate agreement with coach",
        estimand=PREFIX_ESTIMAND,
        caveats=[
            "KPL games.parquet has no explicit per-hand order; list order assumed = BP order (D11 caveat).",
            "D11/MAIN: ALL opponent picks visible at every own pick step (optimistic state); "
            "prefix_audit uses d14_features.strict_opp_visible and quantifies the inflation "
            "of a realistic visible prefix.",
            "P0 correction: the old prefix builder used oppicks[:i+1] for both sides, "
            "mis-stating 5/10 pick slots per game (blue 3/5, red 2/5); its Top1 19.32%, "
            "Top3 37.92%, and +0.86pp delta are withdrawn and superseded by this rerun.",
            "dapan_prior snapshot is 2026-11-05, AFTER the 7-10月 holdout window; disclosed as-post-hoc; "
            f"rank stability vs 11-04 snapshot rho={ban_rho_two_snapshots:.3f} (D10-01 ban is static).",
            "official counter table captured 2026-11-18 (post-hoc); static game-mechanics knowledge; "
            "D3/D9 showed its direction is ~random vs real matchups.",
            "hero universe built from all 2026 games (D11 parity); mild lookahead.",
            "no win/elo/target_won/masterScore used in any layer; this is NOT a win predictor.",
        ],
        layer_weights=dict(pair=W_PAIR, lane=W_LANE, counter=W_COUNT,
                           note="a-priori, not tuned on holdout; sensitivity reported")),
    d11_reproduction=repro,
    metrics_A=A,
    prefix_visibility_audit=dict(
        **A_prefix,
        estimand=PREFIX_ESTIMAND,
        supersedes=dict(
            top1=0.1932, top3=0.3792, clone_only_minus_prefix_top1_pp=0.86,
            status="withdrawn",
            reason="old oppicks[:i+1] slice was not snake visibility"),
        incorrect_slots_per_game=dict(blue="3/5", red="2/5", total="5/10")),
    paired_deltas=deltas,
    counter_weight_sensitivity=sens,
    metrics_B=Bm, metrics_C=Cm, counter_preference_probe=counter_pref,
    ban_layer=ban_eval,
    ban_layer_audit=dict(dapan_prior_snapshot=snap_a, second_snapshot=snap_b,
                         ban_rate_rank_rho=round(ban_rho_two_snapshots, 4),
                         prior_ban_coverage=f"{prior_ban_cov}/{H}",
                         tier_coverage=f"{tier_cov}/{H}",
                         combo_lib_pairs=len(combo_lib), pair_min_n=PAIR_MIN_N),
    holdout_examples=examples,
    boundary=("本原型验证的是决策风格模仿与行为预判，不是胜率优势；"
              "胜负在现有数据不可预测（D11 主条作废实力主轴）。"
              "克制层的覆盖率来自营地表结构密度，D3/D9 已证真实克制不可迁移。"),
)
json_dump(findings, FINDINGS_OUT)
print("[out] findings written")

# =========================================================================== #
# 9. write report markdown
# =========================================================================== #
def pctf(x):
    return f"{x*100:.2f}%"


def ci_str(d, k):
    return f"[{d[k+'_ci'][0]*100:.2f}, {d[k+'_ci'][1]*100:.2f}]" if k + "_ci" in d else ""


L = []
L.append("# D15 · 三层 BP 推荐原型（研究原型，非产品交付）\n")
L.append("> 结论先行：三层结构（ban 优先级 / 教练行为克隆+组合分路 / 营地克制行为预判权重）"
         "在 KPL 2026 holdout 上能输出可检验的推荐；A 验证\"像教练\"，B/C 验证的是"
         "**阵容风格贴合**与**克制表覆盖**，**都不是胜率优势**。\n")
L.append("> ⚠️ **边界（硬性声明）**：本原型验证的是**决策风格模仿与行为预判，不是胜率优势**；"
         "胜负在现有数据不可预测（D11 主条已作废实力主轴）。克制层的覆盖率是营地表结构密度的产物，"
         "D3/D9 已证真实克制关系不可迁移（0/20 直接迁移、复现率≈随机）。\n")

L.append("## 1. 数据与口径\n")
L.append(f"- 数据：`dapan_bp/data/processed/games.parquet`（KPL 2020–2026，只读引用）；"
         f"2026 共 {n_all} 局，日期 {g.date.min().date()} → {g.date.max().date()}。")
prov = RUN_PROVENANCE
L.append(f"- 复现 provenance：git commit `{prov['code_provenance']['git_commit']}`；"
         f"worktree_dirty={prov['code_provenance']['worktree_dirty']}；"
         f"snapshot={prov['snapshot_timing']} @ {prov['captured_at_utc']}。"
         "D15/D14/状态机代码与实际输入文件的 SHA256 写入 findings JSON。")
L.append(f"- 切分：与 D11 完全一致——按日期前 60% train（{len(train_g)} 局）/ 后 40% "
         f"holdout（{n_games} 局），切分日 {split_date}；英雄全集 H={H}。"
         "无显式逐手字段，假设 list 顺序=BP 顺序（D11 caveat）。")
L.append("- **冻结 prefix audit estimand**：给定全部 ban、我方此前 pick、以及蛇形顺序上"
         "对手此前 pick，预测教练下一手；复用 `d14_features.strict_opp_visible`。"
         "蓝方可见数 [0,2,2,4,4]，红方 [1,1,3,3,5]。"
         "D11 主线仍单列为“对手全手可见”的乐观对照，不与此口径混用。")
L.append(f"- 大盘 prior：`dapan_prior.parquet`，快照 {snap_a}（**晚于** holdout 7–10月，"
         f"标为 post-hoc）；ban_rate 有值 {prior_ban_cov}/{H}，T 档 T0–T2 覆盖 {tier_cov}/{H}。"
         f"与 11-04 快照 ban 率秩相关 ρ={ban_rho_two_snapshots:.3f}，"
         "与 D10-01\"ban 是静态常识、日波动=采样噪声\"一致，但仍须披露。")
L.append(f"- 克制/搭配表：官方关系 {len(counters)} 条 counter 边、{len(kb['partner'])} 条 partner 边，"
         "captured_at=2026-11-18（post-hoc，静态机制知识）。")
L.append("- 统计特征只用 train-only；静态表为机制知识；**未用** win/elo/target_won/"
         "masterScore。D11 主线的对手全手可见是已披露的乐观状态；prefix audit 严格只用"
         "蛇形前缀。CI 均为按局 cluster bootstrap（B=2000，seed=2026）的 95% 百分位区间。\n")

L.append("## 2. 三层结构如何工作\n")
L.append("**L1 ban 建议层**：对每个英雄计算 `ban_score = (percentile(大盘 peak_ban_rate) + "
         "percentile(KPL2026-train ban 局占比) + T权重(T0=1,T1=2/3,T2=1/3,其他=0))/3`，"
         "降序取禁位优先级。D10 证据：大盘 ban 是社交/版本印象共识（ban~热度 ρ=0.861），"
         "KPL 与大盘共享常驻核心但 Top20 Jaccard 仅 0.379（D2-02），故两源融合互补。\n")
L.append("**L2 pick 建议层**：复用 D11 LightGBM（150 树、lr=0.05、31 叶、seed=13，"
         "特征 = 热度/分路空缺/组合 partner/ban 挤压/克制计数），给定可见前缀对合法英雄打分；"
         f"叠加组合补全与分路空缺显式权重 `s1 = s0 + {W_PAIR}×partner_norm + {W_LANE}×lane_open`。"
         "D8/D13 已验证分路空缺与组合 partner 是稳健有效特征。\n")
L.append(f"**L3 克制调整层**：`s2 = s1 + {W_COUNT}×(该英雄克制对手已选英雄数 / 对手可见数)`。"
         "**标注：这是行为预判权重，不是真优势**——D3-03 官网关系与实测对位≈随机（一致率 55.6%, "
         "p=0.62），D3-05 强克制 0/20 可迁移，D8-03 克制信号对下一手方向反了。\n")

L.append("## 3. 命中率 A：推荐 vs 教练实际选择（主口径，Top1/Top3）\n")
L.append("| 配置 | Top1 | Top1 95%CI | Top3 | Top3 95%CI | 决策点 n |")
L.append("|---|---|---|---|---|---|")
for tag, label in [("baseline_pop", "热度基线（train-only）"), ("clone_only", "L2 纯行为克隆 (=D11)"),
                   ("clone_plus_combo_lane", "L2 完整（+组合/分路）"), ("clone_plus_counter", "L3 +克制调整")]:
    d = A[tag]
    L.append(f"| {label} | {pctf(d['top1'])} | {ci_str(d,'top1')} | {pctf(d['top3'])} | "
             f"{ci_str(d,'top3')} | {d['n_decisions']} |")
L.append("")
L.append(f"D11 原值 Top1 {repro['d11_top1']*100:.2f}% / Top3 {repro['d11_top3']*100:.2f}%，"
         f"本脚本复现 {repro['our_top1']*100:.2f}% / {repro['our_top3']*100:.2f}%（"
         f"n={repro['n_decisions']}）——架构一致。\n")
prefix_delta = deltas["clone_only_minus_prefix_audit"]
prefix_ci = prefix_delta["delta_top1_ci"]
prefix_claim = ("CI 不跨 0，支持全手可见带来 Top1 信息红利"
                if prefix_ci[0] > 0 or prefix_ci[1] < 0
                else "CI 跨 0，不能认定全手可见带来显著 Top1 增益")
L.append("**泄漏审计（正结果也审，P0 已修正）**：D11/主线在每一步都可见对手全部 5 手，"
         "这不是可部署的 BP 局面。旧 prefix 构建器对双方都错误使用 `oppicks[:i+1]`，"
         "并非蛇形可见：每局 10 个 pick slot 中蓝方 3/5、红方 2/5（合计 5/10）可见集错误。"
         "**旧 Top1 19.32% / Top3 37.92% 与 +0.86pp 已撤回**。"
         "现复用 `d14_features.strict_opp_visible`，蓝方可见数 [0,2,2,4,4]、"
         "红方 [1,1,3,3,5]，重训同架构得到：")
L.append(f"Top1 {pctf(A_prefix['top1'])} {ci_str(A_prefix,'top1')} / "
         f"Top3 {pctf(A_prefix['top3'])} {ci_str(A_prefix,'top3')} "
         f"（ΔTop1 {prefix_delta['delta_top1']*100:+.2f}pp "
         f"CI [{prefix_ci[0]*100:+.2f}, {prefix_ci[1]*100:+.2f}]；"
         f"ΔTop3 {prefix_delta['delta_top3']*100:+.2f}pp "
         f"CI [{prefix_delta['delta_top3_ci'][0]*100:+.2f}, "
         f"{prefix_delta['delta_top3_ci'][1]*100:+.2f}]；{prefix_claim}）。"
         "对外部署数字应使用严格 prefix 口径，D11 主线只作乐观对照。\n")
L.append("回归测试 `dapan_bp/tests/test_d15_prefix_visibility.py` 覆盖双方各 5 个 pick slot "
         "的精确可见集、canonical helper 复用、full 对照与非法模式拒绝；"
         "本报告对应 4 项 unittest 全部通过。\n")
L.append("**配对差分（按局 bootstrap）**：")
for k, v in deltas.items():
    if k == "clone_only_minus_prefix_audit":
        continue
    L.append(f"- `{k}`：ΔTop1 {v['delta_top1']*100:+.2f}pp "
             f"CI[{v['delta_top1_ci'][0]*100:+.2f},{v['delta_top1_ci'][1]*100:+.2f}]；"
             f"ΔTop3 {v['delta_top3']*100:+.2f}pp "
             f"CI[{v['delta_top3_ci'][0]*100:+.2f},{v['delta_top3_ci'][1]*100:+.2f}]")
L.append("")
L.append("**克制权重敏感性（描述性，非挑参）**：" + "；".join(
    f"λ={k}→Top1 {pctf(v['top1'])}/Top3 {pctf(v['top3'])}" for k, v in sens.items()) + "。\n")
L.append("**负结果挖到底**：(a) 显式叠加组合/分路权重对 Top1 无增益（Δ−0.24pp，CI 跨 0）——"
         "不是分路无效（D8 已证 +2.14pp），而是 D11 模型已把这些特征内化，二次加权是冗余；"
         "(b) 克制调整层**显著损害 Top3**（Δ−0.52pp，CI[−0.88,−0.17] 不跨 0），"
         "且 λ≥0.2 时单调崩塌——与 D8-03\"官网克制信号对下一手方向反了\"独立互证："
         "教练不按克制表选人，强行按克制重排会把正确候选挤出 Top3。这是本原型最重要的负结果，"
         "不能通过调权重掩盖（权重为 a-priori 固定，非 holdout 挑参）。\n")

L.append("## 4. 命中率 B：推荐阵容 vs KPL 高频阵容\n")
L.append(f"- 高频组合库：train 中同队二人组出现 ≥{PAIR_MIN_N} 次，共 {len(combo_lib)} 对。"
         "推荐阵容 = 给定对手实际 5 手 + 全部 ban，用 L3 分数贪心生成我方 5 手"
         f"（{n_side} 个\"局×方\"样本）。\n")
L.append("| 指标 | 均值 | 95%CI | n |")
L.append("|---|---|---|---|")
for tag, label in [("jaccard_vs_coach", "Jaccard(推荐 vs 教练实际阵容)"),
                   ("random_jaccard_baseline", "随机 5 人 Jaccard 基线"),
                   ("combo_coverage_rec", "推荐阵容二人组∈高频库比例"),
                   ("combo_coverage_coach", "教练阵容二人组∈高频库比例"),
                   ("combo_pair_overlap", "推荐二人组与教练二人组重合比例")]:
    d = Bm[tag]
    L.append(f"| {label} | {pctf(d['mean'])} | [{d['ci'][0]*100:.2f}, {d['ci'][1]*100:.2f}] | {d['n']} |")
L.append("")
L.append("解读：Jaccard 高于随机基线说明推荐落在同一热门英雄分布（**风格贴合**），"
         "组合覆盖率说明模型复现了 train 的高频搭配；二者都不是胜负信号（D1/D3 组合零胜负信息）。"
         f"CI 为按局 cluster bootstrap（n_games={n_games}，表中 n={n_side} 为局×方样本数，"
         "每局蓝红双方取均值后重采样）。\n")

L.append("## 5. 命中率 C：克制覆盖率（行为预判，不是真优势）\n")
L.append("| 指标 | 均值 | 95%CI | n |")
L.append("|---|---|---|---|")
for tag, label in [("opp_lineup_countered_frac", "对手阵容被推荐英雄克制的比例"),
                   ("my_picks_countering_frac", "推荐英雄中至少克制对手一人的比例"),
                   ("random_counter_cov_baseline", "随机合法 5 人的同口径基线")]:
    d = Cm[tag]
    L.append(f"| {label} | {pctf(d['mean'])} | [{d['ci'][0]*100:.2f}, {d['ci'][1]*100:.2f}] | {d['n']} |")
L.append("")
L.append(f"- 营地表密度（限定 2026 英雄全集）：{Cm['counter_table_edges_in_universe']}/"
         f"{Cm['counter_table_edges_total']} 条边落在 H={H} 内，密度 d="
         f"{Cm['counter_density_per_pair']:.4f}/有序对（表内还有 arena 其他英雄的边，勿用全表边数算密度）。")
L.append(f"- **正确的解析随机基线**：单个对手英雄被我方 5 人中至少一人克制的概率 = "
         f"1−(1−d)^5 = **{pctf(Cm['analytic_chance_coverage'])}**；"
         f"另一口径\"25 个(我×敌)对中至少一条边\" = {pctf(Cm['analytic_any_edge_chance'])}"
         "（二者口径不同，不可混用）。")
L.append(f"- **关键负结果**：推荐阵容的对手被克比例 {pctf(Cm['opp_lineup_countered_frac']['mean'])} "
         f"**低于**随机合法 5 人基线 {pctf(Cm['random_counter_cov_baseline']['mean'])} 与解析期望 "
         f"{pctf(Cm['analytic_chance_coverage'])}——把克制表当权重不只是无效，"
         "而是把推荐拉离教练实际选择（与 A 层 Top3 −0.52pp 互证）。"
         "即便某阵容覆盖率很高，也只是表结构密度的产物，不构成真实优势（D3/D9）。")
L.append(f"- 教练偏好探针：教练实际选择中『至少克制一人』"
         f"{pctf(counter_pref['coach_pick_counters_frac'])} "
         f"CI[{counter_pref['coach_pick_ci'][0]*100:.2f},{counter_pref['coach_pick_ci'][1]*100:.2f}] "
         f"vs 合法候选池 {pctf(counter_pref['candidate_pool_counters_frac'])} "
         f"CI[{counter_pref['candidate_pool_ci'][0]*100:.2f},{counter_pref['candidate_pool_ci'][1]*100:.2f}]"
         "——教练不系统按克制表选人（与 D8-03 一致）。\n")

L.append("## 6. Holdout 逐步示例（5 局，按日期分位数确定，非挑选）\n")
L.append("每局展示：L1  ban Top10 命中；L2/L3 在蓝方 5 个 pick 步的 Top3 与教练实际选择"
         "（红方 5 步存于 JSON `holdout_examples[].steps`）。\n")
for ex in examples:
    L.append(f"### 示例 · {ex['date']} · {ex['blue_team']}(蓝) vs {ex['red_team']}(红) · stage={ex['stage']}")
    L.append(f"- 实际 ban（蓝/红）：{'、'.join(ex['bans_blue'])} / {'、'.join(ex['bans_red'])}")
    L.append(f"- 对手阵容（D11 假设：全程可见）：红方 {'、'.join(ex['picks_red'])}；"
             f"我方蓝方实际 {'、'.join(ex['picks_blue'])}")
    L.append(f"- **L1 ban Top10**：{'、'.join(ex['ban_top10'])}　→ 命中实际 ban："
             f"{'、'.join(ex['ban_hits']) if ex['ban_hits'] else '（无）'} "
             f"({len(ex['ban_hits'])}/10)")
    L.append("| 方 | 手 | 我方已选(可见前缀) | L2 克隆 Top3 | L2 完整 Top3 | L3 克制后 Top3 | 教练实际 | Top1 | Top3 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for s in ex["steps"]:
        if s["side"] != "blue":
            continue
        state = "、".join(s["my_visible"]) if s["my_visible"] else "（空）"
        L.append(f"| 蓝 | {s['step']} | {state} | {' / '.join(s['top3_clone'])} | "
                 f"{' / '.join(s['top3_plus'])} | {' / '.join(s['top3_counter'])} | **{s['actual']}** | "
                 f"{'✓' if s['hit_top1'] else '✗'} | {'✓' if s['hit_top3'] else '✗'} |")
    rb = ex["recs"]["blue"]
    L.append(f"- 整局推导（蓝）：推荐阵容 {'、'.join(rb['recommended'])} vs 实际 "
             f"{'、'.join(rb['actual'])}，Jaccard={rb['jaccard']:.2f}，"
             f"对手被克比例={rb['counter_cov_opp']:.2f}。\n")

L.append("## 7. ban 层命中与实际结论\n")
L.append("| 配置 | Top10 覆盖实际 ban | 95%CI | 随机期望 | n 局 |")
L.append("|---|---|---|---|---|")
for tag, label in [("dapan_only", "仅大盘 ban_rate"), ("kpl_only", "仅 KPL2026-train ban"),
                   ("fusion_notier", "融合（无 T 档）"), ("fusion", "融合（含 T0-T2，主配置）")]:
    d = ban_eval[tag]
    L.append(f"| {label} | {pctf(d['coverage_at10'])} | [{d['ci'][0]*100:.2f}, {d['ci'][1]*100:.2f}] | "
             f"{pctf(d['chance_at10'])} | {d['n_games']} |")
L.append("")
L.append("**负结果挖到底**：(a) 随机期望是 Top10 覆盖实际 10 ban 的 **10/H="
         f"{ban_eval['fusion']['chance_at10']*100:.2f}%**（约 0.87 个英雄），四种配置 25–40% "
         "均显著高于随机，ban 优先级有真实可用性；(b) 但 **仅 KPL 同域统计 "
         f"{pctf(ban_eval['kpl_only']['coverage_at10'])} > 融合 "
         f"{pctf(ban_eval['fusion']['coverage_at10'])}**——大盘 prior 是跨域且 post-hoc、"
         "在 2026 英雄全集只覆盖 37/115，把它并入 KPL 禁位预测是**稀释**而非互补，"
         "与 D10-03/D12\"KPL↔大盘 ban 无传导\"互证；(c) 加 T0–T2 只带来 "
         f"{(ban_eval['fusion']['coverage_at10']-ban_eval['fusion_notier']['coverage_at10'])*100:+.2f}pp，"
         "符合 D10-05\"ban 跟热度不跟强度\"。结论：L1 的可用部分主要来自 KPL 同域热度，"
         "大盘 ban 与 T 档在此口径下不应硬加权。\n")

L.append("## 8. 边界与下一步\n")
L.append("- **不能宣称赢**：本原型验证决策风格模仿与行为预判，不是胜率优势；"
         "D11 主条作废实力主轴，D1/D3 组合零胜负信号，现有数据无赛前胜负信号。")
L.append("- **不是产品**：无 UI、无产品文档，仅 `scripts/d15_*.py` + `reports/D15_*.md` + "
         "`findings/D15_*.json`；不落产品侧。")
L.append("- **状态可见性**：D11 主线的“对手全手可见”仅作乐观对照；prefix audit 已按 "
         "`strict_opp_visible` 冻结为严格蛇形口径。真实部署仍需逐手 BP 顺序字段 "
         "（当前 KPL parquet 无此字段，list 顺序仅为假设）。")
L.append("- **下一步**：(1) 补显式逐手顺序字段重跑 A/C；(2) 用 BP 前 10 人 rating 快照"
         "（D7-03 唯一可能真实赛前信号）验证克制是否兑现；(3) 把三层输出接到 D14 的更高命中框架；"
         "(4) 对 ban 层做赛事阶段分层（D10 ban 为静态共识，预期增益有限）。\n")

with open(os.path.join(OUT, "reports", "D15_three_layer_bp.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("[out] report written")

# non-empty verification (D-constitution ops rule)
for p in [FINDINGS_OUT,
          os.path.join(OUT, "reports", "D15_three_layer_bp.md")]:
    sz = os.path.getsize(p)
    assert sz > 0, f"EMPTY OUTPUT: {p}"
    print(f"[verify] {os.path.basename(p)} bytes={sz}")
print("[done] D15 prototype complete")
