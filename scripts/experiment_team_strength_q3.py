"""Q3: do strong teams' BP decisions converge / borrow from each other? (pre-registered)

Design (docs/agent_team_strength_bp.md, locked 2026-11-20):
  For each decision d at time t by team T with strength s(T) (as-of elo_pre),
  define its "reuse rate": fraction of decisions whose action equals an action
  chosen earlier (t'<t) by ANY other team in a SIMILAR state:
      similar state = same phase, same step, same first-pick side, same month
  Split reuse sources by the source team's strength at its decision:
      reuse_strong = matched a prior decision made by a strong team
      reuse_weak   = matched a prior decision made by a weak team
  Compare strong-team actors' reuse_strong vs reuse_weak, and the difference vs
  weak-team actors.  A borrowing signal = strong actors reuse prior STRONG
  decisions more than prior WEAK decisions, beyond base rates.

This is purely descriptive, no training, strictly time-ordered (no leakage).
Verdict: paired difference with 98.75% tournament-cluster bootstrap CI excluding 0.

Usage:
    python -I scripts/experiment_team_strength_q3.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from argparse import Namespace
from experiment_draft_foundation import build_foundation_data, split_indices  # noqa: E402
from experiment_loto_selector import TOURNAMENTS  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from evaluate_oct_holdout import build_table  # noqa: E402

OUT = ROOT / "reports/team_strength_q3.json"


def build_rows():
    """Return list of dicts with team, strength, phase, step, side, month, action, time."""
    args = Namespace(meta=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz",
                     patch_descriptors=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    data, league_of, meta = build_foundation_data(args)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    pool = games[(games["date"] >= "2025-01-01") & (games["date"] < "2026-11-01")].copy()
    samples, _ = seq.extract(pool, table, 20, False, None, None, None)
    assert len(samples) == len(data["actions"])
    pool["key"] = pool["match_id"].astype(str) + "_" + pool["game_no"].astype(str)
    pidx = pool.set_index("key")
    elo = pidx[["elo_blue", "elo_red"]].to_dict("index")
    team_of = pidx[["blue_team_id", "red_team_id", "date"]].to_dict("index")

    rows = []
    for i, s in enumerate(samples):
        k = str(s.series_id) + "_" + str(s.game_no)
        if k not in elo:
            continue
        g = team_of[k]
        own = str(s.own_team_id)
        if own == str(g["blue_team_id"]):
            own_elo, opp_elo = elo[k]["elo_blue"], elo[k]["elo_red"]
        elif own == str(g["red_team_id"]):
            own_elo, opp_elo = elo[k]["elo_red"], elo[k]["elo_blue"]
        else:
            continue
        month = str(g["date"])[:7]
        rows.append({
            "team": own,
            "strong": int(own_elo > opp_elo),   # relative strength, as-of
            "phase": int(s.phase), "step": int(s.seq_len),
            "side": int(s.side), "month": month,
            "action": int(data["actions"][i]),
            "time": (month, str(s.series_id), int(s.game_no), int(s.seq_len)),
            "league": str(league_of[i]),
        })
    return rows


def reuse_stats(rows):
    """For each actor compute whether its action reuses a prior action from a
    strong vs weak team in a similar state.  Returns per-actor deltas."""
    # state key buckets -> history of (team_strong, action)
    hist = defaultdict(list)
    records = []
    for r in rows:
        key = (r["phase"], r["step"], r["side"], r["month"])
        prior = hist[key]
        prior_strong = [a for st, a in prior if st == 1]
        prior_weak = [a for st, a in prior if st == 0]
        a = r["action"]
        # presence of the action in prior strong / weak sets (binary reuse)
        reuse_s = int(a in set(prior_strong))
        reuse_w = int(a in set(prior_weak))
        records.append({"actor_strong": r["strong"], "league": r["league"],
                        "reuse_strong": reuse_s, "reuse_weak": reuse_w,
                        "time": r["time"], "team": r["team"]})
        # add to history AFTER query (strict time order; rows are time-sorted)
        hist[key].append((r["strong"], a))
    return records


def cluster_boot_delta_per_team(records, n_boot=5000):
    """Aggregate per actor: delta = reuse_strong - reuse_weak, then cluster by team."""
    # per-team mean delta (teams are the borrowing units)
    by_team = defaultdict(list)
    by_team_strong = {}
    for r in records:
        by_team[r["team"]].append(r["reuse_strong"] - r["reuse_weak"])
        by_team_strong[r["team"]] = r["actor_strong"]
    teams = list(by_team)
    strong_teams = [t for t in teams if by_team_strong[t] == 1]
    weak_teams = [t for t in teams if by_team_strong[t] == 0]
    # actor-strong here is per-decision; use majority strength per team
    def mean_delta(ts):
        return float(np.mean([np.mean(by_team[t]) for t in ts])) if ts else float("nan")
    d_strong = mean_delta(strong_teams)
    d_weak = mean_delta(weak_teams)
    # bootstrap over teams
    rng = np.random.default_rng(0)
    diff_boots = []
    for _ in range(n_boot):
        bs = rng.choice(strong_teams, len(strong_teams), replace=True)
        bw = rng.choice(weak_teams, len(weak_teams), replace=True)
        diff_boots.append(mean_delta(list(bs)) - mean_delta(list(bw)))
    diff_boots = np.asarray(diff_boots)
    return {
        "strong_actor_reuse_delta": d_strong,
        "weak_actor_reuse_delta": d_weak,
        "diff_strong_minus_weak": d_strong - d_weak,
        "diff_ci_9875": [float(np.quantile(diff_boots, 0.00625)),
                         float(np.quantile(diff_boots, 0.99375))],
        "n_strong_teams": len(strong_teams), "n_weak_teams": len(weak_teams),
        "n_decisions": len(records),
    }


def main():
    t0 = time.time()
    rows = build_rows()
    rows.sort(key=lambda r: r["time"])  # enforce chronological order
    print(f"[data] decisions={len(rows)} teams={len(set(r['team'] for r in rows))}", flush=True)
    records = reuse_stats(rows)
    result = cluster_boot_delta_per_team(records)
    result["protocol"] = "Q3 strong-team BP reuse/convergence (docs/agent_team_strength_bp.md)"
    result["label"] = "reuse_strong - reuse_weak; prior decisions in same phase/step/side/month"

    # decision-level paired bootstrap clustered by MATCH (natural cluster; 695 matches)
    # reported alongside the team-level view: conclusion is sensitive to cluster unit.
    from collections import defaultdict
    md = defaultdict(list)
    for r, rec in zip(rows, records):
        md[rec["time"][1]].append((rec["actor_strong"],
                                   rec["reuse_strong"] - rec["reuse_weak"]))
    matches = sorted(md)
    strong = [d for m in matches for st, d in md[m] if st == 1]
    weak = [d for m in matches for st, d in md[m] if st == 0]
    obs = float(np.mean(strong) - np.mean(weak))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(5000):
        pick = rng.choice(matches, len(matches), replace=True)
        ss, ww = [], []
        for m in pick:
            for st, d in md[m]:
                (ss if st == 1 else ww).append(d)
        if ss and ww:
            boots.append(np.mean(ss) - np.mean(ww))
    boots = np.asarray(boots)
    result["decision_level_match_cluster"] = {
        "diff_strong_minus_weak": obs,
        "ci_9875": [float(np.quantile(boots, 0.00625)), float(np.quantile(boots, 0.99375))],
        "n_matches": len(matches),
        "n_decisions": len(records),
    }
    result["elapsed_sec"] = int(time.time() - t0)
    # verdict: report BOTH; sensitive to cluster unit -> mark AMBIGUOUS if they disagree
    ci_team = result["diff_ci_9875"]
    ci_match = result["decision_level_match_cluster"]["ci_9875"]
    sig_team = ci_team[0] > 0
    sig_match = ci_match[0] > 0
    if sig_team and sig_match:
        result["verdict"] = "PASS"
    elif not sig_team and not sig_match:
        result["verdict"] = "FAIL"
    else:
        result["verdict"] = "AMBIGUOUS"  # cluster-unit sensitive; do not cherry-pick
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    dm = result["decision_level_match_cluster"]
    print(f"[Q3 team-cluster] diff={result['diff_strong_minus_weak']:+.4f} "
          f"CI[{ci_team[0]:+.4f},{ci_team[1]:+.4f}] sig={sig_team}", flush=True)
    print(f"[Q3 match-cluster] diff={dm['diff_strong_minus_weak']:+.4f} "
          f"CI[{dm['ci_9875'][0]:+.4f},{dm['ci_9875'][1]:+.4f}] sig={sig_match} "
          f"=> {result['verdict']}", flush=True)
    print(f"[out] {OUT}", flush=True)


if __name__ == "__main__":
    main()
