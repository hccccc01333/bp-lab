# -*- coding: utf-8 -*-
"""D3 Task 3+5: KPL same-lane counters, official KB cross-validation,
91m matchup-table direction validation on fresh dapan games."""
from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from d3_common import (OUT, KB, load_hero_kb, load_kpl_teams, load_fresh_labeled,
                       load_peak_teams, nm, wilson, binom_test_two_sided,
                       json_dump, _norm_name)

kb = load_hero_kb()
lane_by_id = kb["lane_by_id"]
LANES = ["对抗路", "打野", "中路", "发育路", "游走"]

# --------------------------------------------------------------------------- #
# Parse 91m table
# --------------------------------------------------------------------------- #
path91 = os.path.join(OUT, "reports", "91m_matchups.md")
txt = open(path91, encoding="utf-8").read()
entries91 = []
cur_subject, cur_lane = None, None
for line in txt.splitlines():
    m = re.match(r"### ([^（]+)（([^，]+)，", line)
    if m:
        cur_subject = _norm_name(m.group(1))
        cur_lane = m.group(2).strip()
        continue
    if not line.startswith("|") or cur_subject is None:
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) != 6 or cells[0] in {"好打"} or set(cells[0]) <= set("- "):
        continue
    for side, nm_i, n_i, wr_i in [(0, 0, 1, 2), (1, 3, 4, 5)]:
        opp = _norm_name(cells[nm_i])
        try:
            n = int(cells[n_i])
            wr = float(cells[wr_i].strip().rstrip("%")) / 100.0
        except ValueError:
            continue
        sid, oid = kb["id_by_name"].get(cur_subject), kb["id_by_name"].get(opp)
        if sid is None or oid is None:
            continue
        entries91.append(dict(subject=sid, subject_name=cur_subject, lane=cur_lane,
                              opp=oid, opp_name=opp, n91=n, wr91=wr,
                              direction="good" if side == 0 else "hard"))

df91 = pd.DataFrame(entries91)
result = {
    "meta": {
        "sources": "91m_matchups.md (巅峰千强同分路, n>=200); games.parquet (KPL); "
                   "peak_bp_fresh.parquet (fresh); player_bp_peak.parquet (secondary)",
        "n_91m_entries": len(df91),
        "n_91m_subjects": int(df91.subject.nunique()),
        "n_kpl_games": 9857,
        "n_fresh_games": 2976,
        "label_warning": "fresh uses TRUE team win via join to player_bp_peak.winCamp; raw target_won is game-level",
        "n_peak_games_secondary": 3061,
        "lane_assignment": "hero kpl_role from hero_roles_133.csv (+ hero_lanes_143 for 元流之子 forms); "
                           "no explicit lane in pick data -> approximation",
        "direction_def": "good: subject win rate vs opp >50%; hard: <50% (91m table)",
    }
}

# --------------------------------------------------------------------------- #
# Mine same-lane matchups from a team-game table
# --------------------------------------------------------------------------- #
def mine_matchups_gamelevel(teams: pd.DataFrame, min_n: int = 20) -> dict:
    """Build oriented (a,b) counts from games: both sides' picks joined on game_id prefix."""
    t = teams.copy()
    t["game"] = t.game_id.str.rsplit("_", n=1).str[0]
    oriented: dict[tuple, list] = defaultdict(lambda: [0, 0])
    for _, grp in t.groupby("game"):
        if len(grp) != 2:
            continue
        picks_by_side = {r.side: list(r.picks) for r in grp.itertuples(index=False)}
        wins_by_side = {r.side: int(r.win) for r in grp.itertuples(index=False)}
        if set(picks_by_side) != {"blue", "red"}:
            continue
        lanes = {}
        for side in ("blue", "red"):
            d = defaultdict(list)
            for h in picks_by_side[side]:
                ln = lane_by_id.get(h)
                if ln in LANES:
                    d[ln].append(h)
            lanes[side] = d
        for ln in LANES:
            a_list, b_list = lanes["blue"].get(ln, []), lanes["red"].get(ln, [])
            if len(a_list) != 1 or len(b_list) != 1:
                continue
            a, b = a_list[0], b_list[0]
            wa = wins_by_side["blue"]
            oriented[(a, b)][0] += 1
            oriented[(a, b)][1] += wa
            oriented[(b, a)][0] += 1
            oriented[(b, a)][1] += 1 - wa
    out = {}
    for (a, b), (n, w) in oriented.items():
        if n < min_n:
            continue
        lo, hi = wilson(w, n)
        out[(a, b)] = dict(a=a, b=b, a_name=nm(a, kb), b_name=nm(b, kb), n=n, wins=w,
                           wr=w / n, ci=[lo, hi],
                           p=binom_test_two_sided(w, n))
    return out


kpl = load_kpl_teams()
fresh = load_fresh_labeled()
peak = load_peak_teams()
mu_kpl = mine_matchups_gamelevel(kpl, min_n=20)
mu_fresh = mine_matchups_gamelevel(fresh, min_n=10)

# unsorted KPL matchup table with direction
kpl_pairs = {}
for (a, b), v in mu_kpl.items():
    key = tuple(sorted((a, b)))
    prev = kpl_pairs.get(key)
    if prev is None or v["n"] > prev["n"]:
        kpl_pairs[key] = v
result["kpl_matchups"] = dict(
    n_oriented_pairs_n20=len(mu_kpl),
    n_unsorted_pairs=len(kpl_pairs),
    top_by_support=[v for v in sorted(kpl_pairs.values(), key=lambda x: -x["n"])[:40]],
    top_by_wr=[v for v in sorted(kpl_pairs.values(), key=lambda x: -x["wr"])[:40]],
    all_n30=[v for v in mu_kpl.values() if v["n"] >= 30],
)

# --------------------------------------------------------------------------- #
# Official KB consistency
# --------------------------------------------------------------------------- #
def official_dir(a, b):
    if (a, b) in kb["counters"]:
        return 1     # a counters b
    if (b, a) in kb["counters"]:
        return -1
    return 0

def check_consistency(pairs, name=""):
    rows = []
    for (a, b), v in pairs.items():
        od = official_dir(a, b)
        if od == 0:
            continue
        kd = 1 if v["wr"] > 0.5 else -1 if v["wr"] < 0.5 else 0
        if kd == 0:   # exact tie has no direction; exclude from agreement rate
            continue
        rows.append(dict(a=v["a_name"], b=v["b_name"], n=v["n"], wr=round(v["wr"], 4),
                         kpl_dir=kd, official_dir=od, agree=int(kd == od)))
    agree = sum(r["agree"] for r in rows)
    n = len(rows)
    p = binom_test_two_sided(agree, n) if n else None
    ci = wilson(agree, n) if n else (None, None)
    return dict(name=name, n_covered=n, n_agree=agree,
                rate=round(agree / n, 4) if n else None,
                ci95=[round(x, 4) if x is not None else None for x in ci],
                p_vs_050=round(p, 6) if p is not None else None, rows=rows)

result["official_consistency"] = {
    "kpl_matchups": check_consistency(mu_kpl, "KPL same-lane matchups n>=20 vs official counters"),
    "kpl_frequent": check_consistency({k: v for k, v in mu_kpl.items() if v["n"] >= 50},
                                      "KPL matchups n>=50"),
}

# --------------------------------------------------------------------------- #
# 91m table direction validation on independent dapan games
# --------------------------------------------------------------------------- #
def matchup_stats(teams: pd.DataFrame) -> dict:
    """oriented counts from all games, no min_n filter (aggregate small entries)."""
    return mine_matchups_gamelevel(teams, min_n=1)


def validate91(teams: pd.DataFrame, label: str, lane_restrict: bool = True) -> dict:
    mu = matchup_stats(teams)
    rows = []
    for e in entries91:
        if lane_restrict:
            la = lane_by_id.get(e["subject"])
            lb = lane_by_id.get(e["opp"])
            if la != e["lane"] or lb != e["lane"]:
                continue
        v = mu.get((e["subject"], e["opp"]))
        if v is None or v["n"] == 0:
            continue
        rows.append(dict(subject=e["subject_name"], opp=e["opp_name"], lane=e["lane"],
                         n91=e["n91"], wr91=e["wr91"], direction=e["direction"],
                         n_dapan=v["n"], wr_dapan=round(v["wr"], 4),
                         reproduced=int((v["wr"] > 0.5) if e["direction"] == "good"
                                        else (v["wr"] < 0.5))))
    df = pd.DataFrame(rows)
    if df.empty:
        return dict(label=label, n_entries=0)
    rep_good = df[df.direction == "good"]
    rep_hard = df[df.direction == "hard"]
    # cluster bootstrap by subject hero for CI of reproduction rate (numpy, fast)
    by_subject = {s: g.reproduced.to_numpy(dtype=float) for s, g in df.groupby("subject")}
    subj = list(by_subject)
    rng = np.random.default_rng(42)
    boot = np.empty(1000)
    for i in range(1000):
        pick = rng.integers(0, len(subj), size=len(subj))
        boot[i] = np.concatenate([by_subject[subj[j]] for j in pick]).mean()
    ci = np.percentile(boot, [2.5, 97.5])
    corr = stats.spearmanr(df.wr91, df.wr_dapan)
    # power analysis: expected reproduction IF the true win prob equals the 91m win rate
    exp = []
    for _, r in df.iterrows():
        n, p = int(r.n_dapan), float(r.wr91)
        if r.direction == "good":
            exp.append(float(stats.binom.sf(n // 2, n, p)))
        else:
            exp.append(float(stats.binom.cdf((n - 1) // 2, n, p)))
    expected_rate = float(np.mean(exp))
    return dict(
        expected_repro_if_91m_true=round(expected_rate, 4),
        observed_minus_expected=round(float(df.reproduced.mean()) - expected_rate, 4),
        median_n_dapan_per_entry=float(df.n_dapan.median()),
        label=label, n_entries=len(df), n_subjects=int(df.subject.nunique()),
        total_dapan_matchups=int(df.n_dapan.sum()),
        reproduced=int(df.reproduced.sum()), rate=round(float(df.reproduced.mean()), 4),
        ci95_cluster=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
        p_vs_050=round(float(binom_test_two_sided(int(df.reproduced.sum()), len(df))), 8),
        good_n=len(rep_good), good_rate=round(float(rep_good.reproduced.mean()), 4) if len(rep_good) else None,
        good_mean_wr=round(float(rep_good.wr_dapan.mean()), 4) if len(rep_good) else None,
        hard_n=len(rep_hard), hard_rate=round(float(rep_hard.reproduced.mean()), 4) if len(rep_hard) else None,
        hard_mean_wr=round(float(rep_hard.wr_dapan.mean()), 4) if len(rep_hard) else None,
        spearman_rho=round(float(corr.statistic), 4), spearman_p=round(float(corr.pvalue), 8),
        rows_sample=df.sort_values("n91", ascending=False).head(40).to_dict("records"),
    )

result["validate91"] = {
    "fresh": validate91(fresh, "peak_bp_fresh labeled 2976 games"),
    "peak_secondary": validate91(peak, "player_bp_peak 3061 games (secondary)"),
}

# 91m vs official for reference
def consistency91(df):
    rows = []
    for e in entries91:
        od = official_dir(e["subject"], e["opp"])
        if od == 0:
            continue
        d = 1 if e["direction"] == "good" else -1
        rows.append(int(d == od))
    n = len(rows)
    return dict(n=n, rate=round(sum(rows) / n, 4) if n else None,
                p=round(float(binom_test_two_sided(sum(rows), n)), 8) if n else None)

result["validate91"]["official_consistency"] = consistency91(df91)

json_dump(result, os.path.join(OUT, "findings", "D3_counters.json"))
print("91m entries", len(df91), "subjects", df91.subject.nunique())
print("KPL matchup pairs n>=20", len(kpl_pairs))
print("official consistency KPL:", {k: v for k, v in result["official_consistency"].items() if k != "kpl_matchups"})
for k in ["fresh", "peak_secondary"]:
    d = result["validate91"][k]
    print(k, {kk: vv for kk, vv in d.items() if kk != "rows_sample"})
print("91m vs official", result["validate91"]["official_consistency"])
