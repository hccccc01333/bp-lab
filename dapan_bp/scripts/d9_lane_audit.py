# -*- coding: utf-8 -*-
"""D9 Audit 1: lane-caliber pollution audit of D3's 91m matchup reproduction.

D3 used hero kpl_role (tournament position) as a proxy for dapan lane. This script
re-runs the exact reproduction test under 7 lane calibers and asks whether the
41.9% reproduction rises when a better-matched lane definition is used.

All source data read-only. Outputs -> dapan_bp/findings/D9_lane_audit.json and
a scratch summary text (cleaned at the end).
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from d3_common import OUT, KB, load_hero_kb, load_fresh_labeled, load_peak_teams, nm, wilson, binom_test_two_sided, json_dump, _norm_name

LANES = ["对抗路", "打野", "中路", "发育路", "游走"]
CODE2LANE = {"T": "对抗路", "J": "打野", "M": "中路", "S": "发育路", "A": "游走"}

kb = load_hero_kb()
roles = pd.read_csv(os.path.join(KB, "hero_roles_133.csv"))
lanes143 = pd.read_csv(os.path.join(KB, "hero_lanes_143.csv"))

# --------------------------------------------------------------------------- #
# parse 91m table (same parser as d3_counters.py)
# --------------------------------------------------------------------------- #
txt = open(os.path.join(OUT, "reports", "91m_matchups.md"), encoding="utf-8").read()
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
    if len(cells) != 6 or cells[0] == "好打" or set(cells[0]) <= set("- "):
        continue
    for side, ni, si, wi in [(0, 0, 1, 2), (1, 3, 4, 5)]:
        opp = _norm_name(cells[ni])
        try:
            n = int(cells[si])
            wr = float(cells[wi].strip().rstrip("%")) / 100.0
        except ValueError:
            continue
        sid, oid = kb["id_by_name"].get(cur_subject), kb["id_by_name"].get(opp)
        if sid is None or oid is None:
            continue
        entries91.append(dict(subject=sid, subject_name=cur_subject, lane=cur_lane,
                              opp=oid, opp_name=opp, n91=n, wr91=wr,
                              direction="good" if side == 0 else "hard"))
df91 = pd.DataFrame(entries91)

# --------------------------------------------------------------------------- #
# lane calibers: hero_id -> frozenset of allowed lanes
# --------------------------------------------------------------------------- #
def single_map(col):
    d = {}
    for _, r in roles.iterrows():
        if pd.notna(r.hero_id) and r[col] in LANES:
            d[int(r.hero_id)] = frozenset([r[col]])
    return d

def multi_from_roles():
    d = {}
    for _, r in roles.iterrows():
        if pd.isna(r.hero_id):
            continue
        s = {r["default_role"]} if r["default_role"] in LANES else set()
        if isinstance(r["alt_roles"], str):
            for a in r["alt_roles"].split("|"):
                if a in LANES:
                    s.add(a)
        if s:
            d[int(r.hero_id)] = frozenset(s)
    return d

def multi_from_lanes143():
    d = {}
    for _, r in lanes143.iterrows():
        if pd.isna(r.hero_id) or not isinstance(r["lanes"], str):
            continue
        s = {CODE2LANE[c] for c in r["lanes"].split("|") if c in CODE2LANE}
        if s:
            d[int(r.hero_id)] = frozenset(s)
    return d

def multi_from_table():
    d = defaultdict(set)
    for e in entries91:
        d[e["subject"]].add(e["lane"])
        d[e["opp"]].add(e["lane"])
    return {k: frozenset(v) for k, v in d.items()}

# exact D3 lane_by_id: kpl_role text overwritten by single-char lanes143 codes
lane_by_id_d3 = kb["lane_by_id"]
d3_map = {int(h): frozenset([l]) for h, l in lane_by_id_d3.items() if l in LANES}

# unambiguous subset under D3 map: kpl_role==default_role AND lanes143 single lane
# AND no alt_roles AND lanes143 lane agrees
unamb_heroes = set()
r_by_id = {int(r.hero_id): r for _, r in roles.iterrows() if pd.notna(r.hero_id)}
l143_by_id = {int(r.hero_id): r for _, r in lanes143.iterrows() if pd.notna(r.hero_id)}
for hid, r in r_by_id.items():
    if r["kpl_role"] != r["default_role"]:
        continue
    if isinstance(r["alt_roles"], str) and r["alt_roles"].strip():
        continue
    lr = l143_by_id.get(hid)
    if lr is None or not isinstance(lr["lanes"], str) or "|" in lr["lanes"]:
        continue
    if CODE2LANE.get(lr["lanes"]) != r["default_role"]:
        continue
    unamb_heroes.add(hid)

CALIBERS = {
    "d3_kpl_role_hybrid": d3_map,
    "kpl_role_pure": single_map("kpl_role"),
    "default_role": single_map("default_role"),
    "default_plus_alt_multi": multi_from_roles(),
    "lanes143_multi": multi_from_lanes143(),
    "table_lane_multi": multi_from_table(),
}
# unambiguous-filtered version uses the D3 map but only unambiguous heroes
d3_map_unamb = {h: v for h, v in d3_map.items() if h in unamb_heroes}

# --------------------------------------------------------------------------- #
# mine oriented matchups with an arbitrary lane map (set of allowed lanes)
# --------------------------------------------------------------------------- #
def mine_matchups(teams: pd.DataFrame, lmap: dict) -> dict:
    t = teams.copy()
    t["game"] = t.game_id.str.rsplit("_", n=1).str[0]
    oriented = defaultdict(lambda: [0, 0])
    for _, grp in t.groupby("game"):
        if len(grp) != 2:
            continue
        pbs = {r.side: list(r.picks) for r in grp.itertuples(index=False)}
        wbs = {r.side: int(r.win) for r in grp.itertuples(index=False)}
        if set(pbs) != {"blue", "red"}:
            continue
        lane_picks = {}
        for side in ("blue", "red"):
            d = defaultdict(list)
            for h in pbs[side]:
                for ln in lmap.get(h, ()):  # hero may occupy several lanes
                    d[ln].append(h)
            lane_picks[side] = d
        for ln in LANES:
            a_list = lane_picks["blue"].get(ln, [])
            b_list = lane_picks["red"].get(ln, [])
            if len(a_list) != 1 or len(b_list) != 1:
                continue
            a, b = a_list[0], b_list[0]
            wa = wbs["blue"]
            oriented[(a, b)][0] += 1
            oriented[(a, b)][1] += wa
            oriented[(b, a)][0] += 1
            oriented[(b, a)][1] += 1 - wa
    return {k: dict(n=v[0], wins=v[1], wr=v[1] / v[0]) for k, v in oriented.items() if v[0] > 0}


def cluster_ci(df):
    by = {s: g.reproduced.to_numpy(dtype=float) for s, g in df.groupby("subject")}
    subj = list(by)
    rng = np.random.default_rng(42)
    boot = np.empty(1000)
    for i in range(1000):
        pick = rng.integers(0, len(subj), size=len(subj))
        boot[i] = np.concatenate([by[subj[j]] for j in pick]).mean()
    return np.percentile(boot, [2.5, 97.5])


def validate(teams, lmap, label, restrict_heroes=None):
    mu = mine_matchups(teams, lmap)
    rows = []
    for e in entries91:
        s, o, lane = e["subject"], e["opp"], e["lane"]
        if restrict_heroes is not None:
            if s not in restrict_heroes or o not in restrict_heroes:
                continue
        if lane not in lmap.get(s, ()) or lane not in lmap.get(o, ()):
            continue
        v = mu.get((s, o))
        if v is None or v["n"] == 0:
            continue
        rows.append(dict(subject=e["subject_name"], opp=e["opp_name"], lane=lane,
                         n91=e["n91"], wr91=e["wr91"], direction=e["direction"],
                         n_dapan=v["n"], wr_dapan=round(v["wr"], 4),
                         reproduced=int((v["wr"] > 0.5) if e["direction"] == "good"
                                        else (v["wr"] < 0.5))))
    df = pd.DataFrame(rows)
    if df.empty:
        return dict(label=label, n_entries=0)
    ci = cluster_ci(df)
    rep = int(df.reproduced.sum())
    rho = stats.spearmanr(df.wr91, df.wr_dapan)
    exp = []
    for _, r in df.iterrows():
        n, p = int(r.n_dapan), float(r.wr91)
        if r.direction == "good":
            exp.append(float(stats.binom.sf(n // 2, n, p)))
        else:
            exp.append(float(stats.binom.cdf((n - 1) // 2, n, p)))
    good = df[df.direction == "good"]
    hard = df[df.direction == "hard"]
    return dict(
        label=label, n_entries=len(df), n_subjects=int(df.subject.nunique()),
        total_dapan_matchups=int(df.n_dapan.sum()),
        median_n_dapan=float(df.n_dapan.median()),
        reproduced=rep, rate=round(float(df.reproduced.mean()), 4),
        ci95=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
        p_vs_050=round(float(binom_test_two_sided(rep, len(df))), 6),
        good_n=len(good), good_rate=round(float(good.reproduced.mean()), 4) if len(good) else None,
        hard_n=len(hard), hard_rate=round(float(hard.reproduced.mean()), 4) if len(hard) else None,
        spearman_rho=round(float(rho.statistic), 4),
        expected_if_91m_true=round(float(np.mean(exp)), 4),
    )


fresh = load_fresh_labeled()
peak = load_peak_teams()
out = {
    "meta": {
        "task": "D9 Audit 1 lane-caliber pollution",
        "fresh_labeled_games": int(fresh.game_id.str.rsplit("_", n=1).str[0].nunique()),
        "fresh_window": str(fresh.date.min()) + " -> " + str(fresh.date.max()),
        "n_91m_entries_parsed": len(df91),
        "n_91m_subjects": int(df91.subject.nunique()),
        "n_unambiguous_heroes": len(unamb_heroes),
        "direction_def": "good: subject wr>0.5 in 91m; reproduced if dapan same-lane wr>0.5 (vice versa for hard)",
        "ci": "cluster bootstrap by subject hero, 1000 reps, seed 42",
    },
    "calibers": {},
}
for name, lmap in CALIBERS.items():
    out["calibers"][name] = validate(fresh, lmap, name)
out["calibers"]["d3_map_unambiguous_only"] = validate(fresh, d3_map_unamb, "d3 map, unambiguous heroes only", restrict_heroes=unamb_heroes)
out["calibers"]["default_role_peak_secondary"] = validate(peak, CALIBERS["default_role"], "default_role on peak 3061 games (secondary)")

json_dump(out, os.path.join(OUT, "findings", "D9_lane_audit.json"))

lines = ["D9 Audit1 - lane caliber reproduction (fresh labeled 2976):",
         "value = reproduction rate [CI] (n entries, p vs 0.5, exp if 91m true)"]
for name, d in out["calibers"].items():
    if d.get("n_entries", 0) == 0:
        lines.append(f"  {name:34s} n=0")
        continue
    lines.append(f"  {name:34s} rate={d['rate']:.4f} CI={d['ci95']} n={d['n_entries']} "
                 f"subj={d['n_subjects']} p={d['p_vs_050']} exp={d['expected_if_91m_true']} "
                 f"good={d['good_rate']}({d['good_n']}) hard={d['hard_rate']}({d['hard_n']}) rho={d['spearman_rho']}")
with open(os.path.join(OUT, "reports", "d9_lane_scratch.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
