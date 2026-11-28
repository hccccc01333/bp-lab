# -*- coding: utf-8 -*-
"""D3 Task 4 (focus): transferability of KPL combos and counters to dapan ranked games.
Labels: 可直接迁移 / 需条件 / 不可迁移, with explicit rules and rule holdout check.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from d3_common import (OUT, load_hero_kb, load_kpl_teams, load_fresh_labeled,
                       nm, combo_label, wilson, hero_marginals, json_dump,
                       _norm_name)

kb = load_hero_kb()
kpl = load_kpl_teams()
fresh = load_fresh_labeled()
kpl_recent = kpl[kpl.year >= 2025].copy()
LANES = ["对抗路", "打野", "中路", "发育路", "游走"]

combos_json = __import__("json").load(open(os.path.join(OUT, "findings", "D3_combos.json"), encoding="utf-8"))

# --------------------------------------------------------------------------- #
# same-lane matchup mining (oriented) -- local copy, no side effects
# --------------------------------------------------------------------------- #
def matchups(teams, min_n=1):
    t = teams.copy()
    t["game"] = t.game_id.str.rsplit("_", n=1).str[0]
    agg = defaultdict(lambda: [0, 0])
    for _, grp in t.groupby("game"):
        if len(grp) != 2:
            continue
        pb = {r.side: list(r.picks) for r in grp.itertuples(index=False)}
        wb = {r.side: int(r.win) for r in grp.itertuples(index=False)}
        if set(pb) != {"blue", "red"}:
            continue
        lanes = {}
        for side in ("blue", "red"):
            d = defaultdict(list)
            for h in pb[side]:
                ln = kb["lane_by_id"].get(h)
                if ln in LANES:
                    d[ln].append(h)
            lanes[side] = d
        for ln in LANES:
            a, b = lanes["blue"].get(ln, []), lanes["red"].get(ln, [])
            if len(a) != 1 or len(b) != 1:
                continue
            agg[(a[0], b[0])][0] += 1
            agg[(a[0], b[0])][1] += wb["blue"]
            agg[(b[0], a[0])][0] += 1
            agg[(b[0], a[0])][1] += 1 - wb["blue"]
    return {k: dict(n=v[0], wr=v[1] / v[0]) for k, v in agg.items() if v[0] >= min_n}


mu_kpl = matchups(kpl_recent, 20)
mu_fresh = matchups(fresh, 1)

# --------------------------------------------------------------------------- #
# 91m table (subject, opp, direction)
# --------------------------------------------------------------------------- #
txt = open(os.path.join(OUT, "reports", "91m_matchups.md"), encoding="utf-8").read()
e91 = {}
cur = None
for line in txt.splitlines():
    m = re.match(r"### ([^（]+)（", line)
    if m:
        cur = _norm_name(m.group(1))
        continue
    if not line.startswith("|") or cur is None:
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) != 6 or cells[0] == "好打" or set(cells[0]) <= set("- "):
        continue
    for ni, di in [(0, 1), (3, -1)]:
        opp = _norm_name(cells[ni])
        sid, oid = kb["id_by_name"].get(cur), kb["id_by_name"].get(opp)
        if sid and oid:
            e91[(sid, oid)] = dict(direction=di, n=int(cells[ni + 1]),
                                   wr=float(cells[ni + 2].rstrip("%")) / 100)

# --------------------------------------------------------------------------- #
# 1) Combo transferability
# --------------------------------------------------------------------------- #
marg_fresh = hero_marginals(fresh)

def pair_agg(df):
    """(a,b) -> [appearances, wins] over team-games containing the pair."""
    import itertools as _it
    d = defaultdict(lambda: [0, 0])
    for r in df.itertuples(index=False):
        for pr in _it.combinations(sorted(set(r.picks)), 2):
            d[pr][0] += 1
            d[pr][1] += int(r.win)
    return d

fresh_pairs = pair_agg(fresh)

# date split for holdout (first 50% dates = label window, second 50% = eval window)
dates = sorted(fresh.date.unique())
mid = dates[len(dates) // 2]
early, late = fresh[fresh.date < mid], fresh[fresh.date >= mid]
es, ls = pair_agg(early), pair_agg(late)

lib_recent = [v for v in combos_json["libraries"]["kpl_recent"]["combos"].values()
              if v["size"] == 2]
by_lift = sorted([v for v in lib_recent if v["n"] >= 40 and v["wr_shrink"] >= 0.55
                  and v["lift_member"] >= 0.02], key=lambda v: -v["lift_member"])[:40]
by_support = sorted(lib_recent, key=lambda v: -v["n"])[:40]
seen = set()
kpl_strong = []
for v in by_lift + by_support:
    k = tuple(v["ids"])
    if k not in seen:
        seen.add(k)
        kpl_strong.append(v)

combo_rows = []
for c in kpl_strong:
    ids = frozenset(c["ids"])
    pr = tuple(sorted(c["ids"]))
    ne, we_ = es.get(pr, [0, 0]); nl, wl_ = ls.get(pr, [0, 0])
    n_all, w_all = fresh_pairs.get(pr, [0, 0])
    lo, hi = wilson(w_all, n_all) if n_all else (np.nan, np.nan)
    lift_all = (w_all / n_all - float(np.mean([marg_fresh.get(i, 0.5) for i in ids]))) if n_all else np.nan
    diff = [kb["difficulty"].get(i, np.nan) for i in ids]
    avg_diff = float(np.nanmean(diff))
    partner = frozenset(c["ids"]) in kb["partner"]
    # rule (applied on full fresh sample; holdout check uses early/late)
    if n_all < 10:
        label, why = "不可迁移", "大盘几乎不出现(n<10)"
    elif lo > 0.5 and lift_all > 0 and (avg_diff <= 50 or partner):
        label, why = "可直接迁移", "大盘 n>=10, CI下界>0.5, lift>0, 难度可控/官方搭档"
    elif hi < 0.5 or lift_all < -0.03:
        label, why = "不可迁移", "大盘方向反转(CI上界<0.5 或 lift<-0.03)"
    else:
        label, why = "需条件", "样本或方向不明确/配合要求高"
    combo_rows.append(dict(
        label=combo_label(c["ids"], kb), kpl_n=c["n"], kpl_wr=c["wr"],
        kpl_lift=c["lift_member"], kpl_fdr=c.get("fdr05", False),
        fresh_n=n_all, fresh_wr=round(w_all / n_all, 4) if n_all else None,
        fresh_ci=[round(lo, 4), round(hi, 4)] if n_all else None,
        fresh_lift=round(lift_all, 4) if n_all else None,
        early_n=ne, early_wr=round(we_ / ne, 4) if ne else None,
        late_n=nl, late_wr=round(wl_ / nl, 4) if nl else None,
        avg_difficulty=round(avg_diff, 1), official_partner=partner,
        transfer=label, reason=why,
    ))

combo_counts = defaultdict(int)
for r in combo_rows:
    combo_counts[r["transfer"]] += 1
# holdout validation: label using early window only, check late window
holdout = defaultdict(list)
hold_rows = []
for c in kpl_strong:
    ids = frozenset(c["ids"])
    pr = tuple(sorted(c["ids"]))
    ne, we_ = es.get(pr, [0, 0]); nl, wl_ = ls.get(pr, [0, 0])
    if ne < 5 or nl < 5:
        continue
    wr_e = we_ / ne
    le = wr_e - float(np.mean([marg_fresh.get(i, 0.5) for i in ids]))
    avg_diff = float(np.nanmean([kb["difficulty"].get(i, np.nan) for i in ids]))
    partner = frozenset(c["ids"]) in kb["partner"]
    if wr_e > 0.5 and le > 0 and (avg_diff <= 50 or partner):
        lab = "可直接迁移"
    elif wr_e < 0.5 or le < -0.03:
        lab = "不可迁移"
    else:
        lab = "需条件"
    holdout[lab].append(wl_ / nl)
for lab, vals in holdout.items():
    hold_rows.append(dict(label=lab, n_combos=len(vals),
                          mean_late_wr=round(float(np.mean(vals)), 4),
                          late_wrs=[round(float(v), 4) for v in vals]))

# --------------------------------------------------------------------------- #
# 2) Counter transferability
# --------------------------------------------------------------------------- #
ctr_rows = []
for (a, b), v in mu_kpl.items():
    if v["n"] < 50 or v["wr"] < 0.55:
        continue
    e = e91.get((a, b)) or e91.get((b, a))
    d91 = None
    if e is not None:
        d91 = e["direction"] if e91.get((a, b)) else -e["direction"]
    f = mu_fresh.get((a, b))
    n_f = f["n"] if f else 0
    w_f = f["wr"] if f else np.nan
    dfresh = 1 if (f and w_f > 0.55) else -1 if (f and w_f < 0.45) else 0
    off = 1 if (a, b) in kb["counters"] else -1 if (b, a) in kb["counters"] else 0
    if d91 == 1 and dfresh == 1:
        label, why = "可直接迁移", "91m 与 fresh 同向复现"
    elif d91 == -1 or dfresh == -1:
        label, why = "不可迁移", "91m 或 fresh 方向相反"
    else:
        label, why = "需条件", "至少一个来源缺失或方向不明确"
    ctr_rows.append(dict(a=nm(a, kb), b=nm(b, kb), lane_a=kb["lane_by_id"].get(a),
                         kpl_n=v["n"], kpl_wr=round(v["wr"], 4),
                         n91=e["n"] if e else None, d91=d91,
                         fresh_n=n_f, fresh_wr=round(w_f, 4) if f else None,
                         fresh_dir=dfresh, official_dir=off,
                         transfer=label, reason=why))
ctr_rows.sort(key=lambda r: -r["kpl_wr"])
ctr_counts = defaultdict(int)
for r in ctr_rows:
    ctr_counts[r["transfer"]] += 1

# agreement rates
def rate(rows, key, want):
    vals = [r for r in rows if r[key] in want]
    ok = sum(1 for r in vals if r[key] == 1)
    return dict(n=len(vals), agree=ok, rate=round(ok / len(vals), 4) if vals else None)

agreement = dict(
    kpl_vs_91m=rate(ctr_rows, "d91", {1, -1}),
    kpl_vs_fresh=rate(ctr_rows, "fresh_dir", {1, -1}),
    kpl_vs_official=rate(ctr_rows, "official_dir", {1, -1}),
)

result = {
    "meta": {
        "focus": "D3.4 transferability of KPL combos/counters to ranked (peak) games",
        "kpl_window": "2025-2026 (3036 games); KPL combo/counter strength NOT Elo-adjusted",
        "fresh_window": "2026-10-18 -> 2026-11-19 (2976 games with TRUE team win)",
        "holdout": f"fresh split by date at {mid}: early={len(early)} games for labels, late={len(late)} games for check",
        "combo_rule": "n_dapan<10 -> 不可迁移; CI_lo>0.5 & lift>0 & (avg difficulty<=50 or official partner) -> 可直接迁移; "
                      "CI_hi<0.5 or lift<-0.03 -> 不可迁移; else 需条件",
        "counter_rule": "91m & fresh both same direction -> 可直接迁移; either opposite -> 不可迁移; else 需条件",
    },
    "combos": dict(n_strong=len(combo_rows), counts=dict(combo_counts), rows=combo_rows,
                   holdout=hold_rows),
    "counters": dict(n_strong=len(ctr_rows), counts=dict(ctr_counts), rows=ctr_rows,
                     agreement=agreement),
}
json_dump(result, os.path.join(OUT, "findings", "D3_transfer.json"))
print("strong KPL combos", len(combo_rows), dict(combo_counts))
print("holdout", hold_rows)
print("strong KPL counters", len(ctr_rows), dict(ctr_counts))
print("agreement", agreement)
