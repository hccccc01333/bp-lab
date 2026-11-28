# -*- coding: utf-8 -*-
"""D3 Task 1+2: KPL combo library and dapan (peak_bp_fresh) combo library."""
from __future__ import annotations

import itertools
import os
import numpy as np
import pandas as pd
from scipy import stats

from d3_common import (BASE, OUT, load_hero_kb, load_kpl_teams, load_fresh_labeled,
                       mine_combos, hero_marginals, combo_label, nm, bh_fdr,
                       binom_test_two_sided, wilson, json_dump)

kb = load_hero_kb()
kpl = load_kpl_teams()
kpl_recent = kpl[kpl.year >= 2025].copy()
fresh = load_fresh_labeled()  # TRUE team win via join to player_bp_peak winCamp

result = {
    "meta": {
        "data": "games.parquet (KPL, read-only copy) + peak_bp_fresh.parquet JOIN player_bp_peak for TRUE team win",
        "label_warning": "peak_bp_fresh.target_won is GAME-level source-player win (same on both teams); "
                         "only 2976/4688 games can be labeled by joining (gameSeq,gameSvr,relaySvr) "
                         "to player_bp_peak.winCamp. Earlier peak_strong_combos.md used target_won as team win -> INVALID.",
        "kpl_games": int(kpl.game_id.str.rsplit("_", n=1).str[0].nunique()),
        "kpl_team_games": int(len(kpl)),
        "kpl_recent_games": int(kpl_recent.game_id.str.rsplit("_", n=1).str[0].nunique()),
        "kpl_recent_years": "2025-2026",
        "fresh_games": int(fresh.game_id.str.rsplit('_', n=1).str[0].nunique()),
        "fresh_team_games": int(len(fresh)),
        "fresh_window": "2026-10-18 -> 2026-11-19",
        "unit": "team-game; combo = unordered hero set within same team 5 picks",
        "win": "KPL: blue_win mapped to team; fresh: target_won per team",
    }
}


def enrich(combo: dict, teams: pd.DataFrame, kb) -> dict:
    ids = tuple(combo["ids"])
    return dict(
        ids=list(ids), label=combo_label(ids, kb), size=combo["size"],
        n=combo["n"], wins=combo["wins"], wr=round(combo["wr"], 4),
        ci95=[round(combo["ci_lo"], 4), round(combo["ci_hi"], 4)],
        wr_shrink=round(combo["wr_shrink"], 4),
        support=round(combo["support"], 5),
        lift_base=round(combo["lift_base"], 4),
        lift_member=round(combo["lift_member"], 4),
        member_mean=round(combo["member_mean"], 4),
        p_vs_050=round(binom_test_two_sided(combo["wins"], combo["n"]), 6),
        lanes=[kb["lane_by_id"].get(i) for i in ids],
        difficulty=[kb["difficulty"].get(i) for i in ids],
        official_partner=frozenset(ids) in kb["partner"],
    )


def library(teams: pd.DataFrame, sizes, min_n: int, name: str) -> dict:
    marg = hero_marginals(teams)
    combos = mine_combos(teams, sizes=sizes, min_n=min_n, marginal=marg)
    enriched = {f"{sz}:" + "+".join(map(str, ids)): enrich(c, teams, kb)
                for (sz, ids), c in combos.items()}
    # BH-FDR over all pairs (win rate != 0.5)
    pair_keys = [k for k in enriched if k.startswith("2:")]
    pvals = np.array([enriched[k]["p_vs_050"] for k in pair_keys])
    passed = bh_fdr(pvals, alpha=0.05) if len(pvals) else np.array([], dtype=bool)
    for k, ok in zip(pair_keys, passed):
        enriched[k]["fdr05"] = bool(ok)
    return dict(
        name=name, n_team_games=len(teams), n_pairs=len(pair_keys),
        n_triples=sum(1 for k in enriched if k.startswith("3:")),
        n_pairs_fdr05=int(passed.sum()) if len(passed) else 0,
        combos=enriched,
    )


kpl_all = library(kpl, (2, 3), 30, "KPL 2020-2026")
kpl_rec = library(kpl_recent, (2, 3), 30, "KPL 2025-2026")
fresh_lib = library(fresh, (2, 3), 40, "peak_bp_fresh labeled 2976 games")

result["libraries"] = dict(kpl_all=kpl_all, kpl_recent=kpl_rec, fresh=fresh_lib)

# --------------------------------------------------------------------------- #
# KPL top tables (>=20 combos)
# --------------------------------------------------------------------------- #
def top_table(lib: dict, size: int, by: str, k: int = 25) -> list:
    items = [v for v in lib["combos"].values() if v["size"] == size]
    items.sort(key=lambda d: d[by], reverse=True)
    return items[:k]


result["kpl_top"] = {
    "pairs_by_support": top_table(kpl_rec, 2, "n", 25),
    "pairs_by_shrunk_wr": top_table(kpl_rec, 2, "wr_shrink", 25),
    "pairs_by_lift_member": top_table(kpl_rec, 2, "lift_member", 25),
    "triples_by_support": top_table(kpl_rec, 3, "n", 20),
    "triples_by_shrunk_wr": top_table(kpl_rec, 3, "wr_shrink", 20),
}
result["fresh_top"] = {
    "pairs_by_support": top_table(fresh_lib, 2, "n", 25),
    "pairs_by_shrunk_wr": top_table(fresh_lib, 2, "wr_shrink", 25),
}

# --------------------------------------------------------------------------- #
# Cross-domain: how do KPL combos appear in dapan and vice versa?
# --------------------------------------------------------------------------- #
def cross_stats(combo_keys, src_lib, dst_teams, dst_name):
    rows = []
    for key in combo_keys:
        c = src_lib["combos"][key]
        ids = set(c["ids"])
        n = w = 0
        for r in dst_teams.itertuples(index=False):
            if ids.issubset(set(r.picks)):
                n += 1
                w += int(r.win)
        row = dict(key=key, label=c["label"], src_n=c["n"], src_wr=c["wr"],
                   src_lift=c["lift_member"], dst_n=n, dst_wr=round(w / n, 4) if n else None,
                   dst_ci=list(np.round(wilson(w, n), 4)) if n else None,
                   dst_lift=None)
        if n:
            marg = hero_marginals(dst_teams)
            row["dst_lift"] = round(w / n - float(np.mean([marg.get(i, 0.5) for i in ids])), 4)
        rows.append(row)
    return dict(dst=dst_name, rows=rows)


kpl_top25_keys = [f"2:{'+'.join(map(str, v['ids']))}"
                  for v in result["kpl_top"]["pairs_by_support"][:25]]
fresh_top25_keys = [f"2:{'+'.join(map(str, v['ids']))}"
                    for v in result["fresh_top"]["pairs_by_support"][:25]]
result["cross"] = {
    "kpl_top25_in_fresh": cross_stats(kpl_top25_keys, kpl_rec, fresh, "peak_bp_fresh labeled 2976"),
    "fresh_top25_in_kpl": cross_stats(fresh_top25_keys, fresh_lib, kpl_recent, "KPL 2025-2026"),
}

# Jaccard of high-frequency pairs
kp = {k for k, v in kpl_rec["combos"].items() if v["size"] == 2 and v["n"] >= 40}
fp = {k for k, v in fresh_lib["combos"].items() if v["size"] == 2 and v["n"] >= 40}
result["overlap"] = dict(kpl_pairs_n40=len(kp), fresh_pairs_n40=len(fp),
                         intersection=len(kp & fp),
                         jaccard=round(len(kp & fp) / len(kp | fp), 4) if kp | fp else None)

# "KPL 强度更好?" compare top-combo strength distributions
kpl_top_wr = [v["wr_shrink"] for v in result["kpl_top"]["pairs_by_shrunk_wr"][:25]]
fresh_top_wr = [v["wr_shrink"] for v in result["fresh_top"]["pairs_by_shrunk_wr"][:25]]
kpl_top_lift = [v["lift_member"] for v in result["kpl_top"]["pairs_by_lift_member"][:25]]
fresh_top_lift = [v["lift_member"] for v in result["fresh_top"]["pairs_by_shrunk_wr"][:25]]
res_wr = stats.mannwhitneyu(kpl_top_wr, fresh_top_wr, alternative="two-sided")
res_lift = stats.mannwhitneyu(kpl_top_lift, fresh_top_lift, alternative="two-sided")
result["strength_comparison"] = dict(
    note="top-25 by shrunk win rate (KPL recent n>=30, fresh n>=40); descriptive only, "
         "selection bias + different meta/time window -> NOT a causal KPL>dapan claim",
    kpl_top25_mean_wr=round(float(np.mean(kpl_top_wr)), 4),
    fresh_top25_mean_wr=round(float(np.mean(fresh_top_wr)), 4),
    wr_mwu_p=round(float(res_wr.pvalue), 6),
    kpl_top25_mean_lift=round(float(np.mean(kpl_top_lift)), 4),
    fresh_top25_mean_lift=round(float(np.mean(fresh_top_lift)), 4),
    lift_mwu_p=round(float(res_lift.pvalue), 6),
)

out_path = os.path.join(OUT, "findings", "D3_combos.json")
json_dump(result, out_path)

# Console summary (ASCII labels to avoid encoding issues)
print("KPL games", result["meta"]["kpl_games"], "recent", result["meta"]["kpl_recent_games"],
      "fresh games", result["meta"]["fresh_games"])
for lib_name in ["kpl_all", "kpl_recent", "fresh"]:
    L = result["libraries"][lib_name]
    print(lib_name, "pairs", L["n_pairs"], "triples", L["n_triples"],
          "FDR05 pairs", L["n_pairs_fdr05"])
print("overlap", result["overlap"])
print("strength", result["strength_comparison"])
print("KPL top pair sample:")
for v in result["kpl_top"]["pairs_by_support"][:5]:
    print("  ", v["label"], v["n"], v["wr"], v["lift_member"], v["p_vs_050"])
print("fresh top pair sample:")
for v in result["fresh_top"]["pairs_by_support"][:5]:
    print("  ", v["label"], v["n"], v["wr"], v["lift_member"])
print("WROTE", out_path)
