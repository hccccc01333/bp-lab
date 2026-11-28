"""Deep-dive the LOTO negative result: power, heterogeneity, feature audit.

A bare "features don't help" is shallow.  This script asks three follow-ups:

1. POWER: with 8 tournament clusters, what is the minimum detectable effect
   (MDE) at 80% power / alpha 0.05?  A negative result only rules out effects
   above the MDE; below it the experiment is simply blind.
2. HETEROGENEITY: do the per-fold deltas track meta drift (hero-pool Jaccard
   between train and test tournaments), distance from the base-model cutoff,
   or tournament size?  A systematic trend is a mechanism; pure scatter is noise.
3. FEATURE AUDIT: are the capability bits actually informative, or mostly
   (a) missing / all-zero on candidate heroes, (b) redundant with the base
   model's own priors, (c) stale with respect to version changes?

Everything here runs off cached artifacts; no model retraining.

Usage:
    python scripts/analyze_loto_depth.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

REPORTS = [
    ("loto", Path("reports/selector_loto.json")),
    ("loto_secondary", Path("reports/selector_loto_secondary.json")),
    ("forward", Path("reports/selector_loto_forward.json")),
    ("forward_secondary", Path("reports/selector_loto_forward_secondary.json")),
    ("loto_asof", Path("reports/selector_loto_asof.json")),
]
TOURNAMENTS = [
    "20250001", "20250002", "20250003", "20250004",
    "20260001", "20260002", "20260003", "20260004",
]
CAPS = Path("data/kb/hero_capabilities_133.csv")
HERO_META = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
ROWS = Path("runs/selector_loto_rows.pt")
GAMES = Path("data/processed/games.parquet")


def load_results():
    out = {}
    for tag, path in REPORTS:
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        for phase, cfgs in r["summary"].items():
            for name, e in cfgs.items():
                if not e.get("deltas_by_fold"):
                    continue
                folds = {lid: d for lid, d in e["deltas_by_fold"].items()}
                out[(tag, phase, name)] = folds
    return out


def power_block(results):
    print("=" * 78)
    print("1. POWER / MDE  (cluster-level, alpha=.05 two-sided, 80% power)")
    print("=" * 78)
    print(f"{'run':18s} {'phase':5s} {'config':8s} {'k':>2s} {'mean':>7s} {'SD':>6s} "
          f"{'MDE80':>7s} {'observed':>9s} {'verdict'}")
    rows = []
    for (tag, phase, name), folds in sorted(results.items()):
        d = np.asarray(list(folds.values()), dtype=float)
        k = len(d)
        if k < 3:
            continue
        sd = d.std(ddof=1)
        se = sd / np.sqrt(k)
        # t_{.975,k-1} + t_{.80,k-1}; conservative two-sided MDE
        crit = stats.t.ppf(0.975, k - 1) + stats.t.ppf(0.80, k - 1)
        mde = crit * se
        mean = d.mean()
        if abs(mean) >= mde:
            verdict = "detectable"
        else:
            verdict = "BLIND below MDE"
        print(f"{tag:18s} {phase:5s} {name:8s} {k:2d} {mean*100:+7.2f}pp "
              f"{sd*100:5.2f}pp {mde*100:6.2f}pp {mean*100:+8.2f}pp  {verdict}")
        rows.append({"tag": tag, "phase": phase, "config": name, "k": k,
                     "mean": mean, "sd": sd, "mde": mde})
    return rows


def tournament_drift():
    """Per-test-tournament drift proxies from the games archive."""
    games = pd.read_parquet(GAMES)
    games = games[(games.ban_count == 5) & (games.date >= "2025-01-01")].copy()
    games["date"] = pd.to_datetime(games["date"])
    lid_games = {lid: g for lid, g in games.groupby("league_id")}

    def heroset(g):
        out = set()
        for col in ("picks_blue", "picks_red"):
            for v in g[col]:
                if isinstance(v, (list, tuple, np.ndarray)):
                    out.update(int(x) for x in v)
        return out

    sets = {lid: heroset(g) for lid, g in lid_games.items()}
    cutoff = pd.Timestamp("2026-10-27")
    meta = {}
    for i, lid in enumerate(TOURNAMENTS):
        train_lids = [l for l in TOURNAMENTS if l != lid]
        train_heroes = set().union(*(sets.get(l, set()) for l in train_lids))
        test_heroes = sets.get(lid, set())
        jac = (len(train_heroes & test_heroes) /
               max(1, len(train_heroes | test_heroes)))
        novel = len(test_heroes - train_heroes) / max(1, len(test_heroes))
        d = lid_games[lid]["date"].max()
        meta[lid] = {
            "jaccard": jac, "novel_frac": novel,
            "days_to_cutoff": (cutoff - d).days,
            "n_games": len(lid_games[lid]),
            "date": str(d.date()),
        }
    return meta


def heterogeneity(results, drift):
    print()
    print("=" * 78)
    print("2. HETEROGENEITY  (fold delta vs drift proxies; Spearman rho)")
    print("=" * 78)
    proxies = ["jaccard", "novel_frac", "days_to_cutoff", "n_games"]
    print(f"{'run':18s} {'phase':5s} {'config':8s} " +
          " ".join(f"{p:>14s}" for p in proxies))
    for (tag, phase, name), folds in sorted(results.items()):
        lids = [l for l in TOURNAMENTS if l in folds]
        if len(lids) < 5:
            continue
        d = np.asarray([folds[l] for l in lids])
        cells = []
        for p in proxies:
            x = np.asarray([drift[l][p] for l in lids])
            rho, pv = stats.spearmanr(x, d)
            cells.append(f"{rho:+.2f}(p={pv:.2f})")
        print(f"{tag:18s} {phase:5s} {name:8s} " + " ".join(f"{c:>14s}" for c in cells))

    print()
    print("  EARLY (2025) vs RECENT (2026) fold deltas -- the drift signature:")
    print(f"  {'run':18s} {'phase':5s} {'config':8s} {'early(4)':>10s} {'recent(4)':>10s} {'diff':>8s}")
    for (tag, phase, name), folds in sorted(results.items()):
        lids = [l for l in TOURNAMENTS if l in folds]
        if len(lids) < 8:
            continue
        early = np.asarray([folds[l] for l in lids if l.startswith("2025")])
        recent = np.asarray([folds[l] for l in lids if l.startswith("2026")])
        print(f"  {tag:18s} {phase:5s} {name:8s} {early.mean()*100:+9.2f}pp "
              f"{recent.mean()*100:+9.2f}pp {(early.mean()-recent.mean())*100:+7.2f}pp")

    print()
    print("  drift table (per test tournament):")
    print(f"  {'lid':10s} {'date':11s} {'games':>5s} {'jaccard':>8s} "
          f"{'novel':>7s} {'days_to_cutoff':>14s}")
    for lid in TOURNAMENTS:
        m = drift[lid]
        print(f"  {lid:10s} {m['date']:11s} {m['n_games']:5d} {m['jaccard']:8.3f} "
              f"{m['novel_frac']:7.3f} {m['days_to_cutoff']:14d}")


def feature_audit():
    print()
    print("=" * 78)
    print("3. FEATURE AUDIT")
    print("=" * 78)
    caps = pd.read_csv(CAPS)
    caps["hero_id"] = caps["hero_id"].astype(int)
    cap_cols = [c for c in caps.columns if c in
                {"前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"}]
    cap_table = caps.set_index("hero_id")[cap_cols]
    meta = np.load(HERO_META)
    meta_ids = [int(h) for h in meta["hero_ids"]]
    meta_pick = dict(zip(meta_ids, meta["meta_pick"].tolist()))

    print(f"  capability table: {len(cap_table)} heroes x {len(cap_cols)} bits")
    print(f"  all-zero capability rows: {(cap_table.sum(axis=1) == 0).sum()} / {len(cap_table)}")

    # redundancy with base pick rate
    print("  bit vs base meta_pick (Spearman):")
    for c in cap_cols:
        ids = [h for h in cap_table.index if h in meta_pick]
        if len(ids) < 10:
            continue
        rho, _ = stats.spearmanr(cap_table.loc[ids, c].values,
                                 [meta_pick[h] for h in ids])
        print(f"    {c:6s} rho={rho:+.3f}")

    # how often are capability bits actually non-zero across the candidate pool
    blob = torch.load(ROWS, map_location="cpu", weights_only=False)
    rows = blob["rows"]["wide"]
    total_cand = 0
    with_bit = 0
    dim_sum = 0.0
    for r in rows:
        for hid in r["cand"]:
            if int(hid) in cap_table.index:
                v = cap_table.loc[int(hid)].values
                total_cand += 1
                with_bit += int((v > 0).any())
                dim_sum += float((v > 0).mean())
    print(f"  candidate-pool coverage over {len(rows)} decisions / {total_cand} candidates:")
    print(f"    with >=1 capability bit: {with_bit/max(1,total_cand):.3f}")
    print(f"    mean fraction of bits set: {dim_sum/max(1,total_cand):.3f}")


def main():
    results = load_results()
    power_rows = power_block(results)
    drift = tournament_drift()
    heterogeneity(results, drift)
    feature_audit()
    out = {"power": power_rows, "drift": drift}
    Path("reports/loto_depth.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n[out] reports/loto_depth.json")


if __name__ == "__main__":
    main()
