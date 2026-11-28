"""Gate A: offline signal check for the counterfactual value (pre-registered).

Protocol: docs/agent_counterfactual_value_prereg.md
Run BEFORE any training.  Criteria are fixed in the protocol; this script only
computes and reports them.

Outputs
-------
reports/counterfactual_signal.json
reports/counterfactual_signal.md

Usage
-----
    python scripts/validate_counterfactual_signal.py \
        --pairs data/processed/tyzy_pair_stats.parquet \
        --games data/processed/games.parquet --year 2026 --bootstrap 10000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pointbiserialr  # noqa: E402

from kplbp.data.counterfactual import CounterfactualValue, load_labels  # noqa: E402
from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

PAIR_STATS = PROCESSED_DIR / "tyzy_pair_stats.parquet"
LABELS = PROCESSED_DIR / "counterfactual_labels.parquet"
ALPHA = 0.05 / 4  # Bonferroni m=4 -> 98.75% CI
LOW_Q = 100 * ALPHA / 2
HIGH_Q = 100 * (1 - ALPHA / 2)


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, stat, n_boot: int, seed: int):
    """Resample clusters (tournaments) with replacement, recompute ``stat``."""
    rng = np.random.default_rng(seed)
    unique = np.unique(clusters)
    idx_by_cluster = {c: np.flatnonzero(clusters == c) for c in unique}
    out = []
    for _ in range(n_boot):
        picks = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in picks])
        if len(np.unique(values[idx])) < 2:
            continue
        try:
            out.append(float(stat(values[idx])))
        except Exception:
            continue
    if not out:
        return float("nan"), float("nan"), 0
    return float(np.percentile(out, LOW_Q)), float(np.percentile(out, HIGH_Q)), len(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIR_STATS)
    parser.add_argument("--games", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-samples", type=int, default=100)
    args = parser.parse_args()

    print("[gateA] loading pair stats ...", flush=True)
    model = CounterfactualValue.load(args.pairs)
    games = pd.read_parquet(args.games)
    games = games[
        (games["year"] == args.year)
        & (games["ban_count"] == 5)
        & games["picks_blue"].map(lambda x: len(x) == 5)
        & games["picks_red"].map(lambda x: len(x) == 5)
    ].reset_index(drop=True)
    print(f"[gateA] games={len(games)} tournaments={games.league_id.nunique()}", flush=True)

    # ---- A3: coverage -----------------------------------------------------
    seen: dict[int, int] = {}
    for table in (model.syn, model.cnt):
        for (hero, _other), (_wr, n) in table.items():
            seen[hero] = seen.get(hero, 0) + n
    covered_heroes = {h for h, n in seen.items() if n >= args.min_samples}
    rows_covered = 0
    for row in games.itertuples(index=False):
        if all(int(h) in covered_heroes for h in list(row.picks_blue) + list(row.picks_red)):
            rows_covered += 1
    coverage = rows_covered / max(1, len(games))
    a3_pass = coverage >= 0.90

    # ---- A1: value margin vs game outcome ---------------------------------
    margins: list[float] = []
    wins: list[int] = []
    clusters: list[str] = []
    for row in games.itertuples(index=False):
        blue, red = list(row.picks_blue), list(row.picks_red)
        vb = float(np.mean([model.value(h, blue, red) for h in blue]))
        vr = float(np.mean([model.value(h, red, blue) for h in red]))
        margins.append(vb - vr)
        wins.append(int(row.blue_win))
        clusters.append(str(row.league_id))
    margins_np = np.asarray(margins)
    wins_np = np.asarray(wins)
    clusters_np = np.asarray(clusters)

    r, p = pointbiserialr(wins_np, margins_np)

    # Clustered bootstrap: rebuild y alongside resampled indices.
    rng = np.random.default_rng(args.seed)
    unique = np.unique(clusters_np)
    idx_by_cluster = {c: np.flatnonzero(clusters_np == c) for c in unique}
    boot_r = []
    for _ in range(args.bootstrap):
        picks = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in picks])
        if len(np.unique(wins_np[idx])) < 2:
            continue
        boot_r.append(float(np.corrcoef(margins_np[idx], wins_np[idx])[0, 1]))
    lo, hi = float(np.percentile(boot_r, LOW_Q)), float(np.percentile(boot_r, HIGH_Q))
    a1_pass = bool(r > 0 and lo > 0)

    # ---- A2: expert pick above candidate-pool mean (from label table) -----
    labels = pd.read_parquet(args.labels)
    labels = labels[labels.battle_id.isin(games.battle_id)]
    agg = labels.groupby(["battle_id", "side", "position"]).agg(
        original=("original_value", "first"),
        pool_mean=("candidate_value", "mean"),
    ).reset_index()
    agg["above"] = (agg["original"] > agg["pool_mean"]).astype(int)
    a2_rate = float(agg["above"].mean())
    # cluster by league via battle_id mapping
    bid_league = dict(zip(games.battle_id, games.league_id))
    agg["league_id"] = agg["battle_id"].map(bid_league).astype(str)
    a2_lo, a2_hi, _ = cluster_bootstrap_ci(
        agg["above"].to_numpy(), agg["league_id"].to_numpy(),
        lambda x: float(np.mean(x)), args.bootstrap, args.seed,
    )
    a2_pass = bool(a2_rate > 0.50 and a2_lo > 0.50)

    result = {
        "protocol": "docs/agent_counterfactual_value_prereg.md",
        "n_games": int(len(games)),
        "n_tournaments": int(games.league_id.nunique()),
        "A1": {
            "point_biserial_r": float(r), "p_value": float(p),
            "ci_9875": [lo, hi], "n_boot": args.bootstrap, "pass": a1_pass,
        },
        "A2": {
            "above_pool_rate": a2_rate, "ci_9875": [a2_lo, a2_hi],
            "n_decisions": int(len(agg)), "pass": a2_pass,
        },
        "A3": {
            "coverage": coverage, "threshold": 0.90, "pass": a3_pass,
        },
        "GATE_A_PASS": bool(a1_pass and a2_pass and a3_pass),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "counterfactual_signal.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Gate A：反事实价值信号检验结果",
        "",
        f"> 协议：`docs/agent_counterfactual_value_prereg.md`。",
        f"> 对局 {len(games):,} 局 / {games.league_id.nunique()} 赛事（2026 年 5-ban）。",
        "",
        "| 判据 | 点估计 | 98.75% CI | 阈值 | 结果 |",
        "|---|---:|---|---|---|",
        f"| A1 价值 margin vs 胜负 r | {r:+.4f} | [{lo:+.4f}, {hi:+.4f}] | CI 下界>0 | {'PASS' if a1_pass else 'FAIL'} |",
        f"| A2 教练选择高于候选池均值 | {a2_rate:.3f} | [{a2_lo:.3f}, {a2_hi:.3f}] | >0.50 且 CI 下界>0.50 | {'PASS' if a2_pass else 'FAIL'} |",
        f"| A3 英雄覆盖率 | {coverage:.3f} | — | ≥0.90 | {'PASS' if a3_pass else 'FAIL'} |",
        "",
        f"**GATE A：{'PASS' if result['GATE_A_PASS'] else 'FAIL'}**",
        "",
        "对照：设计师结构化价值 A1 r = −0.0044（CI 含 0），A2 = 46.8%（≈随机）。",
        "",
    ]
    (REPORTS_DIR / "counterfactual_signal.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
