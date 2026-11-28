"""Gate A for the combo counterfactual (pre-registered protocol).

Protocol: docs/agent_combo_counterfactual_prereg.md

Outputs
-------
reports/combo_counterfactual_signal.json / .md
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

from kplbp.paths import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

LABELS = PROCESSED_DIR / "combo_counterfactual_labels.parquet"
ALPHA = 0.05 / 4
LOW_Q, HIGH_Q = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.labels)
    print(f"[gateA2] labels={len(df):,} games={df.battle_id.nunique():,}", flush=True)

    # ---- A1: per-game margin vs blue_win ---------------------------------
    game = df.groupby(["battle_id", "side"]).original_value.mean().unstack()
    game = game.dropna(subset=["blue", "red"])
    info = df.groupby("battle_id").agg(
        blue_win=("blue_win", "first"), league=("league_id", "first")
    )
    g = game.join(info)
    g["margin"] = g["blue"] - g["red"]
    # Only games where BOTH sides were labelled.
    wins = g["blue_win"].to_numpy()
    margins = g["margin"].to_numpy()
    clusters = g["league"].astype(str).to_numpy()
    r, p = pointbiserialr(wins, margins)

    rng = np.random.default_rng(args.seed)
    uniq = np.unique(clusters)
    idx = {c: np.flatnonzero(clusters == c) for c in uniq}
    boot = []
    for _ in range(args.bootstrap):
        ii = np.concatenate([idx[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(wins[ii])) < 2:
            continue
        boot.append(float(np.corrcoef(margins[ii], wins[ii])[0, 1]))
    lo, hi = float(np.percentile(boot, LOW_Q)), float(np.percentile(boot, HIGH_Q))
    a1 = bool(r > 0 and lo > 0)

    # ---- A2: expert above candidate-pool mean ----------------------------
    agg = df.groupby(["battle_id", "side", "position"]).agg(
        original=("original_value", "first"),
        pool_mean=("candidate_value", "mean"),
    ).reset_index()
    agg["above"] = (agg["original"] > agg["pool_mean"]).astype(int)
    rate = float(agg["above"].mean())
    bl = dict(zip(g.index, clusters))
    agg["league"] = agg["battle_id"].map(bl)
    above = agg["above"].to_numpy()
    cls = agg["league"].astype(str).to_numpy()
    boot2 = []
    for _ in range(args.bootstrap):
        # rebuild index for decision-level clusters
        dec_idx = {c: np.flatnonzero(cls == c) for c in uniq}
        jj = np.concatenate([dec_idx[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        boot2.append(float(np.mean(above[jj])))
    a2_lo, a2_hi = float(np.percentile(boot2, LOW_Q)), float(np.percentile(boot2, HIGH_Q))
    a2 = bool(rate > 0.50 and a2_lo > 0.50)

    # ---- A3: coverage ----------------------------------------------------
    cov = df.groupby("battle_id").agg(
        n_heroes=("original_hero", "nunique"), n_partners=("n_partners", "min")
    )
    covered = cov[(cov.n_heroes >= 8) & (cov.n_partners >= 2)]
    # need per-game count of distinct heroes with >=2 partners
    detail = df[df.n_partners >= 2].groupby("battle_id").original_hero.nunique()
    cover_rate = float((detail >= 8).sum() / df.battle_id.nunique())
    a3 = bool(cover_rate >= 0.80)

    result = {
        "protocol": "docs/agent_combo_counterfactual_prereg.md",
        "n_labels": int(len(df)), "n_games": int(df.battle_id.nunique()),
        "n_clusters": int(len(uniq)),
        "A1": {"r": float(r), "p": float(p), "ci_9875": [lo, hi], "pass": a1},
        "A2": {"rate": rate, "ci_9875": [a2_lo, a2_hi], "n_decisions": int(len(agg)), "pass": a2},
        "A3": {"coverage": cover_rate, "threshold": 0.80, "pass": a3},
        "GATE_A_PASS": bool(a1 and a2 and a3),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "combo_counterfactual_signal.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Gate A：2-英雄组合反事实信号检验结果", "",
        f"> 协议：`docs/agent_combo_counterfactual_prereg.md`。",
        f"> 标签 {len(df):,} 行 / {df.battle_id.nunique():,} 局 / {len(uniq)} 赛事（2026 近期赛事）。",
        "",
        "| 判据 | 点估计 | 98.75% CI | 阈值 | 结果 |",
        "|---|---:|---|---|---|",
        f"| A1 价值 margin vs 胜负 r | {r:+.4f} | [{lo:+.4f}, {hi:+.4f}] | CI 下界>0 | {'PASS' if a1 else 'FAIL'} |",
        f"| A2 教练选择高于候选池均值 | {rate:.3f} | [{a2_lo:.3f}, {a2_hi:.3f}] | >0.50 且下界>0.50 | {'PASS' if a2 else 'FAIL'} |",
        f"| A3 英雄组合覆盖率 | {cover_rate:.3f} | — | ≥0.80 | {'PASS' if a3 else 'FAIL'} |",
        "",
        f"**GATE A：{'PASS' if result['GATE_A_PASS'] else 'FAIL'}**", "",
    ]
    (REPORTS_DIR / "combo_counterfactual_signal.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
