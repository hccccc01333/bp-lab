"""Paired analysis for docs/prereg_forward_nov.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bench_p0 import cluster_boot  # noqa: E402

CHAMPION = "recent_window_prior"
PAIRS = [
    ("h1_recent_vs_meta", CHAMPION, "meta_prior"),
    ("h3_dron_vs_meta", "dron_opponent_embed", "meta_prior"),
    ("h4_listnet_vs_bc", "listnet_hero_id", "masked_bc"),
    ("h2_team_vs_recent", "team_conditional_recent", CHAMPION),
    ("h2_dron_vs_recent", "dron_opponent_embed", CHAMPION),
    ("h2_psro_vs_recent", "psro_lite_br", CHAMPION),
    ("h2_bc_vs_recent", "masked_bc", CHAMPION),
    ("h2_listnet_vs_recent", "listnet_hero_id", CHAMPION),
    ("h2_behavior_vs_recent", "behavior_transformer", CHAMPION),
    ("h2_rosmo_vs_recent", "one_step_rosmo", CHAMPION),
    ("h2_gumbel_vs_recent", "gumbel_mcts_lite", CHAMPION),
    ("h2_pimc_vs_recent", "pimc_determinization", CHAMPION),
    ("h2_ilp_vs_recent", "ilp_lineup", CHAMPION),
    ("h2_cpsat_vs_recent", "cpsat_lineup", CHAMPION),
    ("h2_sdp_vs_recent", "series_dp_full", CHAMPION),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()
    csv = Path(args.csv)
    if not csv.is_absolute():
        csv = ROOT / csv
    frame = pd.read_csv(csv)
    frame["series_id"] = frame["series_id"].fillna(frame["league_id"]).astype(str)
    kw = dict(seed=20261120, n_boot=5000, ci=0.95)
    out: dict = {"protocol": "prereg_forward_nov.md", "pairs": {}}
    for name, a, b in PAIRS:
        fa = frame[frame.algorithm == a].sort_values("decision_id").reset_index(drop=True)
        fb = frame[frame.algorithm == b].sort_values("decision_id").reset_index(drop=True)
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        if len(fa) == 0:
            continue
        out["pairs"][name] = {
            "n_decisions": int(len(fa)),
            "metrics": {
                m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float),
                                fa.series_id.to_numpy(), **kw)
                for m in ("top3", "nll")
            },
        }
    dest = csv.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, payload in out["pairs"].items():
        for m, v in payload["metrics"].items():
            print(f"{name:24s} {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
                  f"sign {v['sign']['positive']}/{v['sign']['negative']}/{v['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
