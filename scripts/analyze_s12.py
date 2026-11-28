"""Paired analysis for docs/prereg_s12_series_adaptation.md."""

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

PAIRS = [
    ("h1_game_index_vs_recent", "game_index_prior", "recent_window_prior"),
    ("h2_opp_adapt_vs_recent", "opp_adapt_prior", "recent_window_prior"),
    ("h3_recent_vs_game_index", "recent_window_prior", "game_index_prior"),
    ("h3_recent_vs_opp_adapt", "recent_window_prior", "opp_adapt_prior"),
]


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = (p + q) / 2
    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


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
    out: dict = {"protocol": "prereg_s12_series_adaptation.md", "pairs": {}, "h4_js": {}}
    for name, a, b in PAIRS:
        fa = frame[frame.algorithm == a].sort_values("decision_id").reset_index(drop=True)
        fb = frame[frame.algorithm == b].sort_values("decision_id").reset_index(drop=True)
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        out["pairs"][name] = {
            m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float), fa.series_id.to_numpy(), **kw)
            for m in ("top3", "nll")
        }
    games = pd.read_parquet(ROOT / "data/processed/games_nov_2026.parquet")
    hero_ids = sorted(int(h) for h in pd.read_parquet(ROOT / "data/processed/heroes.parquet")["hero_id"])
    pos = {h: i for i, h in enumerate(hero_ids)}
    for bucket, label in ((1, "game1"), (2, "game2"), (3, "game3plus")):
        sub = games[games.game_no <= bucket] if bucket == 3 else games[games.game_no == bucket]
        vec = np.zeros(len(hero_ids))
        for col in ("picks_blue", "picks_red"):
            for heroes in sub[col]:
                for h in heroes:
                    vec[pos[int(h)]] += 1
        out["h4_js"][label] = {"n_games": int(len(sub)), "js_vs_game1": js_divergence(vec, out.get("_g1", vec))}
        if bucket == 1:
            out["_g1"] = vec
    out.pop("_g1", None)
    dest = csv.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, metrics in out["pairs"].items():
        for m, v in metrics.items():
            print(f"{name:28s} {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print("H4 JS:", out["h4_js"])
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
