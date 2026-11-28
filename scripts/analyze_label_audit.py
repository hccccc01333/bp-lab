"""S11: compare the same algorithms under real vs set-sorted labels."""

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

ALGOS = ("uniform_legal", "meta_prior", "recent_window_prior",
         "masked_bc", "dron_opponent_embed", "seq_opponent_gru")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--reconstructed", required=True)
    args = ap.parse_args()
    paths = [Path(p) if Path(p).is_absolute() else ROOT / p
             for p in (args.real, args.reconstructed)]
    frames = []
    for path in paths:
        f = pd.read_csv(path)
        f["series_id"] = f["series_id"].fillna(f["league_id"]).astype(str)
        frames.append(f)
    real, recon = frames
    out: dict = {"protocol": "prereg_s11_label_audit.md", "algorithms": {}}
    for algo in ALGOS:
        a = real[real.algorithm == algo].sort_values("decision_id").reset_index(drop=True)
        b = recon[recon.algorithm == algo].sort_values("decision_id").reset_index(drop=True)
        shared = np.intersect1d(a.decision_id.unique(), b.decision_id.unique())
        a = a[a.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        b = b[b.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        entry = {"n_decisions": int(len(a)), "mean_real": {}, "mean_recon": {}, "delta_recon_minus_real": {}}
        for m in ("top1", "top3", "nll"):
            entry["mean_real"][m] = float(a[m].mean())
            entry["mean_recon"][m] = float(b[m].mean())
            entry["delta_recon_minus_real"][m] = cluster_boot(
                b[m].to_numpy(float) - a[m].to_numpy(float), a.series_id.to_numpy(),
                seed=20261120, n_boot=5000, ci=0.95)
        out["algorithms"][algo] = entry
    dest = ROOT / "reports/bench_label_audit/paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for algo, e in out["algorithms"].items():
        r3, c3 = e["mean_real"]["top3"], e["mean_recon"]["top3"]
        d3 = e["delta_recon_minus_real"]["top3"]
        dn = e["delta_recon_minus_real"]["nll"]
        print(f"{algo:24s} top3 real={r3:.4f} recon={c3:.4f} Δ={d3['delta']:+.4f} "
              f"CI=[{d3['ci'][0]:+.4f},{d3['ci'][1]:+.4f}] | ΔNLL={dn['delta']:+.4f} "
              f"CI=[{dn['ci'][0]:+.4f},{dn['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
