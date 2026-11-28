"""Map the 91m matchup matrix onto the 124 model hero slots.

Outputs a compact prior for runtime scoring:

* ``prior[role, a, b]``       — side-adjusted win rate of a vs b minus 0.5.
* ``prior_side[role, a, b]``  — blue-side a vs red-side b minus 0.5.
* ``n[role, a, b]``           — sample size behind the cell.
* ``prior_shrunk``            — empirical-Bayes shrinkage of ``prior`` toward 0.

Only same-role cells are populated; cross-role cells stay 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/processed/91m/matchup_matrix.npz")
    ap.add_argument("--spec", type=Path, default=ROOT / "data/models/feature_spec_full.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/91m/matchup_prior.npz")
    ap.add_argument(
        "--residual",
        type=Path,
        default=ROOT / "data/processed/91m/matchup_matrix_residual.npz",
        help="optional hero-strength-adjusted residual matrix",
    )
    ap.add_argument("--shrink-k", type=float, default=200.0)
    args = ap.parse_args()

    z = np.load(args.matrix, allow_pickle=False)
    hero_ids = [int(x) for x in z["hero_ids"]]
    combined = z["combined_win"]
    combined_n = z["combined_n"]
    side = z["win_rate"]
    role_names = [str(x) for x in z["role_names"]]

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    model_ids = [int(x) for x in spec["hero_ids"]]
    dst = {h: i for i, h in enumerate(model_ids)}
    n_roles, n_heroes = combined.shape[0], len(model_ids)

    prior = np.zeros((n_roles, n_heroes, n_heroes), dtype=np.float32)
    prior_side = np.zeros_like(prior)
    prior_residual = np.zeros_like(prior)
    counts = np.zeros((n_roles, n_heroes, n_heroes), dtype=np.int32)
    residual = None
    if args.residual.exists():
        residual = np.load(args.residual, allow_pickle=False)["residual_win"]
        if residual.shape != combined.shape:
            residual = None
    for r in range(n_roles):
        for a_idx, a in enumerate(hero_ids):
            if a not in dst:
                continue
            for b_idx, b in enumerate(hero_ids):
                if b not in dst:
                    continue
                ia, ib = dst[a], dst[b]
                if np.isfinite(combined[r, a_idx, b_idx]):
                    prior[r, ia, ib] = float(combined[r, a_idx, b_idx]) - 0.5
                if np.isfinite(side[r, a_idx, b_idx]):
                    prior_side[r, ia, ib] = float(side[r, a_idx, b_idx]) - 0.5
                if residual is not None and np.isfinite(residual[r, a_idx, b_idx]):
                    prior_residual[r, ia, ib] = float(residual[r, a_idx, b_idx])
                counts[r, ia, ib] = int(combined_n[r, a_idx, b_idx])

    k = float(args.shrink_k)
    prior_shrunk = prior * (counts / (counts + k))
    prior_residual_shrunk = prior_residual * (counts / (counts + k))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        hero_ids=np.asarray(model_ids, dtype=np.int64),
        role_names=np.asarray(role_names),
        prior=prior,
        prior_side=prior_side,
        prior_shrunk=prior_shrunk,
        prior_residual=prior_residual,
        prior_residual_shrunk=prior_residual_shrunk,
        n=counts,
    )
    nonzero = int((counts > 0).sum())
    print(
        json.dumps(
            {
                "out": str(args.out),
                "shape": list(prior.shape),
                "cells_with_data": nonzero,
                "cells_n_ge_100": int((counts >= 100).sum()),
                "cells_n_ge_1000": int((counts >= 1000).sum()),
                "max_abs_prior": float(np.abs(prior).max()),
                "max_abs_residual": float(np.abs(prior_residual).max()),
                "shrink_k": k,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
