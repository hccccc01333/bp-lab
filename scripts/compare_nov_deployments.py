"""Paired comparison of two November forward reports on the same decisions.

Usage:
    python scripts/compare_nov_deployments.py \
        --a reports/forward_selector_nov_current_check.json \
        --b reports/forward_selector_nov_v29_rollback.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def hits(rows):
    return np.array([1.0 if r["expert"] in r["sel"][:3] else 0.0 for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True, help="reference (current deployment)")
    ap.add_argument("--b", type=Path, required=True, help="candidate (rollback)")
    args = ap.parse_args()

    a = json.loads(args.a.read_text(encoding="utf-8"))["rows"]
    b = json.loads(args.b.read_text(encoding="utf-8"))["rows"]
    if len(a) != len(b) or any(x["match"] != y["match"] or x["step"] != y["step"]
                               for x, y in zip(a, b)):
        raise SystemExit("reports are not on the same decisions")
    ha, hb = hits(a), hits(b)
    d = ha - hb
    print(f"paired decisions={len(d)}  A-B delta={d.mean()*100:+.2f}pp")

    for phase in ("ban", "pick"):
        idx = [i for i, r in enumerate(a) if r["kind"] == phase]
        print(f"  {phase:4s} n={len(idx):4d}  A={ha[idx].mean():.4f}  "
              f"B={hb[idx].mean():.4f}  delta={(ha[idx]-hb[idx]).mean()*100:+.2f}pp")

    matches = sorted({r["match"] for r in a})
    bd = np.asarray([d[[i for i, r in enumerate(a) if r["match"] == m]].mean()
                     for m in matches])
    rng = np.random.default_rng(0)
    boots = np.asarray([bd[rng.integers(0, len(bd), len(bd))].mean()
                        for _ in range(5000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    print(f"  cluster bootstrap over {len(bd)} matches: "
          f"95% CI [{lo*100:+.2f}, {hi*100:+.2f}]pp")


if __name__ == "__main__":
    main()
