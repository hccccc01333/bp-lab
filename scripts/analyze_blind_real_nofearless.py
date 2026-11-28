"""S10b: real g7 blind batches with the correct no-fearless legal set.

Real 巅峰对决 game 7 permits hero reuse, so the team's prior-6-game used pool
must NOT be removed from the legal set.  See docs/prereg_s10b_blind_nofearless.md.
Descriptive only (6 batches); writes reports/bench_blind_real/blind_real_nofearless.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_blind_real_tasks import OUT_DIR, build_all  # noqa: E402
from kplbp.bench import algorithms as algos  # noqa: E402
import kplbp.bench.algo_series_dp  # noqa: E402,F401

NAMES = ("blind_g7_batch", "recent_window_prior", "meta_prior", "uniform_legal")


def main() -> None:
    builder, tasks, records = build_all()
    ctx = algos.AlgorithmContext(table=builder.table, hero_ids=builder.hero_ids,
                                 builder=builder, train_cutoff="2026-09-01",
                                 recent_window_days=60)
    pos = {int(h): i for i, h in enumerate(builder.hero_ids)}
    out: dict = {"protocol": "prereg_s10b_blind_nofearless.md", "batches": [], "summary": {}}
    for task, rec in zip(tasks, records):
        # RULE CORRECTION: game 7 blind pick has no fearless restriction.
        task.legal_mask[:] = True
        row: dict = {"batch_id": rec["batch_id"], "targets": rec["target_hero_ids"], "algorithms": {}}
        for name in NAMES:
            p = np.asarray(algos.run_algorithm(name, task, ctx), dtype=float)
            assert p.shape == task.legal_mask.shape
            assert float(p[~task.legal_mask].sum()) == 0.0
            assert abs(float(p.sum()) - 1.0) < 1e-9
            top5 = set(builder.hero_ids[i] for i in np.argsort(-p, kind="stable")[:5])
            top10 = set(builder.hero_ids[i] for i in np.argsort(-p, kind="stable")[:10])
            targets = set(rec["target_hero_ids"])
            p_t = np.array([p[pos[h]] for h in rec["target_hero_ids"]])
            row["algorithms"][name] = {
                "top5_recall": len(targets & top5) / 5,
                "top10_recall": len(targets & top10) / 5,
                "mean_target_prob": float(p_t.mean()),
                "nll": float(-np.log(np.maximum(p_t, 1e-12)).mean()),
                "hits5": sorted(targets & top5),
            }
        out["batches"].append(row)
    for name in NAMES:
        rows = [b["algorithms"][name] for b in out["batches"]]
        out["summary"][name] = {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("top5_recall", "top10_recall", "mean_target_prob", "nll")
        }
    dest = OUT_DIR / "blind_real_nofearless.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("S10b (no-fearless g7, 6 batches, descriptive only)")
    print(f"{'algorithm':24s} {'top5':>8s} {'top10':>8s} {'mean_p':>9s} {'nll':>8s}")
    for name, v in out["summary"].items():
        print(f"{name:24s} {v['top5_recall']:8.4f} {v['top10_recall']:8.4f} "
              f"{v['mean_target_prob']:9.6f} {v['nll']:8.4f}")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
