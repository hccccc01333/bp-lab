"""Direction 2 feasibility: off-policy evaluation diagnostics.

Before running any IPS/DR estimator, check the two preconditions:
  1. PROPENSITY QUALITY: does the calibrated selector probability agree with
     coach behavior?  (log-loss of selector as a behavior policy)
  2. OVERLAP / EFFECTIVE SAMPLE SIZE: IPS weights w = pi_eval/pi_behavior have
     huge variance when the evaluator favors actions the coach rarely took.
     ESS = (sum w)^2 / sum w^2.  If ESS is tiny, OPE is hopeless.

Behavior policy proxy: deployed selector softmax / temperature (from direction 3).
Evaluator: a "greedy" policy that puts mass 1 on selector's top-1 (deterministic
improvement attempt) — this is the classic off-policy question "what if we
always took the model's top pick instead of the coach's".

If ESS is a few dozen out of thousands, IPS cannot support a结论; DR needs a
reward model that is itself reliable (we know from prior work it is not).

Usage
-----
    python -I scripts/ope_diagnostics.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v31_capabilities as v31  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def softmax_np(s, T=1.0):
    z = np.asarray(s, float) / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--temperatures", type=Path, default=Path("reports/selector_calibration.json"))
    ap.add_argument("--out", type=Path, default=Path("reports/ope_diagnostics.json"))
    args = ap.parse_args()

    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0
    data, table = v27.load_splits(a)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = v31.load_caps(args.caps)
    Ts = json.loads(args.temperatures.read_text(encoding="utf-8"))["phases"] if args.temperatures.exists() else {}

    report = {"phases": {}}
    for phase, ps in PHASES.items():
        ckpt = Path("runs/selector_v29_ens_ban.pt") if phase == "ban" else Path("runs/selector_v29np_ens_pick.pt")
        rows = v32.build_rows(rows_all["test"], data["test"], table, ps, phase,
                              use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                              use_phase=False, prior=None, phase_mode="")
        scores = v32.score_v31(ckpt, rows, phase)
        T = Ts.get(phase, {}).get("T", 1.0)
        probs = [softmax_np(s, T) for s in scores]
        experts = [r["label"] for r in rows]
        valid = [i for i, e in enumerate(experts) if e in range(len(probs[i]))]

        # propensity quality: NLL of coach actions under the behavior policy
        nll = np.array([-np.log(probs[i][experts[i]] + 1e-9) for i in valid])
        coach_p = np.array([probs[i][experts[i]] for i in valid])

        # evaluator = greedy top-1 of the SAME selector (the natural "beat coach" proposal)
        # w_i = pi_eval(action_i) / pi_behavior(action_i) where action_i is COACH's action
        # For deterministic greedy evaluator: pi_eval(coach action) = 1 if coach action == argmax else 0
        # -> w is 0 for most, 1 for the fraction where coach agrees with top-1.
        # That estimator uses only agreeing samples (importance = conditional on agreement).
        agree = np.array([int(np.argmax(probs[i]) == experts[i]) for i in valid])
        # Alternative: soft evaluator (put 0.9 mass on top-1, 0.1 on behavior) -> bounded w
        top1 = np.array([np.argmax(probs[i]) for i in valid])
        w_soft = np.array([0.9 * (1.0 if t == experts[i] else 0.0) + 0.1 * probs[i][experts[i]]
                           for t, i in zip(top1, valid)])
        # normalize w to mean 1
        w_soft = w_soft / max(w_soft.mean(), 1e-9)
        ess = float(w_soft.sum() ** 2 / (w_soft.sum() ** 2 + (w_soft ** 2).sum() * 0))  # placeholder
        ess = float((w_soft.sum() ** 2) / (np.sum(w_soft ** 2)))
        agree_rate = float(agree.mean())

        # a severity-check: how often does the coach pick something with <5% modeled prob?
        rare = float((coach_p < 0.05).mean())

        entry = {
            "n": len(valid), "T": T,
            "behavior_nll": float(nll.mean()),
            "coach_action_mean_prob": float(coach_p.mean()),
            "coach_action_below_5pct": rare,
            "agree_with_top1": agree_rate,
            "soft_evaluator_ESS": ess,
            "ESS_fraction": ess / len(valid),
        }
        report["phases"][phase] = entry
        print(f"[{phase}] n={len(valid)} behavior_nll={nll.mean():.3f} "
              f"coach_prob={coach_p.mean():.3f} agree@top1={agree_rate:.3f} "
              f"ESS={ess:.1f}/{len(valid)} ({ess/len(valid):.3f}) rare<5%={rare:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
