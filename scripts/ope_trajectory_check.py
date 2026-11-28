"""Direction 2 final check: trajectory-level IPS for the 20-hand sequential game.

Single-step IPS (ope_ips.py) is conceptually WRONG for BP: each hand's reward is
the game outcome, which depends on the ENTIRE 10-pick lineup, not one action.
Changing hand k changes the state for hands k+1..20 and the final lineup.

Correct OPE is trajectory-level:
    w_traj = prod_h p_behavior(top1_h) / p_behavior(coach_h)
    IPS    = mean(w_traj * y_game)

But a product over ~16-20 hands has exploding variance.  This script measures
whether the trajectory weights have any usable effective sample size.

Usage
-----
    python -I scripts/ope_trajectory_check.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v31_capabilities as v31  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402


def softmax_np(s, T=1.0):
    z = np.asarray(s, float) / T
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--temperatures", type=Path, default=Path("reports/selector_calibration.json"))
    ap.add_argument("--out", type=Path, default=Path("reports/ope_trajectory_check.json"))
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
    Ts = json.loads(args.temperatures.read_text(encoding="utf-8"))["phases"]

    report = {}
    deck = data["test"]
    y = np.asarray(deck["outcome"])
    for phase, ps in (("ban", {0, 2}), ("pick", {1, 3})):
        ckpt = Path("runs/selector_v29_ens_ban.pt") if phase == "ban" else Path("runs/selector_v29np_ens_pick.pt")
        rows = v32.build_rows(rows_all["test"], deck, table, ps, phase,
                              use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                              use_phase=False, prior=None, phase_mode="")
        scores = v32.score_v31(ckpt, rows, phase)
        T = Ts[phase]["T"]
        # map decision di -> (log w, game cluster)
        by_game = defaultdict(list)
        for i, r in enumerate(rows):
            di = r["di"]; ex = r["label"]
            if ex < 0 or ex >= len(scores[i]):
                continue
            p = softmax_np(scores[i], T)
            t1 = int(np.argmax(p))
            logw = float(np.log(p[t1] + 1e-9) - np.log(p[ex] + 1e-9))
            game = f"{deck['series_ids'][di]}_{deck['game_nos'][di]}"
            by_game[game].append(logw)
        # trajectory log-weight = sum of per-hand log-weights (within this phase)
        logw_traj = np.array([sum(ws) for ws in by_game.values()])
        # normalize to max for numeric stability
        lw = logw_traj - logw_traj.max()
        w = np.exp(lw)
        ess = float(w.sum() ** 2 / (w ** 2).sum())
        n = len(w)
        report[phase] = {
            "n_games": n,
            "mean_hands_per_game": float(np.mean([len(ws) for ws in by_game.values()])),
            "logw_range": [float(logw_traj.min()), float(logw_traj.max())],
            "ess": ess, "ess_fraction": ess / n,
            "max_weight_share": float(w.max() / w.sum()),
        }
        print(f"[{phase}] games={n} hands/game={report[phase]['mean_hands_per_game']:.1f} "
              f"logw_range [{logw_traj.min():.1f},{logw_traj.max():.1f}] "
              f"ESS={ess:.2f}/{n} ({ess/n:.4f}) max_share={report[phase]['max_weight_share']:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
