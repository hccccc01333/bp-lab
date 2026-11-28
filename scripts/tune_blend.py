"""Tune phase-specific PPO/BC blend weights on a time split.

Tune period: 2026-01-01 .. 2026-06-30
Test period: 2026-07-01 .. 2026-10-27

The model checkpoints are frozen; only the four blend weights are tuned.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import HeroTable  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
import train_bc_kpl as bc  # noqa: E402
from evaluate_expert import policy_logits  # noqa: E402

PHASE_NAMES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}


def logits_for(policy: DraftPolicy, data: dict) -> torch.Tensor:
    out = []
    n = len(data["actions"])
    with torch.no_grad():
        for start in range(0, n, 256):
            idx = torch.arange(start, min(start + 256, n))
            hf, gf, mask = bc.batch_features(data, idx)
            logits, _ = policy_logits(policy, hf, gf, mask)
            out.append(logits)
    return torch.cat(out, dim=0)


def score(logits: torch.Tensor, data: dict, mask: torch.Tensor) -> dict:
    logp = F.log_softmax(logits[mask], dim=-1)
    return bc.rank_metrics(logp, data["actions"][mask])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=Path("runs/ppo/v3_phase_ft2/policy_final.pt"))
    parser.add_argument("--bc", type=Path, default=Path("runs/bc_kpl_v3/policy_bc.pt"))
    parser.add_argument("--tune-end", default="2026-07-01")
    parser.add_argument("--out", type=Path, default=Path("reports/blend_phase_tuning.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    df = pd.read_parquet(GAMES_PARQUET)
    df = df[(df["ban_count"] == 5) & (df["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        df = df.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    df = df.sort_values(["match_id", "game_no"])
    test = df[df["date"] >= "2026-01-01"].copy()

    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    heroes = pd.read_parquet(HEROES_PARQUET)
    table = HeroTable.from_frame(heroes, hero_ids)
    samples, issues = bc.extract(test, table)
    series_ids = [s.series_id for s in samples]
    data = bc.to_tensors(samples, table)
    del samples

    date_by_series = test.groupby(test["match_id"].astype(str))["date"].first()
    dates = pd.to_datetime([date_by_series.get(s, pd.NaT) for s in series_ids])
    tune_mask = torch.as_tensor(dates < pd.Timestamp(args.tune_end))
    test_mask = ~tune_mask
    phases = torch.as_tensor(data["phases"], dtype=torch.long)

    ppo = DraftPolicy.load(args.ppo)
    bcp = DraftPolicy.load(args.bc)
    if ppo.config.n_heroes != table.n_heroes or bcp.config.n_heroes != table.n_heroes:
        raise SystemExit("hero-space mismatch")
    la = logits_for(ppo, data)
    lb = logits_for(bcp, data)

    def blend(weights: dict[int, float]) -> torch.Tensor:
        w = torch.tensor([weights.get(int(p), 0.5) for p in phases], dtype=torch.float32)
        return (1.0 - w).unsqueeze(1) * la + w.unsqueeze(1) * lb

    # Global weight on the tune period.
    global_grid = []
    for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
        s = score(blend({p: float(w) for p in range(4)}), data, tune_mask)
        global_grid.append({"w": float(w), **s})
    global_best = max(global_grid, key=lambda x: (x["top3"], -x["log_loss"]))

    # Per-phase weight on the tune period.
    phase_weights: dict[int, float] = {}
    phase_grid: dict[str, list] = {}
    for phase in range(4):
        mask = tune_mask & (phases == phase)
        rows = []
        for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
            s = score(blend({phase: float(w)}), data, mask)
            rows.append({"w": float(w), **s})
        best = max(rows, key=lambda x: (x["top3"], -x["log_loss"]))
        phase_weights[phase] = best["w"]
        phase_grid[PHASE_NAMES[phase]] = rows

    # Temperature scaling on the tune period (ranking unchanged).
    phase_logits = blend(phase_weights)
    temps = []
    for t in np.round(np.arange(0.5, 3.01, 0.05), 2):
        logp = F.log_softmax(phase_logits[tune_mask] / float(t), dim=-1)
        m = bc.rank_metrics(logp, data["actions"][tune_mask])
        temps.append({"T": float(t), **m})
    best_t = min(temps, key=lambda x: x["log_loss"])

    def calibrated(mask: torch.Tensor) -> dict:
        logp = F.log_softmax(phase_logits[mask] / best_t["T"], dim=-1)
        return bc.rank_metrics(logp, data["actions"][mask])

    result = {
        "issues": issues,
        "tune_decisions": int(tune_mask.sum()),
        "test_decisions": int(test_mask.sum()),
        "global_best": global_best,
        "global_w05": score(blend({p: 0.5 for p in range(4)}), data, test_mask),
        "phase_weights": {PHASE_NAMES[k]: v for k, v in phase_weights.items()},
        "phase_blend_test": score(blend(phase_weights), data, test_mask),
        "global_best_test": score(blend({p: global_best["w"] for p in range(4)}), data, test_mask),
        "global_grid_tune": global_grid,
        "phase_grid_tune": phase_grid,
        "temperature": best_t["T"],
        "phase_blend_test_calibrated": calibrated(test_mask),
        "temperature_grid_tune": temps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "tune": result["tune_decisions"],
        "test": result["test_decisions"],
        "global_best": global_best,
        "phase_weights": result["phase_weights"],
        "test_global_0.5": result["global_w05"],
        "test_global_best": result["global_best_test"],
        "test_phase_blend": result["phase_blend_test"],
        "temperature": result["temperature"],
        "test_phase_blend_calibrated": result["phase_blend_test_calibrated"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
