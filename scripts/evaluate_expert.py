"""Measure expert agreement of a policy on held-out KPL draft states.

The 2026 season is replayed with the real KPL sequence and global-BP pools.
For every decision point the policy's top-1/top-3 are compared with the
professional action.  A second policy can be blended in at inference time:

    logits = (1 - w) * policy_a + w * policy_b

Usage:
    python scripts/evaluate_expert.py --policy runs/ppo/main_bo7_seed0_cont3/policy_final.pt
    python scripts/evaluate_expert.py --policy PPO.pt --policy2 runs/bc_kpl/policy_bc.pt --blend-weight 0.4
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

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.data.dapan import load_dapan_prior  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET, REPORTS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy, PhaseBlendedPolicy  # noqa: E402
import train_bc_kpl as bc  # noqa: E402


def policy_logits(policy: DraftPolicy, hf, gf, mask):
    prior = policy.prior_logits(hf, gf, mask) if policy.config.use_prior else None
    logits, value = policy.forward(hf, gf, mask, prior=prior)
    return logits, value


class BlendPolicy(torch.nn.Module):
    def __init__(self, a: DraftPolicy, b: DraftPolicy, weight: float):
        super().__init__()
        self.a = a
        self.b = b
        self.weight = float(weight)
        self.config = a.config

    def forward(self, hf, gf, mask, prior=None):
        la, va = policy_logits(self.a, hf, gf, mask)
        lb, vb = policy_logits(self.b, hf, gf, mask)
        return (1.0 - self.weight) * la + self.weight * lb, (1.0 - self.weight) * va + self.weight * vb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy2", type=Path, default=None)
    parser.add_argument("--blend-weight", type=float, default=0.0)
    parser.add_argument("--phase-weights", type=str, default=None, help="ban1,pick1,ban2,pick2")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--games", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--leagues", type=Path, default=LEAGUES_PARQUET)
    parser.add_argument("--hero-space", type=Path, default=Path("data/models/feature_spec_full.json"))
    parser.add_argument("--meta", type=Path, default=None)
    parser.add_argument("--meta-mode", choices=["train", "full"], default="train")
    parser.add_argument("--dapan", type=Path, default=None)
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--test-year", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(1)
    df = pd.read_parquet(args.games)
    df = df[(df["ban_count"] == 5) & (df["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(args.leagues)
    if "league_name" in leagues.columns:
        df = df.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    df = df.sort_values(["match_id", "game_no"])
    test_start = pd.Timestamp(f"{args.test_year}-01-01")
    train_all = df[df["date"] < test_start].copy()
    test = df[df["date"] >= test_start].copy()

    hero_ids = sorted(int(h) for h in json.loads(args.hero_space.read_text(encoding="utf-8"))["hero_ids"])
    heroes = pd.read_parquet(args.heroes)
    dapan = load_dapan_prior(args.dapan) if args.dapan is not None else None
    if args.meta_mode == "full":
        table = HeroTable.from_records(
            heroes.to_dict("records"), hero_ids,
            dapan=dapan, dapan_segment=args.dapan_segment, dapan_weight=args.dapan_weight,
        )
    else:
        table = bc.build_hero_table(
            hero_ids, train_all, heroes,
            dapan=dapan, dapan_segment=args.dapan_segment, dapan_weight=args.dapan_weight,
        )
    if args.meta is not None:
        apply_meta_override(table, args.meta)

    test_samples, test_issues = bc.extract(test, table)
    data = bc.to_tensors(test_samples, table)
    del test_samples

    policy = DraftPolicy.load(args.policy)
    if policy.config.n_heroes != table.n_heroes:
        raise SystemExit(f"policy heroes={policy.config.n_heroes} table={table.n_heroes}")
    model = policy
    if args.policy2 is not None:
        policy2 = DraftPolicy.load(args.policy2)
        if policy2.config.n_heroes != table.n_heroes:
            raise SystemExit(f"policy2 heroes={policy2.config.n_heroes} table={table.n_heroes}")
        if args.phase_weights:
            weights = [float(x) for x in args.phase_weights.split(",")]
            model = PhaseBlendedPolicy(policy, policy2, weights, args.temperature)
        else:
            model = BlendPolicy(policy, policy2, args.blend_weight)
    model.eval()

    logps = []
    with torch.no_grad():
        for start in range(0, len(data["actions"]), 256):
            idx = slice(start, min(start + 256, len(data["actions"])))
            hf, gf, mask = bc.batch_features(data, torch.arange(start, min(start + 256, len(data["actions"]))))
            logits, _ = model(hf, gf, mask)
            logps.append(F.log_softmax(logits, dim=-1))
    logp = torch.cat(logps, dim=0)

    result = {
        "overall": bc.rank_metrics(logp, data["actions"]),
        "pick": bc.subset_metrics(logp, data, "kinds", "pick"),
        "ban": bc.subset_metrics(logp, data, "kinds", "ban"),
        "ban1": bc.subset_metrics(logp, data, "phases", 0),
        "pick1": bc.subset_metrics(logp, data, "phases", 1),
        "ban2": bc.subset_metrics(logp, data, "phases", 2),
        "pick2": bc.subset_metrics(logp, data, "phases", 3),
        "random": bc.random_metrics(data["mask"]),
        "frequency": bc.frequency_metrics(train_all, hero_ids, data),
        "meta": bc.meta_metrics(data),
        "test_replay": test_issues,
        "policy": str(args.policy),
        "policy2": str(args.policy2) if args.policy2 else None,
        "blend_weight": args.blend_weight if args.policy2 else None,
        "dapan_segment": args.dapan_segment if args.dapan else None,
        "dapan_weight": args.dapan_weight if args.dapan else None,
        "phase_weights": args.phase_weights,
        "temperature": args.temperature,
    }
    summary = {
        k: result[k]
        for k in ("overall", "pick", "ban", "ban1", "pick1", "ban2", "pick2", "frequency", "meta")
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[expert] wrote {args.out}")


if __name__ == "__main__":
    main()
