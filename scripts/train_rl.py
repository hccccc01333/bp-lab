"""Train a maskable-PPO self-play BP agent.

Examples:
    python scripts/train_rl.py --smoke
    python scripts/train_rl.py --updates 100 --episodes 32 --bo 7
    python scripts/train_rl.py --bo 5 --ban-count 5 --updates 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.simulator import LinearSimulator, OutcomeSimulator  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.data.combo_value import ComboValueModel  # noqa: E402
from kplbp.data.dapan import load_dapan_prior  # noqa: E402
from kplbp.models.outcome import OutcomeEnsemble  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR, RUNS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy, PolicyConfig, clone_policy  # noqa: E402
from kplbp.rl.selfplay import TrainConfig, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, default=MODELS_DIR / "outcome_ensemble_full.joblib")
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--bo", type=int, default=7)
    parser.add_argument("--ban-count", type=int, default=5)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--prior-coef", type=float, default=0.1)
    parser.add_argument("--prior-temperature", type=float, default=0.7)
    parser.add_argument("--uncertainty-penalty", type=float, default=1.0)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON file with exact TrainConfig fields (for paired baselines)")
    parser.add_argument("--combo-table", type=Path, default=None)
    parser.add_argument("--cf-combo-weight", type=float, default=0.0)
    parser.add_argument("--phase-reward", type=float, default=0.1)
    parser.add_argument("--series-reward", type=float, default=0.3)
    parser.add_argument("--entropy-coef", type=float, default=0.003)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--init-policy", type=Path, default=None)
    parser.add_argument("--bc-anchor", type=Path, default=None)
    parser.add_argument("--bc-meta", type=Path, default=None)
    parser.add_argument("--bc-coef", type=float, default=0.0)
    parser.add_argument("--p-bc", type=float, default=0.2)
    parser.add_argument("--dapan", type=Path, default=None)
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--simulator-mode", choices=["linear", "ensemble"], default="linear")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="2 updates, 4 episodes, 4 eval episodes")
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.smoke:
        args.updates = 2
        args.episodes = 4
        args.eval_episodes = 4
        args.eval_every = 1

    ensemble = OutcomeEnsemble.load(args.simulator)
    hero_records = pq.read_table(args.heroes).to_pylist()
    dapan_prior = load_dapan_prior(args.dapan) if args.dapan is not None else None
    hero_table = HeroTable.from_records(
        hero_records,
        ensemble.spec.hero_ids,
        dapan=dapan_prior,
        dapan_segment=args.dapan_segment,
        dapan_weight=args.dapan_weight,
    )
    value_model = HeroValueModel.from_records(
        hero_records,
        hero_table.hero_ids,
        dapan=dapan_prior,
        dapan_segment=args.dapan_segment,
        dapan_weight=args.dapan_weight,
    )
    combo_model = ComboValueModel.load(args.combo_table) if args.combo_table is not None else None
    if combo_model is not None:
        print(f"[rl] combo table: {args.combo_table} pairs={len(combo_model.lut)}")
    meta_path = args.bc_meta
    if meta_path is None and args.bc_anchor is not None:
        candidate = args.bc_anchor.parent / "hero_meta.npz"
        if candidate.exists():
            meta_path = candidate
    if meta_path is not None:
        apply_meta_override(hero_table, meta_path)
        print(f"[rl] bc meta override: {meta_path}")
    if args.simulator_mode == "linear":
        import gc

        spec = ensemble.spec
        linear = ensemble.models[0]
        del ensemble
        gc.collect()
        simulator = LinearSimulator(
            linear, spec, year=args.year, std=0.03, beta=args.uncertainty_penalty
        )
    else:
        simulator = OutcomeSimulator(ensemble, year=args.year, beta=args.uncertainty_penalty)

    anchor = DraftPolicy.load(args.bc_anchor) if args.bc_anchor is not None else None
    if anchor is not None and anchor.config.n_heroes != hero_table.n_heroes:
        raise SystemExit(
            f"BC anchor heroes={anchor.config.n_heroes} != simulator heroes={hero_table.n_heroes}"
        )
    if args.init_policy is not None:
        policy = DraftPolicy.load(args.init_policy)
        if policy.config.n_heroes != hero_table.n_heroes:
            raise SystemExit(
                f"init policy heroes={policy.config.n_heroes} != simulator heroes={hero_table.n_heroes}"
            )
    elif anchor is not None:
        policy = clone_policy(anchor)
    else:
        policy = DraftPolicy(PolicyConfig(n_heroes=hero_table.n_heroes))
    if args.config is not None:
        cfg_kwargs = json.loads(args.config.read_text(encoding="utf-8"))
        # The paired experiment differs from baseline ONLY in this field.
        cfg_kwargs["cf_combo_weight"] = args.cf_combo_weight
        cfg_kwargs["seed"] = args.seed
        config = TrainConfig(**cfg_kwargs)
        print(f"[rl] config from {args.config} (cf_combo_weight={args.cf_combo_weight})")
    else:
        config = TrainConfig(
        updates=args.updates,
        episodes_per_update=args.episodes,
        bo=args.bo,
        ban_count=args.ban_count,
        eval_episodes=args.eval_episodes,
        eval_every=args.eval_every,
        lr=args.lr,
        save_every=args.save_every,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        seed=args.seed,
        prior_coef=args.prior_coef,
        prior_temperature=args.prior_temperature,
        bc_coef=args.bc_coef,
        p_bc=args.p_bc,
        uncertainty_penalty=args.uncertainty_penalty,
        value_weight=args.value_weight,
        cf_combo_weight=args.cf_combo_weight,
        phase_reward=args.phase_reward,
        series_reward=args.series_reward,
    )
    run_dir = args.out or (RUNS_DIR / "ppo" / f"bo{args.bo}_seed{args.seed}")
    print(f"[rl] heroes={hero_table.n_heroes} simulator={args.simulator}")
    if dapan_prior is not None:
        covered = sum(1 for h in hero_table.hero_ids if h in dapan_prior)
        print(f"[rl] dapan={args.dapan} segment={args.dapan_segment} covered={covered}/{hero_table.n_heroes}")
    print(f"[rl] run_dir={run_dir}")
    trainer = train(
        policy, hero_table, simulator, config, run_dir,
        value_model=value_model, anchor_policy=anchor, combo_model=combo_model,
    )
    print(f"[rl] final checkpoint: {trainer.run_dir / 'policy_final.pt'}")


if __name__ == "__main__":
    main()
