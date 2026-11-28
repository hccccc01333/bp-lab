"""Evaluate a trained BP policy against fixed opponents.

Example:
    python scripts/evaluate.py --policy runs/ppo/value_bo7_seed0/policy_final.pt \
        --simulator data/models/outcome_ensemble_full.joblib \
        --independent data/models/outcome_ensemble.joblib \
        --episodes 64 --bo 7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.series import make_series  # noqa: E402
from kplbp.env.simulator import LinearSimulator, OutcomeSimulator, WinSimulator  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.data.dapan import load_dapan_prior  # noqa: E402
from kplbp.models.outcome import OutcomeEnsemble  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR, REPORTS_DIR  # noqa: E402
from kplbp.rl.opponents import MetaOpponent, RandomOpponent, ValueGreedyOpponent  # noqa: E402
from kplbp.rl.policy import BlendedPolicy, DraftPolicy, PhaseBlendedPolicy  # noqa: E402
from kplbp.rl.selfplay import wilson_ci  # noqa: E402


def evaluate(
    policy: DraftPolicy,
    opponent,
    hero_table: HeroTable,
    simulator: WinSimulator,
    value_model: HeroValueModel | None,
    bo: int,
    ban_count: int,
    n_episodes: int,
    seed: int,
    year: int,
    deterministic: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    meta_top = set(
        int(hero_table.hero_ids[i])
        for i in np.argsort(-hero_table.meta_pick_rate)[:10].tolist()
    )
    series_wins = 0
    game_wins = 0
    games = 0
    value_margins: list[float] = []
    coverages: list[float] = []
    learner_picks_all: list[int] = []

    for _ in range(n_episodes):
        learner_team = "A" if rng.random() < 0.5 else "B"
        first_blue = "A" if rng.random() < 0.5 else "B"
        series = make_series(
            hero_table,
            simulator,
            bo=bo,
            ban_count=ban_count,
            seed=int(rng.integers(0, 2**31 - 1)),
            first_blue=first_blue,
            year=year,
            value_model=value_model,
        )
        while not series.done:
            if series.current_team == learner_team:
                action, _, _, _ = policy.act(series.observe(), deterministic=deterministic)
                series.step(int(action[0]))
            else:
                series.step(opponent.act(series.observe(), rng))
        if series.series_winner == learner_team:
            series_wins += 1
        for h in series.history:
            games += 1
            if h["winner"] == learner_team:
                game_wins += 1
            learner_is_blue = h["blue_team"] == learner_team
            own = h["blue_picks"] if learner_is_blue else h["red_picks"]
            opp = h["red_picks"] if learner_is_blue else h["blue_picks"]
            learner_picks_all.extend(own)
            if value_model is not None:
                value_margins.append(value_model.value_margin(own, opp))
                coverages.append(value_model.role_coverage(own))

    lo, hi = wilson_ci(series_wins, n_episodes)
    meta_share = (
        float(np.mean([p in meta_top for p in learner_picks_all])) if learner_picks_all else 0.0
    )
    return {
        "n_series": n_episodes,
        "series_wins": series_wins,
        "series_win_rate": series_wins / max(1, n_episodes),
        "series_ci_low": lo,
        "series_ci_high": hi,
        "n_games": games,
        "game_win_rate": game_wins / max(1, games),
        "mean_value_margin": float(np.mean(value_margins)) if value_margins else None,
        "mean_role_coverage": float(np.mean(coverages)) if coverages else None,
        "unique_learner_heroes": int(len(set(learner_picks_all))),
        "learner_picks": int(len(learner_picks_all)),
        "top10_meta_share": meta_share,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy2", type=Path, default=None)
    parser.add_argument("--blend-weight", type=float, default=0.0)
    parser.add_argument("--phase-weights", type=str, default=None, help="ban1,pick1,ban2,pick2")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--simulator", type=Path, default=MODELS_DIR / "outcome_ensemble_full.joblib")
    parser.add_argument("--independent", type=Path, default=None)
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--bo", type=int, default=7)
    parser.add_argument("--mode", choices=["linear", "ensemble"], default="linear")
    parser.add_argument("--dapan", type=Path, default=None)
    parser.add_argument("--meta", type=Path, default=None)
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--ban-count", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    policy = DraftPolicy.load(args.policy)
    if args.policy2 is not None:
        policy2 = DraftPolicy.load(args.policy2)
        if args.phase_weights:
            weights = [float(x) for x in args.phase_weights.split(",")]
            policy = PhaseBlendedPolicy(policy, policy2, weights, args.temperature)
            print(f"[eval] phase blend {args.policy} + {weights} * {args.policy2} T={args.temperature}")
        else:
            policy = BlendedPolicy(policy, policy2, args.blend_weight)
            print(f"[eval] blend {args.policy} + {args.blend_weight:.2f} * {args.policy2}")
    ensemble = OutcomeEnsemble.load(args.simulator)
    heroes = pd.read_parquet(args.heroes)
    dapan_prior = load_dapan_prior(args.dapan) if args.dapan is not None else None
    hero_table = HeroTable.from_frame(heroes, ensemble.spec.hero_ids)
    value_model = HeroValueModel.from_frame(heroes, hero_table.hero_ids)
    if dapan_prior is not None:
        # Rebuild with the dapan blend; the policy must have been trained with
        # the same hero-table meta features for a like-for-like evaluation.
        hero_table = HeroTable.from_records(
            heroes.to_dict("records"),
            ensemble.spec.hero_ids,
            dapan=dapan_prior,
            dapan_segment=args.dapan_segment,
            dapan_weight=args.dapan_weight,
        )
        value_model = HeroValueModel.from_records(
            heroes.to_dict("records"),
            hero_table.hero_ids,
            dapan=dapan_prior,
            dapan_segment=args.dapan_segment,
            dapan_weight=args.dapan_weight,
        )
    if args.meta is not None:
        apply_meta_override(hero_table, args.meta)
    if policy.config.n_heroes != hero_table.n_heroes:
        raise SystemExit(
            f"hero mismatch: policy={policy.config.n_heroes}, simulator={hero_table.n_heroes}"
        )
    if args.mode == "linear":
        import gc

        spec = ensemble.spec
        linear = ensemble.models[0]
        del ensemble
        gc.collect()
        sim = LinearSimulator(linear, spec, year=args.year, std=0.03)
    else:
        sim = OutcomeSimulator(ensemble, year=args.year)

    results: dict[str, dict] = {}
    for simulator_name, sim_obj in [("train", sim)]:
        for opponent_name, opponent in [
            ("random", RandomOpponent()),
            ("meta_det", MetaOpponent(temperature=0.7, deterministic=True)),
            ("meta_sample", MetaOpponent(temperature=0.7, deterministic=False)),
            ("value_greedy", ValueGreedyOpponent(value_model, deterministic=True)),
        ]:
            key = f"{simulator_name}/{opponent_name}"
            results[key] = evaluate(
                policy,
                opponent,
                hero_table,
                sim_obj,
                value_model,
                bo=args.bo,
                ban_count=args.ban_count,
                n_episodes=args.episodes,
                seed=args.seed,
                year=args.year,
            )
            print(key, json.dumps(results[key], ensure_ascii=False))

    if args.independent is not None:
        ind_ensemble = OutcomeEnsemble.load(args.independent)
        if args.mode == "linear":
            ind_sim = LinearSimulator(ind_ensemble.models[0], ind_ensemble.spec, year=args.year, std=0.03)
        else:
            ind_sim = OutcomeSimulator(ind_ensemble, year=args.year)
        for opponent_name, opponent in [
            ("random", RandomOpponent()),
            ("meta_det", MetaOpponent(temperature=0.7, deterministic=True)),
        ]:
            key = f"independent/{opponent_name}"
            results[key] = evaluate(
                policy,
                opponent,
                hero_table,
                ind_sim,
                value_model,
                bo=args.bo,
                ban_count=args.ban_count,
                n_episodes=args.episodes,
                seed=args.seed,
                year=args.year,
            )
            print(key, json.dumps(results[key], ensure_ascii=False))

    out = args.out or (REPORTS_DIR / f"eval_{args.policy.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
