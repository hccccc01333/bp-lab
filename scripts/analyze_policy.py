"""Analyze a trained policy's series-level draft behaviour.

Outputs per-game value margins, role coverage, hero usage and series-score
splits.  This is the evidence for "did the agent learn BO7 resource
allocation?" beyond a single win-rate number.

Usage:
    python scripts/analyze_policy.py --policy runs/ppo/main_bo7_seed0/policy_final.pt \
        --episodes 48 --opponent meta
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import HeroTable  # noqa: E402
from kplbp.env.series import make_series  # noqa: E402
from kplbp.env.simulator import LinearSimulator, OutcomeSimulator  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.data.dapan import load_dapan_prior  # noqa: E402
from kplbp.models.outcome import OutcomeEnsemble  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR, REPORTS_DIR  # noqa: E402
from kplbp.rl.opponents import MetaOpponent, RandomOpponent  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=MODELS_DIR / "outcome_ensemble_full.joblib")
    parser.add_argument("--mode", choices=["linear", "ensemble"], default="linear")
    parser.add_argument("--dapan", type=Path, default=None)
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--opponent", choices=["meta", "random"], default="meta")
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--bo", type=int, default=7)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "policy_analysis.csv")
    args = parser.parse_args()

    policy = DraftPolicy.load(args.policy)
    ensemble = OutcomeEnsemble.load(args.simulator)
    import pyarrow.parquet as pq

    records = pq.read_table(args.heroes).to_pylist()
    dapan_prior = load_dapan_prior(args.dapan) if args.dapan is not None else None
    hero_table = HeroTable.from_records(
        records,
        ensemble.spec.hero_ids,
        dapan=dapan_prior,
        dapan_segment=args.dapan_segment,
        dapan_weight=args.dapan_weight,
    )
    value_model = HeroValueModel.from_records(
        records,
        hero_table.hero_ids,
        dapan=dapan_prior,
        dapan_segment=args.dapan_segment,
        dapan_weight=args.dapan_weight,
    )
    if args.mode == "linear":
        import gc

        sim = LinearSimulator(ensemble.models[0], ensemble.spec, year=2026, std=0.03)
        del ensemble
        gc.collect()
    else:
        sim = OutcomeSimulator(ensemble, year=2026)

    opponent = MetaOpponent() if args.opponent == "meta" else RandomOpponent()
    rng = np.random.default_rng(args.seed)
    rows = []
    for ep in range(args.episodes):
        learner_team = "A" if rng.random() < 0.5 else "B"
        first_blue = "A" if rng.random() < 0.5 else "B"
        series = make_series(
            hero_table,
            sim,
            bo=args.bo,
            ban_count=5,
            seed=int(rng.integers(0, 2**31 - 1)),
            first_blue=first_blue,
            year=2026,
            value_model=value_model,
        )
        while not series.done:
            if series.current_team == learner_team:
                action, _, _, _ = policy.act(series.observe(), deterministic=False)
                series.step(int(action[0]))
            else:
                series.step(opponent.act(series.observe(), rng))
        for h in series.history:
            learner_blue = h["blue_team"] == learner_team
            own = h["blue_picks"] if learner_blue else h["red_picks"]
            opp = h["red_picks"] if learner_blue else h["blue_picks"]
            rows.append(
                {
                    "episode": ep,
                    "game_index": h["game_index"],
                    "blind": h["blind"],
                    "learner_blue": learner_blue,
                    "series_score_own": h["score_after"][learner_team],
                    "series_score_opp": h["score_after"]["B" if learner_team == "A" else "A"],
                    "value_own": value_model.comp_value(own),
                    "value_opp": value_model.comp_value(opp),
                    "value_margin": value_model.value_margin(own, opp),
                    "role_coverage": value_model.role_coverage(own),
                    "learner_won_game": h["winner"] == learner_team,
                    "learner_won_series": series.series_winner == learner_team,
                    "p_blue": h["p_blue"],
                    "p_std": h["p_std"],
                    "own_picks": "|".join(map(str, own)),
                    "opp_picks": "|".join(map(str, opp)),
                }
            )

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summary = {
        "episodes": args.episodes,
        "opponent": args.opponent,
        "series_win_rate": float(df.groupby("episode")["learner_won_series"].first().mean()),
        "game_win_rate": float(df["learner_won_game"].mean()),
        "mean_value_margin": float(df["value_margin"].mean()),
        "mean_role_coverage": float(df["role_coverage"].mean()),
        "by_game_index": {
            int(k): {
                "n": int(len(g)),
                "value_margin": float(g["value_margin"].mean()),
                "role_coverage": float(g["role_coverage"].mean()),
                "game_win_rate": float(g["learner_won_game"].mean()),
            }
            for k, g in df.groupby("game_index")
        },
    }
    summary_path = args.out.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
