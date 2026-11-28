"""How much win-probability spread does the simulator give different drafts?

If random and meta drafts produce nearly identical P(blue wins), the RL reward
has little draft signal and any apparent learning is noise exploitation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
from kplbp.env.simulator import OutcomeSimulator  # noqa: E402
from kplbp.models.outcome import OutcomeEnsemble  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR  # noqa: E402
from kplbp.rl.opponents import MetaOpponent, RandomOpponent  # noqa: E402


def draw(hero_table, opponent_blue, opponent_red, rng, n=300):
    sims = []
    for _ in range(n):
        state = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=False, bo=1)
        while not state.done:
            opp = opponent_blue if state.current_side == "blue" else opponent_red
            obs = state.observe()
            state.apply(opp.act(obs, rng))
        blue, red = state.final_lineups()
        sims.append((blue, red))
    return sims


def main():
    ensemble = OutcomeEnsemble.load(MODELS_DIR / "outcome_ensemble_full.joblib")
    hero_table = HeroTable.from_frame(pd.read_parquet(HEROES_PARQUET), ensemble.spec.hero_ids)
    sim = OutcomeSimulator(ensemble, year=2026, beta=0.0)
    rng = np.random.default_rng(0)

    configs = {
        "random_vs_random": (RandomOpponent(), RandomOpponent()),
        "meta_vs_meta": (MetaOpponent(), MetaOpponent()),
        "meta_vs_random": (MetaOpponent(), RandomOpponent()),
    }
    for name, (ob, orr) in configs.items():
        drafts = draw(hero_table, ob, orr, rng, n=250)
        probs, stds = [], []
        for blue, red in drafts:
            p, s = sim.predict(blue, red, elo_diff=0.0, game_index=1, score_diff=0)
            probs.append(p)
            stds.append(s)
        probs = np.array(probs)
        stds = np.array(stds)
        print(
            f"{name:18s} mean={probs.mean():.4f} std={probs.std():.4f} "
            f"min={probs.min():.4f} max={probs.max():.4f} "
            f"unc_mean={stds.mean():.4f}"
        )

    # Historical calibration on the holdout games: are the predicted
    # probabilities spread out at all?
    games = pd.read_parquet("data/processed/games.parquet")
    games = games[(games["ban_count"] == 5) & (games["year"] >= 2024)].copy()
    games = games[games["elo_diff_blue"].notna()]
    sample = games.sample(300, random_state=0)
    ps = []
    for row in sample.itertuples(index=False):
        p, _ = sim.predict(
            list(row.picks_blue),
            list(row.picks_red),
            elo_diff=float(row.elo_diff_blue),
            game_index=int(row.game_index),
            score_diff=int(row.series_score_blue_before - row.series_score_red_before),
        )
        ps.append(p)
    ps = np.array(ps)
    y = sample["blue_win"].to_numpy()
    print(
        f"historical sample  mean_p={ps.mean():.4f} std_p={ps.std():.4f} "
        f"min={ps.min():.4f} max={ps.max():.4f} base={y.mean():.4f}"
    )


if __name__ == "__main__":
    main()
