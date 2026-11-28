"""Self-play PPO training loop for KPL drafts.

The learner controls one team for the whole series; the opponent is drawn from
a league of {current policy, past snapshots, random, meta}.  The learner's
team is randomised per episode, so the same weights learn both blue and red.
"""

from __future__ import annotations

import gc
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np  # noqa: E402

from ..env.draft import HeroTable
from ..env.series import SeriesState, make_series
from ..env.simulator import WinSimulator
from ..env.value import HeroValueModel
from ..paths import RUNS_DIR, ensure_dirs
from .opponents import MetaOpponent, NeuralOpponent, RandomOpponent, SnapshotPool
from .policy import DraftPolicy, clone_policy
from .ppo import PPOConfig, PPOUpdater, Rollout

if TYPE_CHECKING:
    from ..data.combo_value import ComboValueModel


@dataclass
class TrainConfig:
    updates: int = 100
    episodes_per_update: int = 32
    bo: int = 7
    ban_count: int = 5
    year: int = 2026
    phase_reward: float = 0.25
    series_reward: float = 1.0
    uncertainty_penalty: float = 1.0
    value_weight: float = 1.0
    cf_combo_weight: float = 0.0
    p_current: float = 0.45
    p_snapshot: float = 0.2
    p_baseline: float = 0.15
    p_bc: float = 0.2
    snapshot_every: int = 10
    max_snapshots: int = 8
    eval_every: int = 10
    eval_episodes: int = 32
    eval_deterministic: bool = True
    save_every: int = 10
    seed: int = 0
    # PPO
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 64
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    prior_coef: float = 0.1
    prior_temperature: float = 0.7
    bc_coef: float = 0.0


@dataclass
class EpisodeResult:
    rollout: Rollout
    learner_team: str
    series_winner: str | None
    learner_won: bool
    n_games: int
    n_learner_steps: int
    last_p_std: float
    mean_value_margin: float = 0.0


def _choose_opponent(
    config: TrainConfig,
    policy: DraftPolicy,
    snapshots: SnapshotPool,
    rng: np.random.Generator,
    bc_opponent=None,
):
    u = rng.random()
    if bc_opponent is not None and u < config.p_bc:
        return bc_opponent
    u -= config.p_bc if bc_opponent is not None else 0.0
    if u < config.p_current:
        return NeuralOpponent(policy, name="self", deterministic=False, eval_mode=False)
    u -= config.p_current
    if u < config.p_snapshot:
        snap = snapshots.sample(rng)
        if snap is not None:
            return snap
    return RandomOpponent() if rng.random() < 0.5 else MetaOpponent()


def collect_episode(
    policy: DraftPolicy,
    opponent,
    hero_table: HeroTable,
    simulator: WinSimulator,
    config: TrainConfig,
    rng: np.random.Generator,
    value_model: HeroValueModel | None = None,
    combo_model: "ComboValueModel | None" = None,
) -> EpisodeResult:
    learner_team = "A" if rng.random() < 0.5 else "B"
    first_blue = "A" if rng.random() < 0.5 else "B"
    series = make_series(
        hero_table,
        simulator,
        bo=config.bo,
        ban_count=config.ban_count,
        seed=int(rng.integers(0, 2**31 - 1)),
        first_blue=first_blue,
        year=config.year,
        phase_reward=config.phase_reward,
        series_reward=config.series_reward,
        uncertainty_penalty=config.uncertainty_penalty,
        value_model=value_model,
        value_weight=config.value_weight,
        combo_model=combo_model,
    )
    rollout = Rollout()
    last_idx: int | None = None
    last_p_std = 0.0
    value_margins: list[float] = []

    while not series.done:
        acting_team = series.current_team
        if acting_team == learner_team:
            obs = series.observe()
            action, log_prob, value, _ = policy.act(obs)
            idx = rollout.add(obs, int(action[0]), float(log_prob[0]), float(value[0]))
            last_idx = idx
            result = series.step(int(action[0]))
        else:
            obs = series.observe()
            action = opponent.act(obs, rng)
            result = series.step(int(action))

        if result.game_over:
            if last_idx is not None:
                game_r = 1.0 if result.last_game_winner == learner_team else -1.0
                rollout.rewards[last_idx] += config.phase_reward * game_r
                if result.value_margin_blue is not None:
                    just_blue = series.history[-1]["blue_team"]
                    learner_value = (
                        result.value_margin_blue
                        if just_blue == learner_team
                        else -result.value_margin_blue
                    )
                    value_margins.append(float(learner_value))
                    rollout.rewards[last_idx] += config.value_weight * float(learner_value)
                if result.combo_margin_blue is not None:
                    just_blue = series.history[-1]["blue_team"]
                    learner_combo = (
                        result.combo_margin_blue
                        if just_blue == learner_team
                        else -result.combo_margin_blue
                    )
                    rollout.rewards[last_idx] += config.cf_combo_weight * float(learner_combo)
            if result.series_over:
                if last_idx is not None:
                    series_r = 1.0 if result.series_winner == learner_team else -1.0
                    rollout.rewards[last_idx] += config.series_reward * series_r
                    p_stds = [float(h.get("p_std") or 0.0) for h in series.history]
                    mean_std = float(np.mean(p_stds)) if p_stds else 0.0
                    rollout.rewards[last_idx] -= config.uncertainty_penalty * mean_std
                    last_p_std = mean_std
                    rollout.dones[last_idx] = 1.0
                break
            last_idx = None

    if rollout.dones:
        rollout.dones[-1] = 1.0

    return EpisodeResult(
        rollout=rollout,
        learner_team=learner_team,
        series_winner=series.series_winner,
        learner_won=series.series_winner == learner_team,
        n_games=len(series.history),
        n_learner_steps=len(rollout),
        last_p_std=last_p_std,
        mean_value_margin=float(np.mean(value_margins)) if value_margins else 0.0,
    )


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def evaluate_policy(
    policy: DraftPolicy,
    opponent,
    hero_table: HeroTable,
    simulator: WinSimulator,
    bo: int,
    ban_count: int,
    n_episodes: int,
    seed: int,
    deterministic: bool = True,
    year: int = 2026,
    value_model: HeroValueModel | None = None,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    wins = 0
    games = 0
    value_margins: list[float] = []
    coverages: list[float] = []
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
            wins += 1
        games += len(series.history)
        if value_model is not None:
            for h in series.history:
                learner_is_blue = h["blue_team"] == learner_team
                own = h["blue_picks"] if learner_is_blue else h["red_picks"]
                opp = h["red_picks"] if learner_is_blue else h["blue_picks"]
                value_margins.append(value_model.value_margin(own, opp))
                coverages.append(value_model.role_coverage(own))
    lo, hi = wilson_ci(wins, n_episodes)
    return {
        "n": n_episodes,
        "wins": wins,
        "win_rate": wins / max(1, n_episodes),
        "ci_low": lo,
        "ci_high": hi,
        "mean_games": games / max(1, n_episodes),
        "mean_value_margin": float(np.mean(value_margins)) if value_margins else "",
        "mean_role_coverage": float(np.mean(coverages)) if coverages else "",
    }


class SelfPlayTrainer:
    def __init__(
        self,
        policy: DraftPolicy,
        hero_table: HeroTable,
        simulator: WinSimulator,
        config: TrainConfig,
        run_dir: Path | None = None,
        value_model: HeroValueModel | None = None,
        anchor_policy: DraftPolicy | None = None,
        combo_model: "ComboValueModel | None" = None,
    ):
        ensure_dirs()
        self.policy = policy
        self.hero_table = hero_table
        self.simulator = simulator
        self.config = config
        self.value_model = value_model
        self.anchor_policy = anchor_policy
        self.combo_model = combo_model
        self.bc_opponent = (
            NeuralOpponent(clone_policy(anchor_policy), name="bc", eval_mode=True)
            if anchor_policy is not None
            else None
        )
        self.run_dir = run_dir or (RUNS_DIR / "ppo" / f"run_{config.seed}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(config.seed)
        self.ppo = PPOUpdater(
            policy,
            PPOConfig(
                lr=config.lr,
                gamma=config.gamma,
                lam=config.lam,
                clip=config.clip,
                epochs=config.epochs,
                minibatch=config.minibatch,
                value_coef=config.value_coef,
                entropy_coef=config.entropy_coef,
                max_grad_norm=config.max_grad_norm,
                target_kl=config.target_kl,
                prior_coef=config.prior_coef,
                prior_temperature=config.prior_temperature,
                bc_coef=config.bc_coef,
            ),
            anchor=anchor_policy,
        )
        self.snapshots = SnapshotPool(max_size=config.max_snapshots)
        self.metrics_path = self.run_dir / "metrics.csv"
        self.eval_path = self.run_dir / "eval.csv"
        self._init_csvs()

    def _init_csvs(self) -> None:
        with open(self.metrics_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(
                "update,episodes,train_win_rate,mean_episode_return,mean_games,"
                "mean_learner_steps,mean_value_margin,policy_loss,value_loss,entropy,approx_kl,clip_frac,"
                "mean_reward,mean_return,prior_kl,early_stop\n"
            )
        with open(self.eval_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(
                "update,opponent,n,wins,win_rate,ci_low,ci_high,mean_games,mean_value_margin,mean_role_coverage\n"
            )

    def _log_metrics(self, row: dict) -> None:
        keys = [
            "update",
            "episodes",
            "train_win_rate",
            "mean_episode_return",
            "mean_games",
            "mean_learner_steps",
            "mean_value_margin",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_frac",
            "mean_reward",
            "mean_return",
            "prior_kl",
            "bc_kl",
            "early_stop",
        ]
        with open(self.metrics_path, "a", encoding="utf-8", newline="") as fh:
            fh.write(",".join(str(row.get(k, "")) for k in keys) + "\n")

    def _log_eval(self, row: dict) -> None:
        keys = ["update", "opponent", "n", "wins", "win_rate", "ci_low", "ci_high", "mean_games"]
        with open(self.eval_path, "a", encoding="utf-8", newline="") as fh:
            fh.write(",".join(str(row.get(k, "")) for k in keys) + "\n")

    def save(self, tag: str) -> Path:
        path = self.run_dir / f"policy_{tag}.pt"
        self.policy.save(path)
        (self.run_dir / "train_config.json").write_text(
            json.dumps(asdict(self.config), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    def train(self) -> None:
        cfg = self.config
        episode_returns: list[float] = []
        for update in range(1, cfg.updates + 1):
            rollout = Rollout()
            ep_results: list[EpisodeResult] = []
            for _ in range(cfg.episodes_per_update):
                opponent = _choose_opponent(
                    cfg, self.policy, self.snapshots, self.rng, self.bc_opponent
                )
                ep = collect_episode(
                    self.policy,
                    opponent,
                    self.hero_table,
                    self.simulator,
                    cfg,
                    self.rng,
                    value_model=self.value_model,
                    combo_model=self.combo_model,
                )
                if len(ep.rollout) == 0:
                    continue
                rollout.extend(ep.rollout)
                ep_results.append(ep)
                episode_returns.append(float(np.sum(ep.rollout.rewards)))

            if len(rollout) == 0:
                continue

            self.policy.train()
            ppo_metrics = self.ppo.update(rollout)
            self.policy.eval()
            del rollout
            gc.collect()

            win_rate = float(np.mean([e.learner_won for e in ep_results])) if ep_results else 0.0
            row = {
                "update": update,
                "episodes": len(ep_results),
                "train_win_rate": win_rate,
                "mean_episode_return": float(np.mean(episode_returns[-len(ep_results) :])),
                "mean_games": float(np.mean([e.n_games for e in ep_results])),
                "mean_learner_steps": float(np.mean([e.n_learner_steps for e in ep_results])),
                "mean_value_margin": float(np.mean([e.mean_value_margin for e in ep_results])),
                **{k: ppo_metrics.get(k, "") for k in (
                    "policy_loss",
                    "value_loss",
                    "entropy",
                    "approx_kl",
                    "clip_frac",
                    "mean_reward",
                    "mean_return",
                    "prior_kl",
                    "bc_kl",
                    "early_stop",
                )},
            }
            self._log_metrics(row)
            print(
                f"[ppo] update {update:4d} win={win_rate:.3f} "
                f"ret={row['mean_episode_return']:.3f} "
                f"pi={ppo_metrics.get('policy_loss', 0):.4f} "
                f"v={ppo_metrics.get('value_loss', 0):.4f} "
                f"ent={ppo_metrics.get('entropy', 0):.4f} "
                f"kl={ppo_metrics.get('approx_kl', 0):.4f} "
                f"bc_kl={ppo_metrics.get('bc_kl', 0):.4f}"
            )

            self.snapshots.maybe_add(self.policy, update, cfg.snapshot_every)

            if update % cfg.save_every == 0 or update == cfg.updates:
                self.save(f"{update:05d}")
                self.save("latest")

            if update % cfg.eval_every == 0 or update == cfg.updates:
                random_metrics = evaluate_policy(
                    self.policy,
                    RandomOpponent(),
                    self.hero_table,
                    self.simulator,
                    bo=cfg.bo,
                    ban_count=cfg.ban_count,
                    n_episodes=cfg.eval_episodes,
                    seed=cfg.seed + update * 17 + 1,
                    deterministic=cfg.eval_deterministic,
                    year=cfg.year,
                    value_model=self.value_model,
                )
                meta_metrics = evaluate_policy(
                    self.policy,
                    MetaOpponent(),
                    self.hero_table,
                    self.simulator,
                    bo=cfg.bo,
                    ban_count=cfg.ban_count,
                    n_episodes=cfg.eval_episodes,
                    seed=cfg.seed + update * 17 + 2,
                    deterministic=cfg.eval_deterministic,
                    year=cfg.year,
                    value_model=self.value_model,
                )
                bc_metrics = None
                if self.bc_opponent is not None:
                    bc_metrics = evaluate_policy(
                        self.policy,
                        self.bc_opponent,
                        self.hero_table,
                        self.simulator,
                        bo=cfg.bo,
                        ban_count=cfg.ban_count,
                        n_episodes=cfg.eval_episodes,
                        seed=cfg.seed + update * 17 + 3,
                        deterministic=cfg.eval_deterministic,
                        year=cfg.year,
                        value_model=self.value_model,
                    )
                for name, m in (("random", random_metrics), ("meta", meta_metrics)):
                    self._log_eval({"update": update, "opponent": name, **m})
                if bc_metrics is not None:
                    self._log_eval({"update": update, "opponent": "bc", **bc_metrics})
                print(
                    f"[eval] update {update:4d} random={random_metrics['win_rate']:.3f} "
                    f"[{random_metrics['ci_low']:.3f},{random_metrics['ci_high']:.3f}] "
                    f"meta={meta_metrics['win_rate']:.3f} "
                    f"[{meta_metrics['ci_low']:.3f},{meta_metrics['ci_high']:.3f}]"
                    + (
                        f" bc={bc_metrics['win_rate']:.3f} "
                        f"[{bc_metrics['ci_low']:.3f},{bc_metrics['ci_high']:.3f}]"
                        if bc_metrics is not None
                        else ""
                    )
                )

        self.save("final")
        self._plot()

    def _plot(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd

        try:
            metrics = pd.read_csv(self.metrics_path)
            evals = pd.read_csv(self.eval_path)
        except Exception:
            return
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ax = axes[0]
        ax.plot(metrics["update"], metrics["train_win_rate"], label="train win rate", color="#999999")
        for name, color in (("random", "#1f77b4"), ("meta", "#d62728"), ("bc", "#2ca02c")):
            sub = evals[evals["opponent"] == name]
            if len(sub):
                ax.plot(sub["update"], sub["win_rate"], marker="o", label=f"vs {name}", color=color)
        ax.set_xlabel("update")
        ax.set_ylabel("learner win rate")
        ax.set_ylim(0, 1)
        ax.axhline(0.5, ls="--", color="#cccccc")
        ax.legend()
        ax.set_title("Self-play win rate")

        ax = axes[1]
        ax.plot(metrics["update"], metrics["entropy"], label="entropy", color="#2ca02c")
        ax2 = ax.twinx()
        ax2.plot(metrics["update"], metrics["value_loss"], label="value loss", color="#9467bd")
        ax.set_xlabel("update")
        ax.set_ylabel("entropy")
        ax2.set_ylabel("value loss")
        ax.set_title("Policy / value diagnostics")
        fig.tight_layout()
        out = self.run_dir / "learning_curve.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        print(f"[ppo] wrote {out}")


def train(
    policy: DraftPolicy,
    hero_table: HeroTable,
    simulator: WinSimulator,
    config: TrainConfig,
    run_dir: Path | None = None,
    value_model: HeroValueModel | None = None,
    anchor_policy: DraftPolicy | None = None,
    combo_model: "ComboValueModel | None" = None,
) -> SelfPlayTrainer:
    trainer = SelfPlayTrainer(
        policy, hero_table, simulator, config, run_dir, value_model, anchor_policy,
        combo_model=combo_model,
    )
    trainer.train()
    return trainer
