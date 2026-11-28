"""PPO fine-tuning for the sequence policy, initialized from v5 BC.

Rollouts use the real BO7 environment.  The learner is the sequence policy;
opponents are Meta / Value-greedy / Random.  A frozen v5 BC policy provides a
KL anchor so RL cannot drift too far from the professional prior.

Usage:
    python scripts/train_seq_ppo.py --updates 30 --episodes 8
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.series import make_series  # noqa: E402
from kplbp.env.simulator import LinearSimulator  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.models.outcome import OutcomeEnsemble  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR, RUNS_DIR  # noqa: E402
from kplbp.rl.opponents import MetaOpponent, RandomOpponent, ValueGreedyOpponent  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import prefix_from_state  # noqa: E402
from kplbp.rl.selfplay import wilson_ci  # noqa: E402


@dataclass
class SeqRollout:
    prefix_heroes: list = field(default_factory=list)
    prefix_kind: list = field(default_factory=list)
    prefix_side: list = field(default_factory=list)
    seq_len: list = field(default_factory=list)
    hero_features: list = field(default_factory=list)
    global_features: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    dones: list = field(default_factory=list)

    def add(self, prefix, obs, action, logp, value) -> int:
        heroes, kinds, sides, n = prefix
        self.prefix_heroes.append(heroes)
        self.prefix_kind.append(kinds)
        self.prefix_side.append(sides)
        self.seq_len.append(n)
        self.hero_features.append(obs.hero_features)
        self.global_features.append(obs.global_features)
        self.masks.append(obs.mask)
        self.actions.append(int(action))
        self.log_probs.append(float(logp))
        self.values.append(float(value))
        self.rewards.append(0.0)
        self.dones.append(0.0)
        return len(self.actions) - 1

    def __len__(self) -> int:
        return len(self.actions)

    def arrays(self) -> dict:
        return {
            "prefix_heroes": torch.as_tensor(np.stack(self.prefix_heroes), dtype=torch.long),
            "prefix_kind": torch.as_tensor(np.stack(self.prefix_kind), dtype=torch.long),
            "prefix_side": torch.as_tensor(np.stack(self.prefix_side), dtype=torch.long),
            "seq_len": torch.as_tensor(self.seq_len, dtype=torch.long),
            "hero_features": torch.as_tensor(np.stack(self.hero_features), dtype=torch.float32),
            "global_features": torch.as_tensor(np.stack(self.global_features), dtype=torch.float32),
            "masks": torch.as_tensor(np.stack(self.masks), dtype=torch.bool),
            "actions": torch.as_tensor(self.actions, dtype=torch.long),
            "log_probs": torch.as_tensor(self.log_probs, dtype=torch.float32),
            "values": torch.as_tensor(self.values, dtype=torch.float32),
            "rewards": torch.as_tensor(self.rewards, dtype=torch.float32),
            "dones": torch.as_tensor(self.dones, dtype=torch.float32),
        }


@dataclass
class Config:
    updates: int = 30
    episodes: int = 8
    bo: int = 7
    ban_count: int = 5
    lr: float = 1e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 2
    minibatch: int = 64
    value_coef: float = 0.5
    entropy_coef: float = 0.003
    bc_coef: float = 1.0
    phase_reward: float = 0.1
    series_reward: float = 0.3
    uncertainty_penalty: float = 1.0
    value_weight: float = 1.0
    eval_every: int = 10
    eval_episodes: int = 16
    save_every: int = 5
    seed: int = 0


def choose_opponent(name: str, table: HeroTable, value_model: HeroValueModel, rng):
    if name == "value_greedy":
        return ValueGreedyOpponent(value_model, deterministic=True)
    if name == "random":
        return RandomOpponent()
    return MetaOpponent(temperature=0.7, deterministic=False)


def collect_episode(policy, opponent, table, simulator, cfg: Config, rng, value_model):
    learner_team = "A" if rng.random() < 0.5 else "B"
    first_blue = "A" if rng.random() < 0.5 else "B"
    series = make_series(
        table, simulator, bo=cfg.bo, ban_count=cfg.ban_count,
        seed=int(rng.integers(0, 2**31 - 1)), first_blue=first_blue, year=2026,
        phase_reward=cfg.phase_reward, series_reward=cfg.series_reward,
        uncertainty_penalty=cfg.uncertainty_penalty, value_model=value_model,
        value_weight=cfg.value_weight,
    )
    rollout = SeqRollout()
    last_idx = None
    value_margins = []
    while not series.done:
        if series.current_team == learner_team:
            obs = series.observe()
            prefix = prefix_from_state(series.draft, table, policy.config.max_steps)
            hf, gf, mask = DraftPolicy._to_tensors([obs])
            action, logp, value, _ = policy.act(
                torch.as_tensor(prefix[0]).unsqueeze(0),
                torch.as_tensor(prefix[1]).unsqueeze(0),
                torch.as_tensor(prefix[2]).unsqueeze(0),
                torch.as_tensor([prefix[3]], dtype=torch.long),
                hf, gf, mask,
            )
            idx = rollout.add(prefix, obs, int(action[0]), float(logp[0]), float(value[0]))
            last_idx = idx
            result = series.step(int(action[0]))
        else:
            result = series.step(opponent.act(series.observe(), rng))

        if result.game_over and last_idx is not None:
            game_r = 1.0 if result.last_game_winner == learner_team else -1.0
            rollout.rewards[last_idx] += cfg.phase_reward * game_r
            if result.value_margin_blue is not None:
                just_blue = series.history[-1]["blue_team"]
                learner_vm = result.value_margin_blue if just_blue == learner_team else -result.value_margin_blue
                value_margins.append(float(learner_vm))
                rollout.rewards[last_idx] += cfg.value_weight * float(learner_vm)
            if result.series_over:
                series_r = 1.0 if result.series_winner == learner_team else -1.0
                rollout.rewards[last_idx] += cfg.series_reward * series_r
                p_stds = [float(h.get("p_std") or 0.0) for h in series.history]
                rollout.rewards[last_idx] -= cfg.uncertainty_penalty * (float(np.mean(p_stds)) if p_stds else 0.0)
                rollout.dones[last_idx] = 1.0
                break
            last_idx = None
    if rollout.dones:
        rollout.dones[-1] = 1.0
    return rollout, series.series_winner == learner_team, value_margins


def gae(rewards, values, dones, gamma, lam):
    adv = np.zeros(len(rewards), dtype=np.float32)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_value = 0.0 if dones[t] else (values[t + 1] if t + 1 < len(values) else 0.0)
        delta = rewards[t] + gamma * next_value * (1.0 - dones[t]) - values[t]
        last = delta + gamma * lam * (1.0 - dones[t]) * last
        adv[t] = last
    return adv, adv + values


def ppo_update(policy, anchor, rollout, cfg: Config):
    data = rollout.arrays()
    adv, returns = gae(data["rewards"].numpy(), data["values"].numpy(), data["dones"].numpy(), cfg.gamma, cfg.lam)
    if len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    adv_t = torch.as_tensor(adv)
    ret_t = torch.as_tensor(returns)
    n = len(data["actions"])
    idx = np.arange(n)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "bc_kl": [], "kl": []}
    for _ in range(cfg.epochs):
        np.random.shuffle(idx)
        for start in range(0, n, cfg.minibatch):
            mb = torch.as_tensor(idx[start : start + cfg.minibatch])
            logits, values = policy(
                data["prefix_heroes"][mb], data["prefix_kind"][mb], data["prefix_side"][mb],
                data["seq_len"][mb], data["hero_features"][mb], data["global_features"][mb],
                data["masks"][mb],
            )
            dist = torch.distributions.Categorical(logits=logits)
            new_logp = dist.log_prob(data["actions"][mb])
            ratio = torch.exp(new_logp - data["log_probs"][mb])
            surr1 = ratio * adv_t[mb]
            surr2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_t[mb]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, ret_t[mb])
            entropy = dist.entropy().mean()
            with torch.no_grad():
                anchor_logits, _ = anchor(
                    data["prefix_heroes"][mb], data["prefix_kind"][mb], data["prefix_side"][mb],
                    data["seq_len"][mb], data["hero_features"][mb], data["global_features"][mb],
                    data["masks"][mb],
                )
            bc_kl = torch.distributions.kl_divergence(dist, torch.distributions.Categorical(logits=anchor_logits)).mean()
            loss = (
                policy_loss + cfg.value_coef * value_loss
                - cfg.entropy_coef * entropy + cfg.bc_coef * bc_kl
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - (new_logp - data["log_probs"][mb])).mean().item()
            metrics["policy_loss"].append(policy_loss.item())
            metrics["value_loss"].append(value_loss.item())
            metrics["entropy"].append(entropy.item())
            metrics["bc_kl"].append(bc_kl.item())
            metrics["kl"].append(approx_kl)
    out = {k: float(np.mean(v)) for k, v in metrics.items() if v}
    out["mean_return"] = float(np.mean(returns))
    return out


def eval_seq(policy, opponent, table, simulator, value_model, n_episodes, seed):
    rng = np.random.default_rng(seed)
    wins = 0
    games = 0
    game_wins = 0
    vms = []
    covs = []
    for _ in range(n_episodes):
        learner = "A" if rng.random() < 0.5 else "B"
        series = make_series(
            table, simulator, bo=7, ban_count=5, seed=int(rng.integers(0, 2**31 - 1)),
            first_blue="A" if rng.random() < 0.5 else "B", year=2026, value_model=value_model,
        )
        while not series.done:
            if series.current_team == learner:
                obs = series.observe()
                prefix = prefix_from_state(series.draft, table, policy.config.max_steps)
                hf, gf, mask = DraftPolicy._to_tensors([obs])
                action, _, _, _ = policy.act(
                    torch.as_tensor(prefix[0]).unsqueeze(0),
                    torch.as_tensor(prefix[1]).unsqueeze(0),
                    torch.as_tensor(prefix[2]).unsqueeze(0),
                    torch.as_tensor([prefix[3]], dtype=torch.long),
                    hf, gf, mask, deterministic=True,
                )
                series.step(int(action[0]))
            else:
                series.step(opponent.act(series.observe(), rng))
        if series.series_winner == learner:
            wins += 1
        for h in series.history:
            games += 1
            if h["winner"] == learner:
                game_wins += 1
            blue = h["blue_picks"]
            red = h["red_picks"]
            own = blue if h["blue_team"] == learner else red
            opp = red if h["blue_team"] == learner else blue
            vms.append(value_model.value_margin(own, opp))
            covs.append(value_model.role_coverage(own))
    lo, hi = wilson_ci(wins, n_episodes)
    return {
        "n": n_episodes,
        "series_win_rate": wins / n_episodes,
        "ci_low": lo,
        "ci_high": hi,
        "game_win_rate": game_wins / max(1, games),
        "value_margin": float(np.mean(vms)) if vms else 0.0,
        "coverage": float(np.mean(covs)) if covs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("runs/agent_kpl_v5_seq/policy_seq.pt"))
    parser.add_argument("--hero-meta", type=Path, default=Path("runs/agent_kpl_v5_seq/hero_meta.npz"))
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--simulator", type=Path, default=MODELS_DIR / "outcome_ensemble_full.joblib")
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--bc-coef", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "seq_ppo")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(1)
    cfg = Config(
        updates=args.updates, episodes=args.episodes, lr=args.lr, bc_coef=args.bc_coef,
        eval_every=args.eval_every, eval_episodes=args.eval_episodes,
        save_every=args.save_every, seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    ensemble = OutcomeEnsemble.load(args.simulator)
    heroes = pd.read_parquet(args.heroes)
    spec_ids = [int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]]
    table = HeroTable.from_frame(heroes, spec_ids)
    apply_meta_override(table, args.hero_meta)
    value_model = HeroValueModel.from_frame(heroes, spec_ids)
    linear = ensemble.models[0]
    spec = ensemble.spec
    del ensemble
    gc.collect()
    simulator = LinearSimulator(linear, spec, year=2026, std=0.03, beta=cfg.uncertainty_penalty)

    policy = SeqDraftPolicy.load(args.init)
    anchor = SeqDraftPolicy.load(args.init)
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor.eval()
    print(f"[seq-ppo] init={args.init} heroes={table.n_heroes} updates={cfg.updates}", flush=True)

    metrics_path = args.out / "metrics.csv"
    metrics_path.write_text(
        "update,train_win_rate,mean_return,policy_loss,value_loss,entropy,bc_kl,approx_kl\n",
        encoding="utf-8",
    )
    for update in range(1, cfg.updates + 1):
        rollout = SeqRollout()
        wins = []
        for _ in range(cfg.episodes):
            name = str(rng.choice(["meta", "value_greedy", "random"]))
            opponent = choose_opponent(name, table, value_model, rng)
            ep, won, _ = collect_episode(policy, opponent, table, simulator, cfg, rng, value_model)
            for i in range(len(ep)):
                rollout.prefix_heroes.append(ep.prefix_heroes[i])
                rollout.prefix_kind.append(ep.prefix_kind[i])
                rollout.prefix_side.append(ep.prefix_side[i])
                rollout.seq_len.append(ep.seq_len[i])
                rollout.hero_features.append(ep.hero_features[i])
                rollout.global_features.append(ep.global_features[i])
                rollout.masks.append(ep.masks[i])
            rollout.actions.extend(ep.actions)
            rollout.log_probs.extend(ep.log_probs)
            rollout.values.extend(ep.values)
            rollout.rewards.extend(ep.rewards)
            rollout.dones.extend(ep.dones)
            wins.append(won)
        policy.train()
        ppo = ppo_update(policy, anchor, rollout, cfg)
        policy.eval()
        del rollout
        gc.collect()
        row = {
            "update": update,
            "train_win_rate": float(np.mean(wins)) if wins else 0.0,
            **ppo,
        }
        with open(metrics_path, "a", encoding="utf-8") as fh:
            fh.write(",".join(str(row.get(k, "")) for k in (
                "update", "train_win_rate", "mean_return", "policy_loss", "value_loss",
                "entropy", "bc_kl", "approx_kl",
            )) + "\n")
        print(
            f"[seq-ppo] {update:3d} win={row['train_win_rate']:.3f} "
            f"ret={row['mean_return']:.3f} "
            f"pi={ppo['policy_loss']:.4f} v={ppo['value_loss']:.4f} "
            f"ent={ppo['entropy']:.3f} bc_kl={ppo['bc_kl']:.4f}",
            flush=True,
        )
        if update % cfg.save_every == 0 or update == cfg.updates:
            policy.save(args.out / f"policy_{update:05d}.pt")
            policy.save(args.out / "policy_latest.pt")
        if update % cfg.eval_every == 0 or update == cfg.updates:
            for name, opp in (
                ("meta", MetaOpponent(temperature=0.7, deterministic=True)),
                ("value_greedy", ValueGreedyOpponent(value_model, deterministic=True)),
                ("random", RandomOpponent()),
            ):
                m = eval_seq(policy, opp, table, simulator, value_model, cfg.eval_episodes, cfg.seed + update * 17)
                print(f"[eval] {update:3d} {name}: {m}", flush=True)
    policy.save(args.out / "policy_final.pt")
    (args.out / "train_config.json").write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[seq-ppo] final {args.out / 'policy_final.pt'}")


if __name__ == "__main__":
    main()
