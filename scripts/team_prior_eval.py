"""Evaluate a team/opponent prior adapter on 2026 H1/H2.

Team profiles are built only from pre-2026 KPL games (no leakage).  The
adapter adds a log-odds bias to the frozen PPO+BC blend:

    pick bias = alpha * own_pick_log + beta * (-opp_pick_log)
    ban  bias = alpha * own_ban_log  + beta * opp_pick_log

alpha/beta are tuned on 2026 H1 and tested on 2026 H2.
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
EPS = 1e-4


def build_profiles(games: pd.DataFrame, hero_ids: list[int], shrink: float = 20.0):
    hidx = {int(h): i for i, h in enumerate(hero_ids)}
    n = len(hero_ids)
    team_games: dict[str, int] = {}
    pick_counts: dict[str, np.ndarray] = {}
    ban_counts: dict[str, np.ndarray] = {}
    total_pick = np.zeros(n, dtype=np.float64)
    total_ban = np.zeros(n, dtype=np.float64)

    for row in games.itertuples(index=False):
        for team, picks, bans in (
            (str(row.blue_team_id), row.picks_blue, row.bans_blue),
            (str(row.red_team_id), row.picks_red, row.bans_red),
        ):
            team_games[team] = team_games.get(team, 0) + 1
            pc = pick_counts.setdefault(team, np.zeros(n, dtype=np.float64))
            bcnt = ban_counts.setdefault(team, np.zeros(n, dtype=np.float64))
            for h in picks:
                i = hidx.get(int(h))
                if i is not None:
                    pc[i] += 1
                    total_pick[i] += 1
            for h in bans:
                i = hidx.get(int(h))
                if i is not None:
                    bcnt[i] += 1
                    total_ban[i] += 1

    total_team_games = sum(team_games.values())
    global_pick = total_pick / max(1.0, 5.0 * total_team_games)
    global_ban = total_ban / max(1.0, 5.0 * total_team_games)
    profiles: dict[str, dict[str, np.ndarray]] = {}
    for team, ng in team_games.items():
        denom = 5.0 * ng
        p = (pick_counts[team] + shrink * global_pick) / (denom + shrink)
        b = (ban_counts[team] + shrink * global_ban) / (denom + shrink)
        profiles[team] = {
            "pick_log": np.log((p + EPS) / (global_pick + EPS)),
            "ban_log": np.log((b + EPS) / (global_ban + EPS)),
        }
    return profiles, global_pick, global_ban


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


def rank_metrics(logits: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor) -> dict:
    logp = F.log_softmax(logits[mask], dim=-1)
    return bc.rank_metrics(logp, actions[mask])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=Path("runs/ppo/v3_phase_ft2/policy_final.pt"))
    parser.add_argument("--bc", type=Path, default=Path("runs/bc_kpl_v3/policy_bc.pt"))
    parser.add_argument("--weights", default="1.0,0.7,1.0,0.5")
    parser.add_argument("--tune-end", default="2026-07-01")
    parser.add_argument("--shrink", type=float, default=20.0)
    parser.add_argument("--out", type=Path, default=Path("reports/team_prior_tuning.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    pre = games[games["date"] < "2026-01-01"].copy()
    test = games[games["date"] >= "2026-01-01"].copy()

    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    table = HeroTable.from_frame(heroes, hero_ids)
    profiles, global_pick, global_ban = build_profiles(pre, hero_ids, args.shrink)

    samples, issues = bc.extract(test, table)
    data = bc.to_tensors(samples, table)
    series_ids = [s.series_id for s in samples]
    del samples
    date_by_series = test.groupby(test["match_id"].astype(str))["date"].first()
    dates = pd.to_datetime([date_by_series.get(s, pd.NaT) for s in series_ids])
    tune_mask = torch.as_tensor(dates < pd.Timestamp(args.tune_end))
    test_mask = ~tune_mask

    ppo = DraftPolicy.load(args.ppo)
    bcp = DraftPolicy.load(args.bc)
    la = logits_for(ppo, data)
    lb = logits_for(bcp, data)
    weights = [float(x) for x in args.weights.split(",")]
    phase_w = torch.tensor(weights, dtype=torch.float32)[torch.as_tensor(data["phases"], dtype=torch.long)].unsqueeze(1)
    base = (1.0 - phase_w) * la + phase_w * lb

    # Per-sample team bias vectors.
    n, n_heroes = base.shape
    own_pick = torch.zeros_like(base)
    opp_pick = torch.zeros_like(base)
    own_ban = torch.zeros_like(base)
    for i, (own, opp) in enumerate(zip(data["own_team_ids"], data["opp_team_ids"])):
        op = profiles.get(str(own))
        ep = profiles.get(str(opp))
        if op is not None:
            own_pick[i] = torch.as_tensor(op["pick_log"], dtype=torch.float32)
            own_ban[i] = torch.as_tensor(op["ban_log"], dtype=torch.float32)
        if ep is not None:
            opp_pick[i] = torch.as_tensor(ep["pick_log"], dtype=torch.float32)

    action_pick = torch.as_tensor(data["gf"][:, 1], dtype=torch.float32).unsqueeze(1) > 0.5
    actions = torch.as_tensor(data["actions"], dtype=torch.long)
    mask = torch.as_tensor(data["mask"], dtype=torch.bool)

    def score(alpha: float, beta: float, which: torch.Tensor) -> dict:
        if alpha == 0 and beta == 0:
            logits = base
        else:
            b = torch.where(action_pick, alpha * own_pick - beta * opp_pick, alpha * own_ban + beta * opp_pick)
            logits = base + b
        return rank_metrics(logits, actions, which)

    base_tune = score(0, 0, tune_mask)
    base_test = score(0, 0, test_mask)

    grid = []
    best = None
    for alpha in np.round(np.arange(0.0, 1.01, 0.1), 2):
        for beta in np.round(np.arange(0.0, 1.01, 0.1), 2):
            m = score(float(alpha), float(beta), tune_mask)
            row = {"alpha": float(alpha), "beta": float(beta), **m}
            grid.append(row)
            if best is None or (m["top3"], -m["log_loss"]) > (best["top3"], -best["log_loss"]):
                best = row

    best_test = score(best["alpha"], best["beta"], test_mask)
    result = {
        "issues": issues,
        "tune_decisions": int(tune_mask.sum()),
        "test_decisions": int(test_mask.sum()),
        "teams": len(profiles),
        "base_tune": base_tune,
        "best": best,
        "base_test": base_test,
        "best_test": best_test,
        "by_phase_test": {
            name: score(best["alpha"], best["beta"], test_mask & (torch.as_tensor(data["phases"]) == p))
            for p, name in PHASE_NAMES.items()
        },
        "grid_tune": grid,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("teams", "tune_decisions", "test_decisions", "base_tune", "best", "base_test", "best_test")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
