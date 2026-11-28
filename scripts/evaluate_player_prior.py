"""Evaluate a player hero-pool prior on top of the v7 sequence blend.

H1 2026 tunes alpha/beta; H2 is held out.  Player profiles come only from
games before 2026-07-01.  Lineups come from the source project's
``prematch_games_raw.jsonl``.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
import train_bc_kpl as bc  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from evaluate_seq_blend import seq_logits  # noqa: E402
from tune_blend import logits_for  # noqa: E402

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"


def build_lineups(raw_path: Path) -> tuple[dict[tuple[str, int], dict[str, list[str]]], dict]:
    lineups = {}
    with raw_path.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            key = (str(g.get("match_id")), int(g.get("game_no", 0)))
            teams = {}
            for team_id, players in ((g.get("team1_id"), g.get("players1")), (g.get("team2_id"), g.get("players2"))):
                if team_id is None:
                    continue
                teams[str(team_id)] = [str(p.get("name")) for p in (players or []) if p.get("name")]
            if teams:
                lineups[key] = teams
    return lineups


def build_profiles(raw_path: Path, cutoff: str) -> tuple[dict[str, Counter], dict[str, int], Counter, int, dict[int, int]]:
    counts = defaultdict(Counter)
    games = defaultdict(int)
    global_counts = Counter()
    total = 0
    with raw_path.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            if str(g.get("date", "")) >= cutoff:
                continue
            for key in ("players1", "players2"):
                for p in g.get(key) or []:
                    name = p.get("name")
                    hid = p.get("hero_id")
                    if name is None or hid is None:
                        continue
                    counts[str(name)][int(hid)] += 1
                    games[str(name)] += 1
                    global_counts[int(hid)] += 1
                    total += 1
    return counts, dict(games), global_counts, total, {}


def profile_scores(counts, games, global_counts, total, hero_ids, shrink=20.0):
    p_global = {h: (global_counts.get(h, 0) + 1e-4) / max(1, total) for h in hero_ids}
    out = {}
    for name, c in counts.items():
        n = max(1, 5 * games.get(name, 0))
        row = np.zeros(len(hero_ids), dtype=np.float32)
        for i, h in enumerate(hero_ids):
            p = (c.get(h, 0) + shrink * p_global[h]) / (n + shrink)
            row[i] = float(np.log((p + 1e-4) / (p_global[h] + 1e-4)))
        out[name] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v7_ensemble/policy_ppo.pt"))
    parser.add_argument("--seq", type=Path, default=Path("runs/agent_kpl_v7_ensemble/policy_seq.pt"))
    parser.add_argument("--seq2", type=Path, default=Path("runs/agent_kpl_v7_ensemble/policy_seq_s43.pt"))
    parser.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v7_ensemble/hero_meta.npz"))
    parser.add_argument("--cutoff", default="2026-07-01")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=Path("reports/player_prior_tuning.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    games = games.sort_values(["match_id", "game_no"])
    cutoff = pd.Timestamp(args.cutoff)
    train_all = games[games["date"] < cutoff].copy()
    test = games[games["date"] >= "2026-01-01"].copy()
    tune = test[test["date"] < cutoff].copy()
    hold = test[test["date"] >= cutoff].copy()

    series_ids = np.array(sorted(train_all["match_id"].astype(str).unique()))
    rng = np.random.default_rng(42)
    rng.shuffle(series_ids)
    val_ids = set(series_ids[: max(1, int(round(len(series_ids) * 0.1)))].tolist())
    train_split = train_all[~train_all["match_id"].astype(str).isin(val_ids)].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    table = bc.build_hero_table(hero_ids, train_split, heroes)
    apply_meta_override(table, args.meta)
    pos = {h: i for i, h in enumerate(table.hero_ids)}

    lineups = build_lineups(args.raw)
    counts, games_by_player, global_counts, total_picks, _ = build_profiles(args.raw, args.cutoff)
    profiles = profile_scores(counts, games_by_player, global_counts, total_picks, hero_ids)

    def build(df):
        samples, issues = seq.extract(df, table, 20, False)
        data = seq.to_data(samples, table)
        return samples, data, issues

    tune_samples, tune_data, tune_issues = build(tune)
    hold_samples, hold_data, hold_issues = build(hold)
    ppo = DraftPolicy.load(args.ppo)
    s1 = SeqDraftPolicy.load(args.seq)
    s2 = SeqDraftPolicy.load(args.seq2)
    la_t = logits_for(ppo, tune_data)
    ls_t = 0.5 * (seq_logits(s1, tune_data) + seq_logits(s2, tune_data))
    la_h = logits_for(ppo, hold_data)
    ls_h = 0.5 * (seq_logits(s1, hold_data) + seq_logits(s2, hold_data))
    w = torch.tensor([0.9, 0.9, 1.0, 0.6], dtype=torch.float32)

    def base_logits(la, ls, data):
        ph = torch.as_tensor(data["phases"], dtype=torch.long)
        ww = w[ph].unsqueeze(1)
        return (1 - ww) * la + ww * ls

    base_t = base_logits(la_t, ls_t, tune_data)
    base_h = base_logits(la_h, ls_h, hold_data)

    def prior_matrix(samples, side_attr):
        mat = np.zeros((len(samples), len(hero_ids)), dtype=np.float32)
        for i, s in enumerate(samples):
            teams = lineups.get((s.series_id, s.game_no), {})
            names = teams.get(str(getattr(s, side_attr)), [])
            vec = np.zeros(len(hero_ids), dtype=np.float32)
            for name in names:
                p = profiles.get(name)
                if p is not None:
                    vec = np.maximum(vec, p)
            mat[i] = vec
        return torch.as_tensor(mat)

    own_t = prior_matrix(tune_samples, "own_team_id")
    own_h = prior_matrix(hold_samples, "own_team_id")
    opp_t = prior_matrix(tune_samples, "opp_team_id")
    opp_h = prior_matrix(hold_samples, "opp_team_id")

    base_t_meta = bc.rank_metrics(F.log_softmax(base_t, -1), torch.as_tensor(tune_data["actions"]))
    base_h_meta = bc.rank_metrics(F.log_softmax(base_h, -1), torch.as_tensor(hold_data["actions"]))
    is_pick_t = torch.as_tensor([k == "pick" for k in tune_data["kinds"]])
    is_pick_h = torch.as_tensor([k == "pick" for k in hold_data["kinds"]])

    def apply(alpha, beta, data, base, own, opp, is_pick):
        bias = torch.where(is_pick.unsqueeze(1), alpha * own, beta * opp)
        return base + bias

    grid = []
    best = None
    for alpha in np.round(np.arange(0.0, 1.01, 0.1), 2):
        for beta in np.round(np.arange(0.0, 1.01, 0.1), 2):
            logits = apply(float(alpha), float(beta), tune_data, base_t, own_t, opp_t, is_pick_t)
            m = bc.rank_metrics(F.log_softmax(logits, -1), torch.as_tensor(tune_data["actions"]))
            row = {"alpha": float(alpha), "beta": float(beta), **m}
            grid.append(row)
            if best is None or (m["top3"], -m["log_loss"]) > (best["top3"], -best["log_loss"]):
                best = row
    hold_logits = apply(best["alpha"], best["beta"], hold_data, base_h, own_h, opp_h, is_pick_h)
    hold_metrics = bc.rank_metrics(F.log_softmax(hold_logits, -1), torch.as_tensor(hold_data["actions"]))
    base_hold_logits = base_h
    result = {
        "cutoff": args.cutoff,
        "base_hold_pick": bc.subset_metrics(F.log_softmax(base_hold_logits, -1), hold_data, "kinds", "pick"),
        "base_hold_ban": bc.subset_metrics(F.log_softmax(base_hold_logits, -1), hold_data, "kinds", "ban"),
        "hold_after_pick": bc.subset_metrics(F.log_softmax(hold_logits, -1), hold_data, "kinds", "pick"),
        "hold_after_ban": bc.subset_metrics(F.log_softmax(hold_logits, -1), hold_data, "kinds", "ban"),
        "tune": {"n": len(tune_data["actions"]), "issues": tune_issues},
        "hold": {"n": len(hold_data["actions"]), "issues": hold_issues},
        "base_tune": base_t_meta,
        "base_hold": base_h_meta,
        "best": best,
        "hold_after": hold_metrics,
        "grid": grid,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("tune", "hold", "base_tune", "base_hold", "best", "hold_after")}, ensure_ascii=False, indent=2))
    print(f"[player-prior] wrote {args.out}")


if __name__ == "__main__":
    main()
