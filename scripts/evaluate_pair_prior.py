"""Evaluate a learned KPL hero-pair prior on top of v9.

The prior is built only from games before 2026-09-01:
  * same-team hero pairs (synergy)
  * cross-team hero pairs (matchup / counter)
Both are shrunk toward the hero main effects and 50% respectively.  Alpha is
tuned on September, then October is evaluated once.

This is a clean prototype for the Camp hero-relation data: once the Camp
counter/duo tables are refreshed, the same runtime hook can consume them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from evaluate_oct_holdout import BLEND_W, build_table, load_data, metrics, seq_logits  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402


def phase_blend(la: torch.Tensor, ls: torch.Tensor, data: dict) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    w = torch.tensor(BLEND_W, dtype=torch.float32)[ph].unsqueeze(1)
    return (1.0 - w) * la + w * ls


def build_pair_stats(games: pd.DataFrame, hero_ids: list[int], cutoff: str, k: float = 20.0):
    pos = {h: i for i, h in enumerate(hero_ids)}
    hero_n, hero_w = Counter(), Counter()
    syn_n, syn_w = Counter(), Counter()
    mat_n, mat_w = Counter(), Counter()
    for row in games[games["date"] < cutoff].itertuples(index=False):
        bp = [pos[h] for h in (int(x) for x in row.picks_blue) if h in pos]
        rp = [pos[h] for h in (int(x) for x in row.picks_red) if h in pos]
        if len(bp) != 5 or len(rp) != 5:
            continue
        blue_win = int(row.blue_win)
        for hs, won in ((bp, blue_win), (rp, 1 - blue_win)):
            for a in hs:
                hero_n[a] += 1
                hero_w[a] += won
            for a, b in combinations(sorted(hs), 2):
                syn_n[(a, b)] += 1
                syn_w[(a, b)] += won
        for a in bp:
            for b in rp:
                mat_n[(a, b)] += 1
                mat_w[(a, b)] += blue_win
                mat_n[(b, a)] += 1
                mat_w[(b, a)] += 1 - blue_win

    n_heroes = len(hero_ids)
    p_hero = np.full(n_heroes, 0.5, dtype=np.float64)
    for h in range(n_heroes):
        n = hero_n[h]
        p_hero[h] = (hero_w[h] + 10.0) / (n + 20.0)

    syn = np.zeros((n_heroes, n_heroes), dtype=np.float64)
    for (a, b), n in syn_n.items():
        if n < 2:
            continue
        expected = (p_hero[a] + p_hero[b]) / 2.0
        effect = (syn_w[(a, b)] / n) - expected
        v = effect * n / (n + k)
        syn[a, b] = syn[b, a] = v

    mat = np.zeros((n_heroes, n_heroes), dtype=np.float64)
    for (a, b), n in mat_n.items():
        if n < 2:
            continue
        effect = (mat_w[(a, b)] / n) - 0.5
        mat[a, b] = effect * n / (n + k)
    return syn.astype(np.float32), mat.astype(np.float32), {
        "games": int((games["date"] < cutoff).sum()),
        "syn_pairs": len(syn_n),
        "mat_pairs": len(mat_n),
        "syn_n_ge10": int(sum(v >= 10 for v in syn_n.values())),
        "mat_n_ge10": int(sum(v >= 10 for v in mat_n.values())),
    }


def pair_prior(data: dict, syn: np.ndarray, mat: np.ndarray) -> torch.Tensor:
    n = len(data["actions"])
    out = np.zeros((n, syn.shape[0]), dtype=np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        if len(own):
            out[i] += syn[:, own].sum(axis=1) / np.sqrt(len(own))
        if len(opp):
            out[i] += mat[:, opp].sum(axis=1) / np.sqrt(len(opp))
    return torch.as_tensor(out)


def apply(logits: torch.Tensor, prior: torch.Tensor, data: dict, alpha: float) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    mask = ((ph == 1) | (ph == 3)).unsqueeze(1)
    return logits + alpha * torch.where(mask, prior, torch.zeros_like(prior))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq", type=Path, default=Path("runs/bc_seq_v9a42/policy_seq.pt"))
    ap.add_argument("--seq2", type=Path, default=Path("runs/bc_seq_v9a43/policy_seq.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/bc_seq_v9a42/hero_meta.npz"))
    ap.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v9_final/policy_ppo.pt"))
    ap.add_argument("--stats-cutoff", default="2026-09-01")
    ap.add_argument("--out", type=Path, default=Path("reports/pair_prior_tuning.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    sep = games[(games["date"] >= "2026-09-01") & (games["date"] < "2026-10-01")].copy()
    oct_ = games[(games["date"] >= "2026-10-01") & (games["date"] < "2026-11-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    sep_data, _ = load_data(sep, table, 20)
    oct_data, _ = load_data(oct_, table, 20)
    syn, mat, stats = build_pair_stats(games, table.hero_ids, args.stats_cutoff)

    ppo = DraftPolicy.load(args.ppo)
    models = [SeqDraftPolicy.load(args.seq), SeqDraftPolicy.load(args.seq2)]
    def base(data):
        ls = sum(seq_logits(m, data) for m in models) / len(models)
        return phase_blend(ppo_logits_for(ppo, data), ls, data)
    sep_base, oct_base = base(sep_data), base(oct_data)
    sep_prior = pair_prior(sep_data, syn, mat)
    oct_prior = pair_prior(oct_data, syn, mat)

    rows, best = [], None
    for alpha in np.round(np.arange(0.0, 0.81, 0.04), 2):
        m = metrics(apply(sep_base, sep_prior, sep_data, float(alpha)), sep_data)["overall"]
        row = {"alpha": float(alpha), "sep_top1": m["top1"], "sep_top3": m["top3"]}
        rows.append(row)
        if best is None or (m["top3"], m["top1"]) > (best["sep_top3"], best["sep_top1"]):
            best = row
    oct_after = metrics(apply(oct_base, oct_prior, oct_data, best["alpha"]), oct_data)
    base_oct = metrics(oct_base, oct_data)
    result = {
        "stats": stats,
        "sep_base": metrics(sep_base, sep_data)["overall"],
        "oct_base": base_oct["overall"],
        "best_alpha": best["alpha"],
        "oct_after": oct_after["overall"],
        "oct_after_pick": oct_after["pick"],
        "grid": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[pair-prior] wrote {args.out}")


if __name__ == "__main__":
    main()
