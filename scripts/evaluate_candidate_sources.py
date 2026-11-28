"""Diagnose the candidate-generation ceiling on the 2026-10 holdout.

The v9/v12 union Top-3 oracle coverage is 49.36% (v20).  Before retraining any
selector on a bigger candidate pool, this script answers two questions:

1.  When the union misses the expert action, how far down does it rank?
    (rank histogram for v12, v9, and the best of the two)
2.  Which extra candidate sources add *unique* hits on top of the union:
    -  simply widening top-K of each model (k5 -> k10/15/20)
    -  per-step sampling from each model at multiple temperatures
    -  camp ranked meta (ban/pick log odds), relation / ban-relation and
       91m rolling meta priors (top-K per phase)

Coverage only is measured here -- no selector is trained, nothing is deployed.
Greedy source ordering at the end is evaluated on October and is therefore
in-sample for diagnosis purposes only.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from evaluate_candidate_fusion import (  # noqa: E402
    add_prior,
    model_logits,
    phase_blend,
    topk_hits,
    union_hits,
)
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior,
    load_relation_matrices,
    relation_prior,
)
from tune_blend import logits_for as ppo_logits_for  # noqa: E402
import train_bc_seq as seq  # noqa: E402

PHASE_NAMES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
BAN_PHASES = (0, 2)
PICK_PHASES = (1, 3)

RANK_BUCKETS = [(1, 1), (2, 3), (4, 5), (6, 10), (11, 20), (21, 50), (51, 10**9)]


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, logits, torch.full_like(logits, -1e9))


def expert_rank(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    order = logits.argsort(dim=-1, descending=True)
    return (order == actions.unsqueeze(1)).float().argmax(dim=1).to(torch.long) + 1


def rank_histogram(ranks: torch.Tensor) -> dict:
    n = len(ranks)
    out = {}
    for lo, hi in RANK_BUCKETS:
        label = str(lo) if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}")
        out[label] = float((ranks >= lo).__and__(ranks <= hi).float().mean()) if n else 0.0
    out["median"] = float(ranks.median())
    out["p75"] = float(torch.quantile(ranks.float(), 0.75))
    out["p90"] = float(torch.quantile(ranks.float(), 0.90))
    return out


def sample_candidates(
    logits: torch.Tensor, mask: torch.Tensor, temps: list[float], n_draws: int, seed: int
) -> dict[tuple[float], list[set[int]]]:
    """Per-decision sampled candidate sets: {(t): [set(draws) per row]}."""
    x = masked_logits(logits, mask)
    gen = torch.Generator().manual_seed(seed)
    out: dict[float, list[set[int]]] = {}
    for t in temps:
        probs = torch.softmax(x / t, dim=-1)
        sets: list[set[int]] = []
        for i in range(x.shape[0]):
            draws = torch.multinomial(probs[i], n_draws, replacement=True, generator=gen)
            sets.append(set(int(d) for d in draws.tolist()))
        out[t] = sets
    return out


def topk_source(logits: torch.Tensor, mask: torch.Tensor, phases: torch.Tensor, k: int, only: tuple | None = None) -> list[set[int]]:
    """Top-k argmax candidates per row, optionally restricted to phases."""
    x = masked_logits(logits, mask)
    order = x.argsort(dim=-1, descending=True)[:, :k]
    out: list[set[int]] = []
    for i in range(x.shape[0]):
        if only is not None and int(phases[i]) not in only:
            out.append(set())
        else:
            out.append(set(int(c) for c in order[i].tolist()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v12-dir", type=Path, default=Path("runs/bc_seq_v12a42"))
    ap.add_argument("--v12-dir2", type=Path, default=Path("runs/bc_seq_v12a43"))
    ap.add_argument("--v12-ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--v9-dir", type=Path, default=Path("runs/bc_seq_v9a42"))
    ap.add_argument("--v9-dir2", type=Path, default=Path("runs/bc_seq_v9a43"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.8, 1.0, 1.25])
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("reports/candidate_sources.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    oct_ = games[(games["date"] >= "2026-10-01") & (games["date"] < "2026-11-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    oct_data, _ = load_data(oct_, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)

    actions = oct_data["actions"]
    mask = oct_data["mask"]
    phases = oct_data["phases"]
    ph_t = torch.as_tensor(phases, dtype=torch.long)
    n = len(actions)
    ban_rows = torch.tensor([p in BAN_PHASES for p in phases])
    pick_rows = ~ban_rows

    # ---- v12 (PPO+seq blend + combined prior) and v9 logits, same as fusion ----
    v12_seq = model_logits([args.v12_dir, args.v12_dir2], oct_data)
    v12_ppo = DraftPolicy.load(args.v12_ppo)
    v12 = phase_blend(ppo_logits_for(v12_ppo, oct_data), v12_seq, oct_data)
    v9 = model_logits([args.v9_dir, args.v9_dir2], oct_data)

    counter, duo, trio, _ = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    rel = relation_prior(oct_data, counter, duo, trio, 0.5, 0.0)
    ban_rel = ban_relation_prior(oct_data, counter, duo, 1.0)
    dates = sorted(set(pd.to_datetime(oct_data["dates"]).normalize()))
    daily = load_daily(args.daily)
    feats = rolling_zscores(daily, dates, 30, table.hero_ids)
    names = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]
    meta = feature_prior(oct_data, feats, names)

    v12 = add_prior(v12, rel, oct_data, 0.16, (1, 3))
    v12 = add_prior(v12, ban_rel, oct_data, 0.08, (2,))
    v12 = add_prior(v12, meta, oct_data, 0.40, (1, 2, 3))

    # ---- 1. rank histograms: where does the expert action sit? ----
    r12, r9 = expert_rank(v12, actions), expert_rank(v9, actions)
    rmin = torch.minimum(r12, r9)
    rank_out = {
        "v12": rank_histogram(r12),
        "v9": rank_histogram(r9),
        "best_of_two": rank_histogram(rmin),
        "by_phase": {
            name: rank_histogram(rmin[ph_t == p]) for p, name in PHASE_NAMES.items()
        },
    }

    # ---- 2. baseline union coverage at several k ----
    union_cov = {}
    for k in (1, 3, 5, 10, 15, 20):
        union_cov[f"k{k}"] = float(union_hits(v12, v9, actions, k).float().mean())
    union_cov["v12_only"] = {f"k{k}": float(topk_hits(v12, actions, k).float().mean()) for k in (1, 3, 5, 10)}
    union_cov["v9_only"] = {f"k{k}": float(topk_hits(v9, actions, k).float().mean()) for k in (1, 3, 5, 10)}
    union_cov["k5_by_phase"] = {
        name: float(union_hits(
            v12[ph_t == p], v9[ph_t == p], actions[ph_t == p], 5
        ).float().mean())
        for p, name in PHASE_NAMES.items()
    }

    # ---- 3. candidate sources ----
    base_sets = [
        topk_source(v12, mask, ph_t, 5),
        topk_source(v9, mask, ph_t, 5),
    ]

    def covered_by(sources: list[list[set[int]]]) -> tuple[float, float]:
        hit = 0
        sizes = []
        for i in range(n):
            pool: set[int] = set()
            for s in sources:
                pool |= s[i]
            hit += int(actions[i].item() in pool)
            sizes.append(len(pool))
        return hit / n, float(np.mean(sizes))

    sources: dict[str, list[set[int]]] = {}
    # the meta prior only enters the deployed blend on phases 1/2/3
    sources["meta_prior_top5"] = topk_source(meta, mask, ph_t, 5, only=(1, 2, 3))
    sources["rel_prior_top5"] = topk_source(rel, mask, ph_t, 5, only=(1, 3))
    sources["banrel_prior_top5"] = topk_source(ban_rel, mask, ph_t, 5, only=(2,))

    ranked = np.load(args.ranked_meta)
    pos = {int(h): i for i, h in enumerate(ranked["hero_ids"])}
    ban_odds = np.full(len(table.hero_ids), -3.0, dtype=float)
    pick_odds = np.full(len(table.hero_ids), -3.0, dtype=float)
    for i, h in enumerate(table.hero_ids):
        j = pos.get(int(h))
        if j is not None:
            ban_odds[i] = float(ranked["ban_log_odds"][j])
            pick_odds[i] = float(ranked["pick_log_odds"][j])
    ban_odds_t = torch.as_tensor(ban_odds).unsqueeze(0).expand(n, -1)
    pick_odds_t = torch.as_tensor(pick_odds).unsqueeze(0).expand(n, -1)
    sources["camp_ranked_ban_top5"] = topk_source(ban_odds_t, mask, ph_t, 5, only=BAN_PHASES)
    sources["camp_ranked_pick_top5"] = topk_source(pick_odds_t, mask, ph_t, 5, only=PICK_PHASES)

    sampled: dict[str, list[set[int]]] = {}
    for name, logits in (("v12", v12), ("v9", v9)):
        for t, sets in sample_candidates(logits, mask, args.temps, args.draws, args.seed).items():
            sampled[f"{name}_T{t}"] = sets

    # marginal coverage: unique hits a source adds on top of a given base
    base_hit = [actions[i].item() in (base_sets[0][i] | base_sets[1][i]) for i in range(n)]

    def marginal(src: list[set[int]]) -> dict:
        extra = sum(
            1 for i in range(n)
            if not base_hit[i] and actions[i].item() in src[i]
        )
        cov, size = covered_by(base_sets + [src])
        return {
            "unique_hits": extra,
            "unique_hits_pct": extra / n,
            "union_coverage": cov,
            "avg_candidate_size": size,
        }

    marginals = {name: marginal(src) for name, src in sources.items()}
    for name, sets in sampled.items():
        marginals[name] = marginal(sets)

    # greedy cumulative union (in-sample ordering, diagnosis only); collapse
    # temperature variants to the single best temp per model
    order = sorted(marginals.items(), key=lambda kv: -kv[1]["unique_hits"])
    best_temp = {}
    for model in ("v12", "v9"):
        variants = [(name, m) for name, m in order if name.startswith(f"{model}_T")]
        if variants:
            best_temp[model] = max(variants, key=lambda kv: kv[1]["unique_hits"])[0]

    cum_sources = list(base_sets)
    greedy = []
    cum_cov, cum_size = covered_by(cum_sources)
    greedy.append({"add": "base_union(v12+v9 top5)", "coverage": cum_cov, "avg_size": cum_size})
    chosen: set[str] = set()
    for name, _m in order:
        if name.startswith(("v12_T", "v9_T")):
            model = name.split("_")[0]
            if best_temp.get(model) != name or f"{model}_sample" in chosen:
                continue
            chosen.add(f"{model}_sample")
            cum_sources.append(sampled[name])
            label = f"{model}_sample({name})"
        else:
            if name in chosen:
                continue
            chosen.add(name)
            cum_sources.append(sources[name])
            label = name
        cov, size = covered_by(cum_sources)
        greedy.append({"add": label, "coverage": cov, "avg_size": size})

    result = {
        "n_decisions": n,
        "rank_histogram": rank_out,
        "baseline_union_coverage": union_cov,
        "marginal_sources": marginals,
        "greedy_union": greedy,
        "caveat": "October-only diagnosis; greedy ordering is in-sample; sampled-set coverage means 'expert in set', not top-3",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"n = {n} decisions (2026-10)")
    print("\n== union coverage ==")
    print(json.dumps(union_cov, ensure_ascii=False, indent=2))
    print("\n== best-of-two rank histogram ==")
    print(json.dumps(rank_out["best_of_two"], ensure_ascii=False, indent=2))
    print("\n== per-phase best-of-two rank histogram ==")
    print(json.dumps(rank_out["by_phase"], ensure_ascii=False, indent=2))
    print("\n== marginal sources (unique hits over base union) ==")
    for name, m in sorted(marginals.items(), key=lambda kv: -kv[1]["unique_hits"]):
        print(f"{name:26s} +{m['unique_hits']:4d} ({m['unique_hits_pct']*100:5.2f}pp)"
              f"  union {m['union_coverage']*100:5.2f}%  size {m['avg_candidate_size']:.1f}")
    print("\n== greedy cumulative union ==")
    for g in greedy:
        print(f"{g['add']:28s} coverage {g['coverage']*100:5.2f}%  avg size {g['avg_size']:.1f}")
    print(f"\n[/sources] wrote {args.out}")


if __name__ == "__main__":
    main()
