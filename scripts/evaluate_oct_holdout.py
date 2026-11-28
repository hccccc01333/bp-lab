"""Compare the v7 ensemble with a retrained v8 sequence model on October.

Both systems are replayed on the same October games.  Each model uses the
hero table from its own training window; October is never used to build the
table or fit the model.  The output includes pure-sequence metrics, the
deployed phase blend, and a paired bootstrap interval for the Top-3 delta.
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

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
import train_bc_kpl as bc  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

PHASES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
BLEND_W = [0.9, 0.9, 1.0, 0.6]
TEMPERATURE = 0.85


def seq_logits(model: SeqDraftPolicy, data: dict) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for start in range(0, len(data["actions"]), 128):
            idx = torch.arange(start, min(start + 128, len(data["actions"])))
            logits, _ = model(*seq.batch(data, idx))
            out.append(logits)
    return torch.cat(out, 0)


def metrics(logits: torch.Tensor, data: dict) -> dict:
    logp = F.log_softmax(logits, -1)
    actions = data["actions"]
    out = {name: bc.subset_metrics(logp, data, "kinds", name) for name in ("pick", "ban")}
    out.update({name: bc.subset_metrics(logp, data, "phases", p) for p, name in PHASES.items()})
    out["overall"] = bc.rank_metrics(logp, actions)
    return out


def build_table(games: pd.DataFrame, cutoff: str, seed: int, heroes: pd.DataFrame, hero_ids: list[int], meta: Path):
    train_all = games[games["date"] < pd.Timestamp(cutoff)].copy()
    series_ids = np.array(sorted(train_all["match_id"].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(series_ids)
    n_val = max(1, int(round(len(series_ids) * 0.1)))
    val_ids = set(series_ids[:n_val].tolist())
    train = train_all[~train_all["match_id"].astype(str).isin(val_ids)].copy()
    table = bc.build_hero_table(hero_ids, train, heroes)
    apply_meta_override(table, meta)
    return table


def load_data(
    games: pd.DataFrame,
    table: HeroTable,
    max_steps: int,
    lineups_map=None,
    player_vocab=None,
    player_pool=None,
    form_map=None,
    hero_versions=None,
    patch_calendar=None,
    max_patch=None,
    patch_descriptors=None,
):
    samples, issues = seq.extract(
        games, table, max_steps, False, lineups_map, player_vocab, form_map
    )
    return seq.to_data(
        samples, table, {}, player_pool, hero_versions, patch_calendar, max_patch, patch_descriptors
    ), issues


def evaluate(name: str, data: dict, ppo: DraftPolicy, seq_paths: list[Path], table: HeroTable) -> dict:
    models = [SeqDraftPolicy.load(p) for p in seq_paths]
    if any(m.config.n_heroes != table.n_heroes for m in models):
        raise SystemExit(f"{name}: sequence model / hero table size mismatch")
    ls = seq_logits(models[0], data)
    for model in models[1:]:
        ls = ls + seq_logits(model, data)
    ls = ls / len(models)
    la = ppo_logits_for(ppo, data)
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    w = torch.tensor(BLEND_W, dtype=torch.float32)[ph].unsqueeze(1)
    blend = (1.0 - w) * la + w * ls
    return {
        "name": name,
        "seq_paths": [str(p) for p in seq_paths],
        "pure_seq": metrics(ls, data),
        "blend": metrics(blend, data),
        "blend_calibrated": metrics(blend / TEMPERATURE, data),
        "logits": {"seq": ls, "blend": blend},
    }


def paired_top3(old: dict, new: dict, data: dict, n_boot: int = 2000) -> dict:
    actions = data["actions"]
    def hits(logits):
        rank = logits.argsort(dim=-1, descending=True)
        return ((rank == actions.unsqueeze(1)).float().argmax(dim=1) + 1 <= 3).float()
    old_hits, new_hits = hits(old["logits"]["blend"]), hits(new["logits"]["blend"])
    diff = (new_hits - old_hits).numpy()
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "delta_top3": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "old_top3": float(old_hits.mean()),
        "new_top3": float(new_hits.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-dir", type=Path, default=Path("runs/agent_kpl_v7_ensemble"))
    parser.add_argument("--old-table-cutoff", default="2026-07-01")
    parser.add_argument("--new-dir", type=Path, default=Path("runs/bc_seq_oct42"))
    parser.add_argument("--new-table-cutoff", default="2026-10-01")
    parser.add_argument("--new-seq2", type=Path, default=None)
    parser.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v7_ensemble/policy_ppo.pt"))
    parser.add_argument("--test-start", default="2026-10-01")
    parser.add_argument("--test-end", default="2026-11-01")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--raw-games", type=Path, default=None)
    parser.add_argument("--player-pool-cutoff", default="2026-07-01")
    parser.add_argument("--hero-versions", type=Path, default=None)
    parser.add_argument("--patch-calendar", type=Path, default=None)
    parser.add_argument("--patch-descriptors", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/oct_holdout_v8.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    test = games[(games["date"] >= args.test_start) & (games["date"] < args.test_end)].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    ppo = DraftPolicy.load(args.ppo)

    old_table = build_table(
        games, args.old_table_cutoff, 42, heroes, hero_ids, args.old_dir / "hero_meta.npz"
    )
    new_table = build_table(
        games, args.new_table_cutoff, 42, heroes, hero_ids, args.new_dir / "hero_meta.npz"
    )
    old_data, old_issues = load_data(test, old_table, args.max_steps)
    lineups_map = player_vocab = player_pool = form_map = None
    if args.raw_games is not None:
        lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
            args.raw_games, new_table, args.player_pool_cutoff
        )
    hero_versions = seq.load_hero_versions(args.hero_versions) if args.hero_versions else None
    patch_calendar = seq.load_patch_calendar(args.patch_calendar) if args.patch_calendar else None
    patch_descriptors = seq.load_patch_descriptors(args.patch_descriptors) if args.patch_descriptors else None
    max_patch = None
    if patch_calendar is not None:
        train_days = {str(d)[:10] for d in games[games["date"] < args.test_start]["date"].astype(str)}
        max_patch = max(patch_calendar["date_to_patch"].get(d, 0) for d in train_days)
    new_data, new_issues = load_data(
        test,
        new_table,
        args.max_steps,
        lineups_map,
        player_vocab,
        player_pool,
        form_map,
        hero_versions,
        patch_calendar,
        max_patch,
        patch_descriptors,
    )

    old_paths = [args.old_dir / "policy_seq.pt"]
    if (args.old_dir / "policy_seq_s43.pt").exists():
        old_paths.append(args.old_dir / "policy_seq_s43.pt")
    new_paths = [args.new_dir / "policy_seq.pt"]
    if args.new_seq2 is not None:
        new_paths.append(args.new_seq2)
    elif (args.new_dir / "policy_seq_s43.pt").exists():
        new_paths.append(args.new_dir / "policy_seq_s43.pt")

    old = evaluate("v7", old_data, ppo, old_paths, old_table)
    new = evaluate("v8", new_data, ppo, new_paths, new_table)

    result = {
        "test": {
            "games": int(len(test)),
            "start": args.test_start,
            "end": args.test_end,
            "old_decisions": len(old_data["actions"]),
            "new_decisions": len(new_data["actions"]),
            "old_issues": old_issues,
            "new_issues": new_issues,
            "old_table_cutoff": args.old_table_cutoff,
            "new_table_cutoff": args.new_table_cutoff,
        },
        "v7": {k: v for k, v in old.items() if k != "logits"},
        "v8": {k: v for k, v in new.items() if k != "logits"},
        "paired_blend_top3": paired_top3(old, new, old_data),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    def row(name, m):
        return f"{name:16s} n={m['overall']['n']:5d}  top1={m['overall']['top1']:.4f}  top3={m['overall']['top3']:.4f}  ll={m['overall']['log_loss']:.4f}"

    print(json.dumps(result["test"], ensure_ascii=False, indent=2))
    print(row("v7 pure-seq", old["pure_seq"]))
    print(row("v8 pure-seq", new["pure_seq"]))
    print(row("v7 blend", old["blend"]))
    print(row("v8 blend", new["blend"]))
    print("paired blend Top-3:", json.dumps(result["paired_blend_top3"], ensure_ascii=False))
    print(f"[oct] wrote {args.out}")


if __name__ == "__main__":
    main()
