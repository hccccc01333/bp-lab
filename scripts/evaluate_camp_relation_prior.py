"""Evaluate Camp App hero-relation priors on top of v12.

The relation tables are scraped from the official Camp App UI by
``scripts/scrape_camp_hero_relations_ui.py``.  This script turns them into
three matrices:

* directed counter index: hero A counters hero B;
* symmetric duo index: A + B;
* symmetric trio-pair index: max/mean trio index containing A + B.

For a pick action it adds

    alpha * (counter[candidate, opponent picks].mean
             + w_duo * duo[candidate, own picks].mean
             + w_trio * trio_pair[candidate, own picks].mean)

to the v12 logits.  Alpha/weights are tuned on September; October is evaluated
once with a paired bootstrap.

Caveat: the Camp relation page is a *current* snapshot (2026-11-07), so the
October evaluation is a development test, not a clean point-in-time holdout.
The model weights themselves are still the rolling v12 trained before October.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from evaluate_oct_holdout import (  # noqa: E402
    BLEND_W,
    build_table,
    load_data,
    metrics,
    seq_logits,
)
from tune_blend import logits_for as ppo_logits_for  # noqa: E402
import train_bc_seq as seq  # noqa: E402


def phase_blend(la: torch.Tensor, ls: torch.Tensor, data: dict) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    w = torch.tensor(BLEND_W, dtype=torch.float32)[ph].unsqueeze(1)
    return (1.0 - w) * la + w * ls


def load_relation_matrices(
    path: Path, hero_ids: list[int], name_to_id: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    index = {int(h): i for i, h in enumerate(hero_ids)}
    n = len(hero_ids)

    yuanliu = {
        "坦克": "元流之子(坦克)",
        "法师": "元流之子(法师)",
        "刺客": "元流之子(刺客)",
        "射手": "元流之子(射手)",
        "辅助": "元流之子(辅助)",
    }

    def hero_index(name: str | None, role: str | None = None) -> int | None:
        if not name:
            return None
        if name == "元流之子" and role:
            for token in str(role).replace("/", " ").split():
                if token in yuanliu:
                    name = yuanliu[token]
                    break
        if name not in name_to_id:
            return None
        return index.get(int(name_to_id[name]))

    c_sum = np.zeros((n, n), dtype=np.float64)
    c_cnt = np.zeros((n, n), dtype=np.float64)
    d_sum = np.zeros((n, n), dtype=np.float64)
    d_cnt = np.zeros((n, n), dtype=np.float64)
    t_sum = np.zeros((n, n), dtype=np.float64)
    t_cnt = np.zeros((n, n), dtype=np.float64)

    heroes_with_data = 0
    duo_rows = 0
    trio_rows = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        a = index.get(int(rec["hero_id"]))
        if a is None:
            continue
        heroes_with_data += 1
        for row in rec.get("counters") or []:
            b = hero_index(str(row.get("hero")), row.get("role"))
            if b is None:
                continue
            c_sum[a, b] += float(row["index"])
            c_cnt[a, b] += 1
        for row in rec.get("countered_by") or []:
            b = hero_index(str(row.get("hero")), row.get("role"))
            if b is None:
                continue
            # b counters a
            c_sum[b, a] += float(row["index"])
            c_cnt[b, a] += 1
        for row in rec.get("duo") or []:
            a_id = hero_index(str(row.get("a")))
            b_id = hero_index(str(row.get("b")))
            if a_id is None or b_id is None or a_id == b_id:
                continue
            v = float(row["index"])
            d_sum[a_id, b_id] += v
            d_cnt[a_id, b_id] += 1
            d_sum[b_id, a_id] += v
            d_cnt[b_id, a_id] += 1
            duo_rows += 1
        for row in rec.get("trio") or []:
            ids = [hero_index(str(x)) for x in row.get("heroes") or []]
            ids = [x for x in ids if x is not None]
            if len(ids) < 3:
                continue
            v = float(row["index"])
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    t_sum[ids[i], ids[j]] += v
                    t_cnt[ids[i], ids[j]] += 1
                    t_sum[ids[j], ids[i]] += v
                    t_cnt[ids[j], ids[i]] += 1
            trio_rows += 1

    c = np.divide(c_sum, c_cnt, out=np.zeros_like(c_sum), where=c_cnt > 0)
    d = np.divide(d_sum, d_cnt, out=np.zeros_like(d_sum), where=d_cnt > 0)
    t = np.divide(t_sum, t_cnt, out=np.zeros_like(t_sum), where=t_cnt > 0)
    c = c - c.T  # net counter

    def scale(mat: np.ndarray) -> np.ndarray:
        vals = mat[mat != 0]
        if vals.size == 0:
            return mat.astype(np.float32)
        std = float(vals.std())
        if std <= 1e-8:
            std = 1.0
        return np.clip(mat / std, -3.0, 3.0).astype(np.float32)

    stats = {
        "heroes_with_data": heroes_with_data,
        "counter_edges": int((c_cnt > 0).sum()),
        "duo_edges": int((d_cnt > 0).sum()),
        "trio_pair_edges": int((t_cnt > 0).sum()),
        "duo_rows": duo_rows,
        "trio_rows": trio_rows,
        "counter_nonzero": int((c != 0).sum()),
    }
    return scale(c), scale(d), scale(t), stats


def relation_prior(
    data: dict,
    counter: np.ndarray,
    duo: np.ndarray,
    trio: np.ndarray,
    w_duo: float,
    w_trio: float,
) -> torch.Tensor:
    n = len(data["actions"])
    out = np.zeros((n, counter.shape[0]), dtype=np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        if len(opp):
            out[i] += counter[:, opp].mean(axis=1)
        if len(own):
            out[i] += w_duo * duo[:, own].mean(axis=1)
        if len(own) >= 2 and w_trio:
            out[i] += w_trio * trio[:, own].mean(axis=1)
    out = (out - out.mean()) / (out.std() + 1e-6)
    return torch.as_tensor(out)


def ban_relation_prior(
    data: dict,
    counter: np.ndarray,
    duo: np.ndarray,
    w_duo: float,
) -> torch.Tensor:
    """Score a ban candidate by how much it threatens our picks / helps theirs."""
    n = len(data["actions"])
    out = np.zeros((n, counter.shape[0]), dtype=np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        if len(own):
            out[i] += counter[:, own].mean(axis=1)
        if len(opp):
            out[i] += w_duo * duo[:, opp].mean(axis=1)
    out = (out - out.mean()) / (out.std() + 1e-6)
    return torch.as_tensor(out)


def apply_prior(
    logits: torch.Tensor,
    prior: torch.Tensor,
    data: dict,
    alpha: float,
    phases: tuple[int, ...] = (1, 3),
) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    mask = torch.zeros_like(ph, dtype=torch.bool)
    for phase in phases:
        mask |= ph == phase
    return logits + alpha * torch.where(mask.unsqueeze(1), prior, torch.zeros_like(prior))


def paired_top3(base_logits, after_logits, data, n_boot: int = 2000) -> dict:
    actions = data["actions"]

    def hits(logits):
        rank = logits.argsort(dim=-1, descending=True)
        return ((rank == actions.unsqueeze(1)).float().argmax(dim=1) + 1 <= 3).float()

    diff = (hits(after_logits) - hits(base_logits)).numpy()
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "delta_top3": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--seq", type=Path, default=Path("runs/bc_seq_v12a42/policy_seq.pt"))
    ap.add_argument("--seq2", type=Path, default=Path("runs/bc_seq_v12a43/policy_seq.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--table-cutoff", default="2026-10-01")
    ap.add_argument("--player-pool-cutoff", default="2026-07-01")
    ap.add_argument("--out", type=Path, default=Path("reports/camp_relation_prior.json"))
    ap.add_argument("--control-shuffles", type=int, default=0)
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
        int(h)
        for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, args.table_cutoff, 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
        args.raw_games, table, args.player_pool_cutoff
    )
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    sep_data, _ = load_data(
        sep,
        table,
        20,
        lineups_map,
        player_vocab,
        player_pool,
        form_map,
        patch_descriptors=patch_desc,
    )
    oct_data, _ = load_data(
        oct_,
        table,
        20,
        lineups_map,
        player_vocab,
        player_pool,
        form_map,
        patch_descriptors=patch_desc,
    )

    ppo = DraftPolicy.load(args.ppo)
    models = [SeqDraftPolicy.load(args.seq), SeqDraftPolicy.load(args.seq2)]
    for model in models:
        if model.config.n_heroes != table.n_heroes:
            raise SystemExit("sequence model / hero table size mismatch")

    def base(data):
        ls = sum(seq_logits(m, data) for m in models) / len(models)
        return phase_blend(ppo_logits_for(ppo, data), ls, data)

    sep_base, oct_base = base(sep_data), base(oct_data)
    counter, duo, trio, rel_stats = load_relation_matrices(
        args.relations, table.hero_ids, name_to_id
    )

    priors = {}
    for w_duo in (0.5, 1.0):
        for w_trio in (0.0, 0.5):
            priors[(w_duo, w_trio)] = (
                relation_prior(sep_data, counter, duo, trio, w_duo, w_trio),
                relation_prior(oct_data, counter, duo, trio, w_duo, w_trio),
            )

    ban_priors = {}
    for w_duo in (0.0, 0.5, 1.0):
        ban_priors[w_duo] = (
            ban_relation_prior(sep_data, counter, duo, w_duo),
            ban_relation_prior(oct_data, counter, duo, w_duo),
        )

    rows = []
    best = None
    for (w_duo, w_trio), (sep_prior, _) in priors.items():
        for alpha in np.round(np.arange(0.0, 0.81, 0.04), 2):
            m = metrics(apply_prior(sep_base, sep_prior, sep_data, float(alpha)), sep_data)["overall"]
            row = {
                "alpha": float(alpha),
                "w_duo": w_duo,
                "w_trio": w_trio,
                "sep_top1": m["top1"],
                "sep_top3": m["top3"],
            }
            rows.append(row)
            if best is None or (m["top3"], m["top1"]) > (best["sep_top3"], best["sep_top1"]):
                best = row

    ban_rows = []
    best_ban = None
    for w_duo, (sep_bp, _) in ban_priors.items():
        for alpha in np.round(np.arange(0.0, 0.81, 0.04), 2):
            m = metrics(apply_prior(sep_base, sep_bp, sep_data, float(alpha), (2,)), sep_data)["ban2"]
            row = {
                "alpha": float(alpha),
                "w_duo": w_duo,
                "sep_ban2_top1": m["top1"],
                "sep_ban2_top3": m["top3"],
            }
            ban_rows.append(row)
            if best_ban is None or (m["top3"], m["top1"]) > (
                best_ban["sep_ban2_top3"],
                best_ban["sep_ban2_top1"],
            ):
                best_ban = row

    sep_prior, oct_prior = priors[(best["w_duo"], best["w_trio"])]
    sep_after = metrics(apply_prior(sep_base, sep_prior, sep_data, best["alpha"]), sep_data)
    oct_after_logits = apply_prior(oct_base, oct_prior, oct_data, best["alpha"])
    oct_after = metrics(oct_after_logits, oct_data)
    base_oct = metrics(oct_base, oct_data)

    sep_bp, oct_bp = ban_priors[best_ban["w_duo"]]
    oct_ban_logits = apply_prior(oct_base, oct_bp, oct_data, best_ban["alpha"], (2,))
    oct_ban = metrics(oct_ban_logits, oct_data)
    combined_logits = apply_prior(
        oct_after_logits, oct_bp, oct_data, best_ban["alpha"], (2,)
    )
    oct_combined = metrics(combined_logits, oct_data)

    mask_results = {}
    for name, phases in (("pick1", (1,)), ("pick2", (3,)), ("pick12", (1, 3))):
        mask_results[name] = {
            "sep": metrics(apply_prior(sep_base, sep_prior, sep_data, best["alpha"], phases), sep_data)["overall"],
            "oct": metrics(apply_prior(oct_base, oct_prior, oct_data, best["alpha"], phases), oct_data)["overall"],
        }

    shuffle_control = None
    if args.control_shuffles:
        rng = np.random.default_rng(123)
        deltas = []
        base_metrics = metrics(oct_base, oct_data)["overall"]
        for _ in range(args.control_shuffles):
            perm = rng.permutation(len(table.hero_ids))
            c2 = counter[perm][:, perm]
            d2 = duo[perm][:, perm]
            t2 = trio[perm][:, perm]
            p_oct = relation_prior(
                oct_data, c2, d2, t2, best["w_duo"], best["w_trio"]
            )
            b_oct = ban_relation_prior(oct_data, c2, d2, best_ban["w_duo"])
            logits = apply_prior(oct_base, p_oct, oct_data, best["alpha"], (1, 3))
            logits = apply_prior(logits, b_oct, oct_data, best_ban["alpha"], (2,))
            m = metrics(logits, oct_data)["overall"]
            deltas.append(float(m["top3"] - base_metrics["top3"]))
        actual = float(oct_combined["overall"]["top3"] - base_metrics["top3"])
        deltas_arr = np.asarray(deltas)
        shuffle_control = {
            "n": int(args.control_shuffles),
            "actual_delta_top3": actual,
            "shuffle_mean": float(deltas_arr.mean()),
            "shuffle_q025": float(np.quantile(deltas_arr, 0.025)),
            "shuffle_q975": float(np.quantile(deltas_arr, 0.975)),
            "actual_percentile": float((deltas_arr < actual).mean()),
        }

    result = {
        "relations": str(args.relations),
        "relation_stats": rel_stats,
        "tune_month": "2026-09",
        "test_month": "2026-10",
        "caveat": "Camp relation snapshot is 2026-11-07; October is a development test, not a clean point-in-time holdout.",
        "sep_base": metrics(sep_base, sep_data)["overall"],
        "sep_after": sep_after["overall"],
        "oct_base": base_oct["overall"],
        "oct_after": oct_after["overall"],
        "oct_base_full": base_oct,
        "oct_after_full": oct_after,
        "oct_masks": mask_results,
        "best": best,
        "best_ban": best_ban,
        "oct_ban": oct_ban["overall"],
        "oct_ban_full": oct_ban,
        "oct_combined": oct_combined["overall"],
        "oct_combined_full": oct_combined,
        "paired_top3": paired_top3(oct_base, oct_after_logits, oct_data),
        "paired_top3_combined": paired_top3(oct_base, combined_logits, oct_data),
        "ban_grid": ban_rows,
        "shuffle_control": shuffle_control,
        "grid": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "relation_stats",
                    "sep_base",
                    "sep_after",
                    "oct_base",
                    "oct_after",
                    "best",
                    "paired_top3",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[relation-prior] wrote {args.out}")


if __name__ == "__main__":
    main()
