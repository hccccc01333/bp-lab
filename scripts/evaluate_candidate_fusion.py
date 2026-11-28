"""Fuse v9 and v12 candidate generators, then test union/fusion on October.

Candidate generation, not value rerank: v9 and v12 make different errors; a
rank-normalised fusion or a union of their top-K may cover the expert action
better.  v12 uses the best combined meta+relation prior; v9 stays base.

September tunes the fusion weight; October is evaluated once with a paired
bootstrap against v12 combined.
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
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from evaluate_oct_holdout import BLEND_W, build_table, load_data, metrics, seq_logits  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior,
    load_relation_matrices,
    relation_prior,
)
import train_bc_seq as seq  # noqa: E402


def phase_blend(la: torch.Tensor, ls: torch.Tensor, data: dict) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    w = torch.tensor(BLEND_W, dtype=torch.float32)[ph].unsqueeze(1)
    return (1.0 - w) * la + w * ls


def model_logits(seq_dirs: list[Path], data: dict) -> torch.Tensor:
    models = [SeqDraftPolicy.load(d / "policy_seq.pt") for d in seq_dirs]
    return sum(seq_logits(m, data) for m in models) / len(models)


def add_prior(logits, prior, data, alpha, phases):
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    mask = torch.zeros_like(ph, dtype=torch.bool)
    for p in phases:
        mask |= ph == p
    return logits + alpha * torch.where(mask.unsqueeze(1), prior, torch.zeros_like(prior))


def zscore(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = torch.where(mask, logits, torch.zeros_like(logits))
    m = x.mean(dim=1, keepdim=True)
    s = x.std(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.where(mask, (x - m) / s, torch.full_like(x, -1e9))


def topk_hits(logits: torch.Tensor, actions: torch.Tensor, k: int) -> torch.Tensor:
    order = logits.argsort(dim=-1, descending=True)[:, :k]
    return (order == actions.unsqueeze(1)).any(dim=1)


def union_hits(a: torch.Tensor, b: torch.Tensor, actions: torch.Tensor, k: int) -> torch.Tensor:
    oa = a.argsort(dim=-1, descending=True)[:, :k]
    ob = b.argsort(dim=-1, descending=True)[:, :k]
    return ((oa == actions.unsqueeze(1)).any(dim=1) | (ob == actions.unsqueeze(1)).any(dim=1))


def paired(a: torch.Tensor, b: torch.Tensor, actions: torch.Tensor, k: int, n_boot: int = 2000) -> dict:
    ha, hb = topk_hits(a, actions, k).float(), topk_hits(b, actions, k).float()
    diff = (hb - ha).numpy()
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "delta": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "base": float(ha.mean()),
        "after": float(hb.mean()),
    }


def build_selector_rows(logits_a, logits_b, data, meta, rel, ban, table, k=5, use_priors=True):
    """Return list of (features, label, candidate_ids, expert)."""
    za, zb = zscore(logits_a, data["mask"]), zscore(logits_b, data["mask"])
    order_a = logits_a.argsort(dim=-1, descending=True)
    order_b = logits_b.argsort(dim=-1, descending=True)
    H = logits_a.shape[1]
    rank_a = torch.empty_like(order_a)
    rank_b = torch.empty_like(order_b)
    rank_a.scatter_(1, order_a, torch.arange(H).expand_as(order_a))
    rank_b.scatter_(1, order_b, torch.arange(H).expand_as(order_b))
    roles = torch.as_tensor(table.role_onehot, dtype=torch.float32)
    meta_pick = torch.as_tensor(table.meta_pick_rate, dtype=torch.float32)
    meta_ban = torch.as_tensor(table.meta_ban_rate, dtype=torch.float32)
    kinds = data["kinds"]
    phases = data["phases"]
    sides = data["sides"].tolist()
    rows = []
    for i in range(len(data["actions"])):
        cand = sorted(set(order_a[i, :k].tolist()) | set(order_b[i, :k].tolist()))
        if not cand:
            continue
        ph = int(phases[i])
        side = int(sides[i])
        pick = 1.0 if kinds[i] == "pick" else 0.0
        ph_oh = [1.0 if ph == j else 0.0 for j in range(4)]
        side_oh = [1.0 if side == j else 0.0 for j in range(2)]
        feats = []
        for c in cand:
            row = [
                float(za[i, c]), float(zb[i, c]),
                1.0 / (float(rank_a[i, c]) + 1.0), 1.0 / (float(rank_b[i, c]) + 1.0),
                *[float(x) for x in roles[c]],
                float(meta_pick[c]), float(meta_ban[c]),
                *ph_oh, *side_oh, pick,
            ]
            if use_priors:
                row = row[:4] + [float(meta[i, c]), float(rel[i, c]), float(ban[i, c])] + row[4:]
            feats.append(row)
        expert = int(data["actions"][i])
        label = cand.index(expert) if expert in cand else -1
        rows.append((torch.tensor(feats, dtype=torch.float32), label, cand, expert))
    return rows


class ListwiseSelector(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Dropout(0.15),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_selector(rows, epochs=180, lr=1e-3):
    train = [r for r in rows if r[1] >= 0]
    if len(train) < 100:
        return None
    d = train[0][0].shape[1]
    model = ListwiseSelector(d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = 0.0
        for x, y, _cand, _expert in train:
            loss = loss + torch.nn.functional.cross_entropy(model(x).unsqueeze(0), torch.tensor([y]))
        loss = loss / len(train)
        loss.backward()
        opt.step()
    model.eval()
    return model


def eval_selector(model, rows, shuffle_candidates=False, return_hits=False):
    hit1 = hit3 = covered = 0
    h1, h3 = [], []
    with torch.no_grad():
        for x, y, cand, expert in rows:
            if shuffle_candidates:
                x = x[torch.randperm(len(x))]
            scores = model(x)
            order = scores.argsort(descending=True)
            pred = cand[int(order[0])]
            a = int(pred == expert)
            b = int(expert in [cand[int(j)] for j in order[:3]])
            hit1 += a
            hit3 += b
            h1.append(a)
            h3.append(b)
            covered += int(expert in cand)
    n = len(rows)
    out = {
        "n": n,
        "coverage": covered / n if n else 0.0,
        "top1": hit1 / n if n else 0.0,
        "top3": hit3 / n if n else 0.0,
    }
    if return_hits:
        return out, np.asarray(h1), np.asarray(h3)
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
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selector-out", type=Path, default=Path("runs/candidate_selector.pt"))
    ap.add_argument("--selector-noprior-out", type=Path, default=Path("runs/candidate_selector_noprior.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/candidate_fusion.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)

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
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    sep_data, _ = load_data(sep, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)
    oct_data, _ = load_data(oct_, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)

    v12_seq = model_logits([args.v12_dir, args.v12_dir2], sep_data)
    v12_oct_seq = model_logits([args.v12_dir, args.v12_dir2], oct_data)
    v12_ppo = DraftPolicy.load(args.v12_ppo)
    v12 = phase_blend(ppo_logits_for(v12_ppo, sep_data), v12_seq, sep_data)
    v12_oct = phase_blend(ppo_logits_for(v12_ppo, oct_data), v12_oct_seq, oct_data)
    v9 = model_logits([args.v9_dir, args.v9_dir2], sep_data)
    v9_oct = model_logits([args.v9_dir, args.v9_dir2], oct_data)

    # add the best combined v12 prior (meta + relation)
    counter, duo, trio, _ = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    rel_sep = relation_prior(sep_data, counter, duo, trio, 0.5, 0.0)
    rel_oct = relation_prior(oct_data, counter, duo, trio, 0.5, 0.0)
    ban_sep = ban_relation_prior(sep_data, counter, duo, 1.0)
    ban_oct = ban_relation_prior(oct_data, counter, duo, 1.0)
    dates = sorted(set(pd.to_datetime(sep_data["dates"]).normalize()) | set(pd.to_datetime(oct_data["dates"]).normalize()))
    daily = load_daily(args.daily)
    feats = rolling_zscores(daily, dates, 30, table.hero_ids)
    names = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]
    meta_sep = feature_prior(sep_data, feats, names)
    meta_oct = feature_prior(oct_data, feats, names)

    def combined(base, rel, ban, meta, data):
        out = add_prior(base, rel, data, 0.16, (1, 3))
        out = add_prior(out, ban, data, 0.08, (2,))
        return add_prior(out, meta, data, 0.40, (1, 2, 3))

    v12 = combined(v12, rel_sep, ban_sep, meta_sep, sep_data)
    v12_oct = combined(v12_oct, rel_oct, ban_oct, meta_oct, oct_data)

    rows = []
    best = None
    for w in np.round(np.arange(0.0, 1.01, 0.05), 2):
        fused = w * zscore(v12, sep_data["mask"]) + (1.0 - w) * zscore(v9, sep_data["mask"])
        m = metrics(fused, sep_data)["overall"]
        row = {"w_v12": float(w), "sep_top1": m["top1"], "sep_top3": m["top3"]}
        rows.append(row)
        if best is None or (m["top3"], m["top1"]) > (best["sep_top3"], best["sep_top1"]):
            best = row

    fused_oct = best["w_v12"] * zscore(v12_oct, oct_data["mask"]) + (1.0 - best["w_v12"]) * zscore(v9_oct, oct_data["mask"])
    base_oct = metrics(v12_oct, oct_data)
    fused_metrics = metrics(fused_oct, oct_data)

    # phase-wise source selection: tune on September, apply to October
    phase_names = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
    sep_m12, sep_m9 = metrics(v12, sep_data), metrics(v9, sep_data)
    phase_choice = {}
    hybrid_oct = v12_oct.clone()
    ph_oct = torch.as_tensor(oct_data["phases"], dtype=torch.long)
    for p, name in phase_names.items():
        use_v9 = sep_m9[name]["top3"] > sep_m12[name]["top3"]
        phase_choice[name] = "v9" if use_v9 else "v12"
        if use_v9:
            hybrid_oct[ph_oct == p] = v9_oct[ph_oct == p]
    hybrid_metrics = metrics(hybrid_oct, oct_data)

    # listwise selector over union candidates (expert-action imitation)
    sep_rows = build_selector_rows(v12, v9, sep_data, meta_sep, rel_sep, ban_sep, table)
    oct_rows = build_selector_rows(v12_oct, v9_oct, oct_data, meta_oct, rel_oct, ban_oct, table)
    selector = train_selector(sep_rows)
    selector_out = None
    selector_paired = None
    if selector is not None:
        sel_oct, h1, h3 = eval_selector(selector, oct_rows, return_hits=True)
        selector_out = {
            "oct": sel_oct,
            "oct_shuffled_candidates": eval_selector(selector, oct_rows, shuffle_candidates=True),
            "sep_train": eval_selector(selector, sep_rows),
        }
        rng = np.random.default_rng(0)
        def paired_hits(base_hits, new_hits):
            diff = new_hits - base_hits
            boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
            return {
                "delta": float(diff.mean()),
                "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                "base": float(base_hits.mean()),
                "after": float(new_hits.mean()),
            }
        selector_paired = {
            "top1": paired_hits(topk_hits(v12_oct, oct_data["actions"], 1).numpy(), h1),
            "top3": paired_hits(topk_hits(v12_oct, oct_data["actions"], 3).numpy(), h3),
        }
        # ablation: same selector without meta/relation features
        sep_rows_np = build_selector_rows(v12, v9, sep_data, meta_sep, rel_sep, ban_sep, table, use_priors=False)
        oct_rows_np = build_selector_rows(v12_oct, v9_oct, oct_data, meta_oct, rel_oct, ban_oct, table, use_priors=False)
        selector_np = train_selector(sep_rows_np)
        selector_out["no_priors"] = (
            eval_selector(selector_np, oct_rows_np) if selector_np is not None else None
        )
        if selector_np is not None:
            args.selector_noprior_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": selector_np.state_dict(),
                    "input_dim": sep_rows_np[0][0].shape[1],
                    "top_k": 5,
                    "use_priors": False,
                    "v9_dirs": [str(args.v9_dir), str(args.v9_dir2)],
                    "v12_dirs": [str(args.v12_dir), str(args.v12_dir2)],
                },
                args.selector_noprior_out,
            )
        # label-shuffle control: random candidate label per state
        rng_data = np.random.default_rng(args.seed + 999)
        sep_rows_shuf = []
        for x, y, cand, expert in sep_rows:
            y2 = int(rng_data.integers(0, len(cand))) if y >= 0 else -1
            sep_rows_shuf.append((x, y2, cand, expert))
        selector_shuf = train_selector(sep_rows_shuf)
        selector_out["label_shuffled_train"] = (
            eval_selector(selector_shuf, oct_rows) if selector_shuf is not None else None
        )
        args.selector_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": selector.state_dict(),
                "input_dim": sep_rows[0][0].shape[1],
                "top_k": 5,
                "use_priors": True,
                "v9_dirs": [str(args.v9_dir), str(args.v9_dir2)],
                "v12_dirs": [str(args.v12_dir), str(args.v12_dir2)],
            },
            args.selector_out,
        )

    result = {
        "best": best,
        "sep_base": metrics(v12, sep_data)["overall"],
        "sep_v9": metrics(v9, sep_data)["overall"],
        "sep_fused": metrics(best["w_v12"] * zscore(v12, sep_data["mask"]) + (1.0 - best["w_v12"]) * zscore(v9, sep_data["mask"]), sep_data)["overall"],
        "oct_base": base_oct["overall"],
        "oct_v9": metrics(v9_oct, oct_data)["overall"],
        "oct_fused": fused_metrics["overall"],
        "oct_fused_pick": fused_metrics["pick"],
        "oct_fused_ban": fused_metrics["ban"],
        "phase_choice": phase_choice,
        "oct_hybrid": hybrid_metrics["overall"],
        "oct_hybrid_full": hybrid_metrics,
        "paired_top1": paired(v12_oct, fused_oct, oct_data["actions"], 1),
        "paired_top3": paired(v12_oct, fused_oct, oct_data["actions"], 3),
        "paired_top3_hybrid": paired(v12_oct, hybrid_oct, oct_data["actions"], 3),
        "selector": selector_out,
        "selector_paired": selector_paired,
        "union_coverage": {
            "k3": float(union_hits(v12_oct, v9_oct, oct_data["actions"], 3).float().mean()),
            "k5": float(union_hits(v12_oct, v9_oct, oct_data["actions"], 5).float().mean()),
            "v12_k3": float(topk_hits(v12_oct, oct_data["actions"], 3).float().mean()),
            "v12_k5": float(topk_hits(v12_oct, oct_data["actions"], 5).float().mean()),
            "v9_k3": float(topk_hits(v9_oct, oct_data["actions"], 3).float().mean()),
            "v9_k5": float(topk_hits(v9_oct, oct_data["actions"], 5).float().mean()),
        },
        "grid": rows,
        "caveat": "v12 combined prior uses a current relation snapshot; October is developmental; fusion tuned on September",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("best", "phase_choice", "oct_base", "oct_v9", "oct_fused", "oct_hybrid", "selector", "selector_paired", "paired_top3_hybrid", "union_coverage")}, ensure_ascii=False, indent=2))
    print(f"[fusion] wrote {args.out}")


if __name__ == "__main__":
    main()
