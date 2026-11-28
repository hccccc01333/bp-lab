"""Test whether 2000-2500 Camp hero-ban rates add signal to v8.

The Camp prior is built only from the local ranked BP dataset.  Alpha is tuned
on September (still before October), then October is evaluated once.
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

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from evaluate_oct_holdout import BLEND_W, PHASES, build_table, load_data, metrics, seq_logits  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402


def phase_blend(la: torch.Tensor, ls: torch.Tensor, data: dict) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    w = torch.tensor(BLEND_W, dtype=torch.float32)[ph].unsqueeze(1)
    return (1.0 - w) * la + w * ls


def prior_vector(meta: pd.DataFrame, hero_ids: list[int], kind: str) -> np.ndarray:
    col = "ban_rate" if kind == "ban" else "pick_rate"
    src = meta.set_index("hero_id")[col].to_dict()
    base = float(meta[col].mean())
    vec = np.zeros(len(hero_ids), dtype=np.float32)
    for i, hid in enumerate(hero_ids):
        if hid in src and src[hid] > 0:
            vec[i] = float(np.log((src[hid] + 1e-4) / (base + 1e-4)))
    return np.clip(vec, -1.5, 1.5)


def apply_prior(logits, data, prior_ban, prior_pick, alpha, beta):
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    pb = torch.as_tensor(prior_ban, dtype=torch.float32).unsqueeze(0)
    pp = torch.as_tensor(prior_pick, dtype=torch.float32).unsqueeze(0)
    out = logits + alpha * torch.where((ph == 0).unsqueeze(1) | (ph == 2).unsqueeze(1), pb, torch.zeros_like(pb))
    out = out + beta * torch.where((ph == 1).unsqueeze(1) | (ph == 3).unsqueeze(1), pp, torch.zeros_like(pp))
    return out


def evaluate(logits, data, prior_ban, prior_pick, alpha, beta):
    return metrics(apply_prior(logits, data, prior_ban, prior_pick, alpha, beta), data)


def paired_top3(base_logits, after_logits, data, n_boot: int = 2000) -> dict:
    actions = data["actions"]
    def hits(logits):
        rank = logits.argsort(dim=-1, descending=True)
        return ((rank == actions.unsqueeze(1)).float().argmax(dim=1) + 1 <= 3).float()
    diff = (hits(after_logits) - hits(base_logits)).numpy()
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "delta": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=Path, default=Path("runs/bc_seq_oct42/policy_seq.pt"))
    parser.add_argument("--seq2", type=Path, default=Path("runs/bc_seq_oct43/policy_seq.pt"))
    parser.add_argument("--meta", type=Path, default=Path("runs/bc_seq_oct42/hero_meta.npz"))
    parser.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v8_final/policy_ppo.pt"))
    parser.add_argument("--camp-meta", type=Path, default=Path("data/processed/camp_ranked_meta.parquet"))
    parser.add_argument("--table-cutoff", default="2026-10-01")
    parser.add_argument("--out", type=Path, default=Path("reports/camp_prior_tuning.json"))
    args = parser.parse_args()
    out_path = args.out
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
    meta = pd.read_parquet(args.camp_meta)
    table = build_table(games, args.table_cutoff, 42, heroes, hero_ids, args.meta)
    sep_data, _ = load_data(sep, table, 20)
    oct_data, _ = load_data(oct_, table, 20)

    ppo = DraftPolicy.load(args.ppo)
    models = [SeqDraftPolicy.load(args.seq), SeqDraftPolicy.load(args.seq2)]
    def base(data):
        ls = sum(seq_logits(m, data) for m in models) / len(models)
        return phase_blend(ppo_logits_for(ppo, data), ls, data)
    sep_base, oct_base = base(sep_data), base(oct_data)
    pb = prior_vector(meta, table.hero_ids, "ban")
    pp = prior_vector(meta, table.hero_ids, "pick")

    rows = []
    best = None
    for alpha in np.round(np.arange(0.0, 0.51, 0.02), 2):
        m = evaluate(sep_base, sep_data, pb, pp, float(alpha), 0.0)
        row = {"alpha": float(alpha), "sep_top1": m["overall"]["top1"], "sep_top3": m["overall"]["top3"]}
        rows.append(row)
        if best is None or (m["overall"]["top3"], m["overall"]["top1"]) > (best["sep_top3"], best["sep_top1"]):
            best = row
    oct_after_logits = apply_prior(oct_base, oct_data, pb, pp, best["alpha"], 0.0)
    oct_after = metrics(oct_after_logits, oct_data)
    base_oct = metrics(oct_base, oct_data)
    result = {
        "camp_meta": {
            "battles": int(meta["ban"].sum() / 10),
            "heroes": int(len(meta)),
            "source": "data/processed/camp_ranked_meta.parquet",
        },
        "tune_month": "2026-09",
        "test_month": "2026-10",
        "sep_base": metrics(sep_base, sep_data)["overall"],
        "oct_base": base_oct["overall"],
        "best_alpha": best["alpha"],
        "oct_after": oct_after,
        "paired_top3": paired_top3(oct_base, oct_after_logits, oct_data),
        "grid": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("sep_base", "oct_base", "best_alpha", "oct_after")}, ensure_ascii=False, indent=2))
    print(f"[camp-prior] wrote {out_path}")


if __name__ == "__main__":
    main()
