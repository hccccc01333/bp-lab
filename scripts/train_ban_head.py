"""Train a Ban reranker on KPL ban actions (medium-sample experiment).

Pipeline:
  * v9 rolling sequence logits (no PPO, no leakage from the full model);
  * 91m as-of-date meta prior;
  * candidate features: base logit, meta prior, hero meta, role, phase, counts;
  * train on September bans, validate October, test November;
  * compare grouped Top-1/Top-3 with the base logit ranking.

This is a research script: it does not touch the deployed runtime yet.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from evaluate_oct_holdout import build_table, load_data, seq_logits  # noqa: E402
import train_bc_seq as seq  # noqa: E402

PHASES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
ROLE_NAMES = ["对抗路", "打野", "中路", "发育路", "游走", "unknown"]


def load_meta_prior(path: Path):
    data = np.load(path)
    dates = [str(x)[:10] for x in data["dates"].tolist()]
    return {d: i for i, d in enumerate(dates)}, data["prior"], {int(h): i for i, h in enumerate(data["hero_ids"].tolist())}


def build_candidates(data: dict, start: int, end: int, meta_idx, meta_mat, meta_pos, table) -> tuple[np.ndarray, np.ndarray, list[int]]:
    X, y, groups = [], [], []
    hit = 0
    for i in range(len(data["actions"])):
        if data["kinds"][i] != "ban":
            continue
        phase = int(data["phases"][i])
        if phase not in (0, 2):
            continue
        if not (start <= i < end):
            continue
        action = int(data["actions"][i])
        prefix = data["prefix_heroes"][i].numpy()
        n = int(data["seq_len"][i])
        used = set(int(x) for x in prefix[:n] if x >= 0)
        if action in used:
            continue
        cand = [j for j in range(len(table.hero_ids)) if j not in used]
        if not cand:
            continue
        date = str(pd.Timestamp(data["dates"][i]))[:10]
        mrow = meta_idx.get(date)
        base = data["_base_logits"][i]
        final_prior = meta_mat[mrow] if mrow is not None else np.zeros(len(table.hero_ids), dtype=np.float32)
        own_side = int(data["sides"][i])
        own_picks = sum(1 for j in range(n) if int(data["prefix_kind"][i][j]) == 1 and int(data["prefix_side"][i][j]) == own_side)
        opp_picks = sum(1 for j in range(n) if int(data["prefix_kind"][i][j]) == 1 and int(data["prefix_side"][i][j]) != own_side)
        own_bans = sum(1 for j in range(n) if int(data["prefix_kind"][i][j]) == 0 and int(data["prefix_side"][i][j]) == own_side)
        opp_bans = sum(1 for j in range(n) if int(data["prefix_kind"][i][j]) == 0 and int(data["prefix_side"][i][j]) != own_side)
        phase_vec = [1.0 if phase == 0 else 0.0, 1.0 if phase == 2 else 0.0]
        for j in cand:
            role = np.zeros(len(ROLE_NAMES), dtype=np.float32)
            role[int(np.argmax(table.role_onehot[j]))] = 1.0
            feat = [
                float(base[j]),
                float(final_prior[j]),
                float(table.meta_pick_rate[j]),
                float(table.meta_ban_rate[j]),
                float(table.hero_value[j]) if hasattr(table, "hero_value") else 0.0,
                own_picks / 5.0,
                opp_picks / 5.0,
                own_bans / 5.0,
                opp_bans / 5.0,
                float(own_side),
                n / 20.0,
                *phase_vec,
                *role.tolist(),
            ]
            X.append(feat)
            y.append(1 if j == action else 0)
        groups.append(len(cand))
        hit += 1
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8), groups


def grouped_metrics(scores: np.ndarray, y: np.ndarray, groups: list[int]) -> dict:
    pos = 0
    top1 = top3 = 0
    for g in groups:
        s = scores[pos : pos + g]
        yy = y[pos : pos + g]
        pos += g
        if len(s) == 0:
            continue
        actual = np.flatnonzero(yy == 1)
        if len(actual) == 0:
            continue
        rank = int((s > s[actual[0]]).sum()) + 1
        top1 += rank == 1
        top3 += rank <= 3
    n = len(groups)
    return {"n": n, "top1": top1 / max(n, 1), "top3": top3 / max(n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq", type=Path, default=Path("runs/bc_seq_v9a42/policy_seq.pt"))
    ap.add_argument("--seq2", type=Path, default=Path("runs/bc_seq_v9a43/policy_seq.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/bc_seq_v9a42/hero_meta.npz"))
    ap.add_argument("--meta-prior", type=Path, default=Path("data/processed/91m/meta_prior.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--out", type=Path, default=Path("reports/ban_head.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
        args.raw_games, table, "2026-07-01"
    )
    models = [SeqDraftPolicy.load(args.seq), SeqDraftPolicy.load(args.seq2)]
    meta_idx, meta_mat, meta_pos = load_meta_prior(args.meta_prior)

    splits = {
        "train": ("2026-09-01", "2026-10-15"),
        "test": ("2026-10-15", "2026-11-01"),
    }
    data_splits = {}
    for name, (a, b) in splits.items():
        part = games[(games["date"] >= a) & (games["date"] < b)].copy()
        data, _ = load_data(
            part, table, 20, lineups_map, player_vocab, player_pool, form_map
        )
        ls = sum(seq_logits(m, data) for m in models) / len(models)
        ls = ls + 0.4 * torch.as_tensor(
            np.stack(
                [
                    meta_mat[meta_idx[str(pd.Timestamp(d))[:10]]]
                    if str(pd.Timestamp(d))[:10] in meta_idx
                    else np.zeros(len(table.hero_ids), dtype=np.float32)
                    for d in data["dates"]
                ]
            ),
            dtype=torch.float32,
        )
        data["_base_logits"] = ls.numpy()
        data_splits[name] = data

    Xtr, ytr, gtr = build_candidates(data_splits["train"], 0, len(data_splits["train"]["actions"]), meta_idx, meta_mat, meta_pos, table)
    Xva, yva, gva = build_candidates(data_splits["test"], 0, len(data_splits["test"]["actions"]), meta_idx, meta_mat, meta_pos, table)
    Xte, yte, gte = Xva, yva, gva
    print("rows", len(Xtr), len(Xva), len(Xte), "bans", len(gtr), len(gva), len(gte), flush=True)

    base_va = grouped_metrics(Xva[:, 0], yva, gva)
    base_te = grouped_metrics(Xte[:, 0], yte, gte)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=30,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=3.0,
        random_state=42,
    )
    model.fit(Xtr, ytr)
    pva = model.predict_proba(Xva)[:, 1]
    pte = model.predict_proba(Xte)[:, 1]
    result = {
        "rows": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
        "bans": {"train": len(gtr), "val": len(gva), "test": len(gte)},
        "base_test": base_va,
        "ban_head_test": grouped_metrics(pva, yva, gva),

        "feature_importance": sorted(
            zip([f"f{i}" for i in range(Xtr.shape[1])], model.feature_importances_.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )[:12],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[ban-head] wrote {args.out}")


if __name__ == "__main__":
    main()
