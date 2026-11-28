"""Evaluate 91m daily hero meta as an as-of-date prior for v12.

For each KPL game date D, only daily rows with date < D are used.  Features are
cross-sectional z-scores over heroes for 30-day rolling win/pick/ban rates in
``赛事`` and ``巅峰千强``.  Alpha is tuned on September, October is evaluated
once with a paired bootstrap.

This is a medium-sample test (September 780 / October 3,300 decisions), not a
small forward-only test.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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

PHASES_PICK = (1, 3)
PHASES_BAN2 = (2,)


def phase_blend(la: torch.Tensor, ls: torch.Tensor, data: dict) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    w = torch.tensor(BLEND_W, dtype=torch.float32)[ph].unsqueeze(1)
    return (1.0 - w) * la + w * ls


def load_daily(path: Path, start: str = "2025-01-01") -> pd.DataFrame:
    table = pq.read_table(
        path,
        columns=["date", "hero_id", "bracket", "win_rate", "pick_rate", "ban_rate"],
    )
    df = table.to_pandas()
    df = df[df["bracket"].isin(["赛事", "巅峰千强"])].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"] >= pd.Timestamp(start)]
    return df


def rolling_zscores(daily: pd.DataFrame, dates: list[pd.Timestamp], window: int, hero_ids: list[int]) -> dict[str, pd.DataFrame]:
    """Return feature_name -> date x hero_id z-score frame."""
    out: dict[str, pd.DataFrame] = {}
    for bracket, prefix in (("赛事", "evt"), ("巅峰千强", "peak")):
        part = daily[daily["bracket"] == bracket]
        for metric in ("win_rate", "pick_rate", "ban_rate"):
            pivot = part.pivot_table(index="date", columns="hero_id", values=metric, aggfunc="mean")
            if pivot.empty:
                continue
            pivot = pivot.sort_index().reindex(columns=hero_ids)
            full_index = pd.date_range(pivot.index.min(), pivot.index.max(), freq="D")
            pivot = pivot.reindex(full_index)
            roll = pivot.rolling(window, min_periods=max(3, window // 4)).mean().shift(1)
            rows = []
            for date in dates:
                if date not in roll.index:
                    rows.append(pd.Series(0.0, index=roll.columns))
                    continue
                row = roll.loc[date]
                vals = row.to_numpy(dtype=float)
                mean = np.nanmean(vals) if np.isfinite(vals).any() else 0.0
                std = np.nanstd(vals) if np.isfinite(vals).any() else 1.0
                if not np.isfinite(std) or std < 1e-8:
                    std = 1.0
                rows.append(pd.Series((vals - mean) / std, index=roll.columns))
            out[f"{prefix}_{metric.replace('_rate','')}_{window}d"] = pd.DataFrame(rows, index=dates)
    return out


def feature_prior(
    data: dict,
    features: dict[str, pd.DataFrame],
    names: list[str],
    clip: float = 3.0,
) -> torch.Tensor:
    dates = pd.to_datetime(data["dates"]).normalize()
    n = len(data["actions"])
    h = len(data["meta_pick"])
    out = np.zeros((n, h), dtype=np.float32)
    for i, date in enumerate(dates):
        vecs = []
        for name in names:
            frame = features[name]
            if date in frame.index:
                vecs.append(frame.loc[date].to_numpy(dtype=float))
        if vecs:
            v = np.nanmean(np.stack(vecs), axis=0)
            out[i] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.clip(out, -clip, clip)
    return torch.as_tensor(out)


def apply_prior(logits, prior, data, alpha, phases):
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    mask = torch.zeros_like(ph, dtype=torch.bool)
    for p in phases:
        mask |= ph == p
    return logits + alpha * torch.where(mask.unsqueeze(1), prior, torch.zeros_like(prior))


def paired_top3(a, b, data, n_boot: int = 2000) -> dict:
    actions = data["actions"]

    def hits(x):
        rank = x.argsort(dim=-1, descending=True)
        return ((rank == actions.unsqueeze(1)).float().argmax(dim=1) + 1 <= 3).float()

    diff = (hits(b) - hits(a)).numpy()
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "delta_top3": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--seq", type=Path, default=Path("runs/bc_seq_v12a42/policy_seq.pt"))
    ap.add_argument("--seq2", type=Path, default=Path("runs/bc_seq_v12a43/policy_seq.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--out", type=Path, default=Path("reports/91m_meta_prior.json"))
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
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
        args.raw_games, table, "2026-07-01"
    )
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    sep_data, _ = load_data(sep, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)
    oct_data, _ = load_data(oct_, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)

    ppo = DraftPolicy.load(args.ppo)
    models = [SeqDraftPolicy.load(args.seq), SeqDraftPolicy.load(args.seq2)]

    def base(data):
        ls = sum(seq_logits(m, data) for m in models) / len(models)
        return phase_blend(ppo_logits_for(ppo, data), ls, data)

    sep_base, oct_base = base(sep_data), base(oct_data)
    all_dates = sorted(
        set(pd.to_datetime(sep_data["dates"]).normalize())
        | set(pd.to_datetime(oct_data["dates"]).normalize())
    )
    daily = load_daily(args.daily)
    feats_30 = rolling_zscores(daily, all_dates, 30, table.hero_ids)
    feats_7 = rolling_zscores(daily, all_dates, 7, table.hero_ids)

    feature_sets = {
        "evt_all": ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"],
        "peak_all": ["peak_win_30d", "peak_pick_30d", "peak_ban_30d"],
        "both": ["evt_win_30d", "evt_pick_30d", "evt_ban_30d", "peak_win_30d", "peak_pick_30d", "peak_ban_30d"],
        "both_trend": ["evt_win_30d", "evt_pick_30d", "evt_ban_30d", "peak_win_30d", "peak_pick_30d", "peak_ban_30d", "evt_win_7d", "peak_win_7d"],
    }
    # pick and ban use the same feature set, but different phase masks.
    rows = []
    best = None
    for set_name, names in feature_sets.items():
        names = [n for n in names if n in feats_30 or n in feats_7]
        prior_sep = feature_prior(sep_data, {**feats_30, **feats_7}, names)
        prior_oct = feature_prior(oct_data, {**feats_30, **feats_7}, names)
        for alpha in np.round(np.arange(0.0, 0.81, 0.04), 2):
            m = metrics(apply_prior(sep_base, prior_sep, sep_data, float(alpha), PHASES_PICK + PHASES_BAN2), sep_data)["overall"]
            row = {"feature_set": set_name, "alpha": float(alpha), "sep_top1": m["top1"], "sep_top3": m["top3"]}
            rows.append(row)
            if best is None or (m["top3"], m["top1"]) > (best["sep_top3"], best["sep_top1"]):
                best = dict(row, prior_sep=prior_sep, prior_oct=prior_oct)
    assert best is not None
    after_logits = apply_prior(oct_base, best["prior_oct"], oct_data, best["alpha"], PHASES_PICK + PHASES_BAN2)
    after = metrics(after_logits, oct_data)
    base_oct = metrics(oct_base, oct_data)
    shuffle_control = None
    if args.control_shuffles:
        rng = np.random.default_rng(123)
        names = [n for n in feature_sets[best["feature_set"]] if n in feats_30 or n in feats_7]
        all_feats = {**feats_30, **feats_7}
        base_top3 = metrics(oct_base, oct_data)["overall"]["top3"]
        actual_delta = float(metrics(after_logits, oct_data)["overall"]["top3"] - base_top3)
        deltas = []
        for _ in range(args.control_shuffles):
            shuffled = {}
            for name in names:
                frame = all_feats[name]
                vals = frame.to_numpy(copy=True)
                for r in range(vals.shape[0]):
                    vals[r] = rng.permutation(vals[r])
                shuffled[name] = pd.DataFrame(vals, index=frame.index, columns=frame.columns)
            prior = feature_prior(oct_data, shuffled, names)
            logits = apply_prior(oct_base, prior, oct_data, best["alpha"], PHASES_PICK + PHASES_BAN2)
            deltas.append(float(metrics(logits, oct_data)["overall"]["top3"] - base_top3))
        arr = np.asarray(deltas)
        shuffle_control = {
            "n": int(args.control_shuffles),
            "actual_delta_top3": actual_delta,
            "shuffle_mean": float(arr.mean()),
            "shuffle_q025": float(np.quantile(arr, 0.025)),
            "shuffle_q975": float(np.quantile(arr, 0.975)),
            "actual_percentile": float((arr < actual_delta).mean()),
        }

    result = {
        "daily": str(args.daily),
        "sep_base": metrics(sep_base, sep_data)["overall"],
        "sep_after": metrics(apply_prior(sep_base, best["prior_sep"], sep_data, best["alpha"], PHASES_PICK + PHASES_BAN2), sep_data)["overall"],
        "oct_base": base_oct["overall"],
        "oct_after": after["overall"],
        "oct_after_pick": after["pick"],
        "oct_after_ban": after["ban"],
        "best": {k: v for k, v in best.items() if k not in ("prior_sep", "prior_oct")},
        "paired_top3": paired_top3(oct_base, after_logits, oct_data),
        "grid": rows,
        "caveat": "as-of-date daily data strictly before game date; September tune, October test",
        "shuffle_control": shuffle_control,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("sep_base", "sep_after", "oct_base", "oct_after", "best", "paired_top3")}, ensure_ascii=False, indent=2))
    print(f"[91m-prior] wrote {args.out}")


if __name__ == "__main__":
    main()
