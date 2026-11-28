"""Multi-seed paired comparison: baseline A05 vs cold-start top-up A05."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kplbp.bench.stats import paired_cluster_bootstrap

from .replay_diagnostics import load

COLD_HERO_IDS = (138, 547, 549, 545)
CONTROL_HERO_IDS = (112, 523)
SEEDS = tuple(range(42, 50))
A05_EXPERIMENT_ID = "BP-A-REC-005"


def _expert_ids(df: pd.DataFrame) -> pd.Series:
    heroes = sorted(int(h) for h in pd.read_parquet("data/processed/heroes.parquet")["hero_id"])
    return df["expert_index"].apply(lambda idx: heroes[int(idx)] if 0 <= int(idx) < len(heroes) else -1)


def _arm(base_dir: Path, seed: int) -> pd.DataFrame:
    df = load(base_dir / f"seed_{seed}" / "predictions.parquet")
    df["expert_hero_id"] = _expert_ids(df)
    return df


def compare_multiseed(
    baseline_dirs: tuple[Path, ...],
    topup_dir: Path,
    *,
    seeds: tuple[int, ...] = SEEDS,
    cold_ids: tuple[int, ...] = COLD_HERO_IDS,
) -> dict[str, Any]:
    # ``baseline_dirs`` / ``topup_dir`` are OUT dirs; predictions live under
    # <out_dir>/<experiment_id>/seed_<N>/predictions.parquet.
    base_exp_dirs = [Path(d) / A05_EXPERIMENT_ID for d in baseline_dirs]
    topup_exp_dir = Path(topup_dir) / A05_EXPERIMENT_ID
    per_seed: dict[str, Any] = {}
    for seed in seeds:
        bdf = next(
            (
                _arm(d, seed)
                for d in base_exp_dirs
                if (d / f"seed_{seed}" / "predictions.parquet").exists()
            ),
            None,
        )
        tpath = topup_exp_dir / f"seed_{seed}" / "predictions.parquet"
        if bdf is None or not tpath.exists():
            continue
        tdf = _arm(topup_exp_dir, seed)
        if not bdf["decision_id"].equals(tdf["decision_id"]):
            raise ValueError(f"seed {seed}: decision ids differ between arms")
        b_hit = (bdf["expert_rank"] <= 3).astype(float).to_numpy()
        t_hit = (tdf["expert_rank"] <= 3).astype(float).to_numpy()
        clusters = bdf["series_id"].astype(str).to_numpy()
        boot = paired_cluster_bootstrap(t_hit, b_hit, clusters, n_boot=500, seed=seed)

        cold_b = bdf["expert_hero_id"].isin(cold_ids).to_numpy()
        cboot = None
        if cold_b.sum() >= 8:
            cboot = paired_cluster_bootstrap(
                t_hit[cold_b], b_hit[cold_b], clusters[cold_b], n_boot=500, seed=seed
            )
        per_seed[str(seed)] = {
            "n": int(len(bdf)),
            "n_cold": int(cold_b.sum()),
            "overall_delta": float(boot["delta"]),
            "overall_ci": list(boot["ci"]),
            "cold_delta": float(cboot["delta"]) if cboot else None,
            "cold_ci": list(cboot["ci"]) if cboot else None,
            "cold_mean_rank_baseline": float(bdf.loc[cold_b, "expert_rank"].mean()),
            "cold_mean_rank_topup": float(tdf.loc[cold_b, "expert_rank"].mean()),
        }
    return {"seeds": [int(s) for s in per_seed], "per_seed": per_seed}


def summarise(result: dict[str, Any]) -> dict[str, Any]:
    vals = result["per_seed"]
    od = [v["overall_delta"] for v in vals.values()]
    cd = [v["cold_delta"] for v in vals.values() if v["cold_delta"] is not None]
    opos = sum(1 for v in vals.values() if v["overall_ci"][0] > 0)
    cpos = sum(1 for v in vals.values() if v["cold_ci"] and v["cold_ci"][0] > 0)
    return {
        "n_seeds": len(vals),
        "overall_delta_mean": float(np.mean(od)) if od else None,
        "overall_delta_sd": float(np.std(od)) if od else None,
        "overall_ci_excludes_zero": f"{opos}/{len(vals)}",
        "cold_delta_mean": float(np.mean(cd)) if cd else None,
        "cold_delta_sd": float(np.std(cd)) if cd else None,
        "cold_ci_excludes_zero": f"{cpos}/{len(vals)}",
        "cold_rank_baseline": float(np.mean([v["cold_mean_rank_baseline"] for v in vals.values()])),
        "cold_rank_topup": float(np.mean([v["cold_mean_rank_topup"] for v in vals.values()])),
    }


def render(result: dict[str, Any], summary: dict[str, Any]) -> str:
    lines = [
        "# A05 冷启动补录 — 8 种子配对对照",
        "",
        "> 基线=现有 V4 盲测 A05（训练<2026-09-01）；处理=训练窗延到<2026-10-20。",
        "> 两者在同一份 2026-11 盲测决策上配对，按 series_id 聚类 bootstrap（500）。",
        "",
        "## 汇总",
        "",
        f"- 种子：{result['seeds']}",
        f"- 整体 ΔTop-3：{summary['overall_delta_mean']:.4f} ± {summary['overall_delta_sd']:.4f}；"
        f"CI 排除 0：{summary['overall_ci_excludes_zero']}",
        f"- 冷启动英雄 ΔTop-3：{summary['cold_delta_mean']:.4f} ± {summary['cold_delta_sd']:.4f}；"
        f"CI 排除 0：{summary['cold_ci_excludes_zero']}",
        f"- 冷启动英雄平均排名：{summary['cold_rank_baseline']:.1f} → {summary['cold_rank_topup']:.1f}",
        "",
        "| seed | n_cold | 整体 Δ [CI] | 冷英雄 Δ [CI] | 冷英雄排名 基线→补录 |",
        "| ---: | ---: | --- | --- | --- |",
    ]
    for seed, v in result["per_seed"].items():
        ctext = (
            f"{v['cold_delta']:+.3f} [{v['cold_ci'][0]:+.3f},{v['cold_ci'][1]:+.3f}]"
            if v["cold_ci"] else "—"
        )
        lines.append(
            f"| {seed} | {v['n_cold']} | "
            f"{v['overall_delta']:+.3f} [{v['overall_ci'][0]:+.3f},{v['overall_ci'][1]:+.3f}] | "
            f"{ctext} | {v['cold_mean_rank_baseline']:.1f}→{v['cold_mean_rank_topup']:.1f} |"
        )
    return "\n".join(lines) + "\n"
