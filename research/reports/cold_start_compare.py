"""Compare baseline vs cold-start top-up predictions on the same blind decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kplbp.paths import HEROES_PARQUET

from .replay_diagnostics import load

COLD_HERO_IDS = (138, 547, 549, 545)
CONTROL_HERO_IDS = (112, 523)


def _expert_hero(df: pd.DataFrame, hid: int) -> pd.Series:
    heroes = sorted(int(h) for h in pd.read_parquet(HEROES_PARQUET)["hero_id"])
    return df["expert_index"].apply(lambda idx: heroes[int(idx)] if 0 <= int(idx) < len(heroes) else -1)


def compare(
    baseline_path: str | Path,
    topup_path: str | Path,
    *,
    cold_ids: tuple[int, ...] = COLD_HERO_IDS,
    control_ids: tuple[int, ...] = CONTROL_HERO_IDS,
) -> dict[str, Any]:
    base = load(baseline_path)
    top = load(topup_path)
    if not base["decision_id"].equals(top["decision_id"]):
        raise ValueError("baseline and top-up decisions differ; not comparable")
    base_expert = _expert_hero(base, 0)
    # identify each decision's actual expert hero id (for filtering)
    heroes = sorted(int(h) for h in pd.read_parquet(HEROES_PARQUET)["hero_id"])
    base["expert_hero_id"] = base["expert_index"].apply(lambda idx: heroes[int(idx)])
    top["expert_hero_id"] = top["expert_index"].apply(lambda idx: heroes[int(idx)])

    def block(ids: tuple[int, ...]) -> dict[str, Any]:
        mask = base["expert_hero_id"].isin(ids)
        b = base[mask]
        t = top[mask]
        if b.empty:
            return {"n": 0}
        return {
            "n": int(len(b)),
            "baseline_top3": float((b["expert_rank"] <= 3).mean()),
            "topup_top3": float((t["expert_rank"] <= 3).mean()),
            "baseline_mean_rank": float(b["expert_rank"].mean()),
            "topup_mean_rank": float(t["expert_rank"].mean()),
            "baseline_top1": float((b["expert_rank"] == 1).mean()),
            "topup_top1": float((t["expert_rank"] == 1).mean()),
        }

    overall_b = (base["expert_rank"] <= 3).mean()
    overall_t = (top["expert_rank"] <= 3).mean()
    return {
        "overall": {
            "n": int(len(base)),
            "baseline_top3": float(overall_b),
            "topup_top3": float(overall_t),
            "delta": float(overall_t - overall_b),
        },
        "cold_heroes": block(cold_ids),
        "control_heroes": block(control_ids),
        "per_hero": {str(h): block((h,)) for h in cold_ids + control_ids},
    }


def render(result: dict[str, Any]) -> str:
    def fmt(b: dict[str, Any], label: str) -> str:
        if not b or b.get("n", 0) == 0:
            return f"| {label} | 0 | — | — | — | — |"
        d3 = b["topup_top3"] - b["baseline_top3"]
        if "baseline_mean_rank" in b:
            rank = f"{b['baseline_mean_rank']:.1f} → {b['topup_mean_rank']:.1f}"
            top1 = f"{b['baseline_top1']:.3f} → {b['topup_top1']:.3f}"
        else:
            rank, top1 = "—", "—"
        return (
            f"| {label} | {b['n']} | {b['baseline_top3']:.3f} → {b['topup_top3']:.3f} | "
            f"{d3:+.3f} | {rank} | {top1} |"
        )

    lines = [
        "# A05 冷启动补录对照实验",
        "",
        "> 处理组仅把训练窗口从 `<2026-09-01` 延到 `<2026-10-20`（纳入新英雄首次登场样本），",
        "> val 顺延、test 仍是同一份 2026-11 盲测（880 决策）。无 11 月数据进入训练。",
        "",
        "| 分组 | n | Top-3 (基线→补录) | ΔTop-3 | 平均排名 (基线→补录) | Top-1 (基线→补录) |",
        "| --- | ---: | --- | ---: | --- | --- |",
        fmt(result["overall"], "全部决策"),
        fmt(result["cold_heroes"], "冷启动新英雄"),
        fmt(result["control_heroes"], "对照老英雄"),
    ]
    for hid, b in result["per_hero"].items():
        lines.append(fmt(b, f"英雄 {hid}"))
    lines += [
        "",
        "## 解读",
        "",
        "- 冷启动英雄若在补录后平均排名大幅下降、Top-3 上升，说明性能缺口来自**训练样本缺失**而非模型能力；数据补录可修复。",
        "- 对照老英雄应基本不变（它们本就在训练语料里），作为实验的负对照。",
        "- 整体提升幅度受新英雄在 880 决策中的占比限制；不要只看整体数字。",
    ]
    return "\n".join(lines) + "\n"
