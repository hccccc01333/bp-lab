"""Per-decision replay diagnostics from archived blind-test predictions.

No new data and no refitting: every decision in ``predictions.parquet`` already
carries the coach label (``expert_index``), the model ranking and probabilities.
BP order is fixed by the red/blue template, so a single row per decision is
sufficient to reconstruct the full replay — no step-by-step decision log is
needed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


_DECISION_RE = re.compile(
    r"^(?P<match>.+)-g(?P<game>\d+)-s(?P<step>\d+)-(?P<side>blue|red)-(?P<phase>ban|pick)$"
)


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    parsed = df["decision_id"].astype(str).str.extract(_DECISION_RE)
    # Avoid clashing with the archive's own 'phase' column; keep every parsed
    # field under a distinct name so the original provenance stays intact.
    parsed = parsed.rename(
        columns={"match": "match_id_parsed", "game": "game", "step": "step",
                 "side": "side", "phase": "phase_parsed"}
    )
    df = pd.concat([df, parsed], axis=1)
    df["phase"] = df["phase_parsed"]
    df["step"] = pd.to_numeric(df["step"], errors="coerce").astype("Int64")
    df["game"] = pd.to_numeric(df["game"], errors="coerce").astype("Int64")
    # ranking is 1-based ordinal aligned to candidate_ids; expert_index is the
    # hero action index, so recover the rank of the expert via candidate_ids.
    # ``expert_index`` is an index into the action space, whose hero IDs are
    # ``sorted(heroes.parquet.hero_id)``.  ``candidate_ids`` are the hero IDs in
    # descending-score order, so the expert's rank is its position + 1.
    from kplbp.paths import HEROES_PARQUET

    hero_ids = sorted(int(h) for h in pd.read_parquet(HEROES_PARQUET)["hero_id"])
    ranks = []
    for cids, exp in zip(df["candidate_ids"], df["expert_index"]):
        cids = [int(c) for c in cids]
        try:
            expert_hero = hero_ids[int(exp)]
        except (IndexError, ValueError, TypeError):
            ranks.append(np.nan)
            continue
        ranks.append(cids.index(expert_hero) + 1 if expert_hero in cids else np.nan)
    df["expert_rank"] = ranks
    df["hit1"] = df["expert_rank"] == 1
    df["hit3"] = df["expert_rank"] <= 3
    return df


def _agg(df: pd.DataFrame, by: str) -> dict[str, Any]:
    if df.empty:
        return {}
    g = df.groupby(by, dropna=False)
    out = g.agg(n=("hit1", "size"), top1=("hit1", "mean"), top3=("hit3", "mean"))
    return {
        str(k): {"n": int(v["n"]), "top1": float(v["top1"]), "top3": float(v["top3"])}
        for k, v in out.iterrows()
    }


def analyze(df: pd.DataFrame) -> dict[str, Any]:
    overall = {
        "n": int(len(df)),
        "top1": float(df["hit1"].mean()),
        "top3": float(df["hit3"].mean()),
    }
    return {
        "overall": overall,
        "by_phase": _agg(df, "phase"),
        "by_side": _agg(df, "side"),
        "by_phase_side": _agg(df.assign(phase_side=df["phase"] + "_" + df["side"]), "phase_side"),
        "by_step": _agg(df, "step"),
        "by_game": _agg(df, "game"),
        "by_match": _agg(df, "match_id_parsed"),
    }


def _hero_name_map() -> dict[int, str]:
    from kplbp.paths import HEROES_PARQUET

    heroes = pd.read_parquet(HEROES_PARQUET)
    return {
        int(h): str(n)
        for h, n in zip(heroes["hero_id"], heroes["hero_name"])
    }


def deep_dive(df: pd.DataFrame) -> dict[str, Any]:
    """Worst misses: which heroes the coach took that A05 ranked low.

    Returns per-group worst decisions (expert hero, A05 top-3 with scores) and
    an aggregate of "expert hero most often ignored" (high mean expert rank).
    """
    names = _hero_name_map()

    def hero_label(hid: int) -> str:
        return f"{names.get(int(hid), '?')}({int(hid)})"

    hero_ids = sorted(names)
    rows = []
    for rec in df.itertuples(index=False):
        expert_hero = hero_ids[int(rec.expert_index)] if 0 <= int(rec.expert_index) < len(hero_ids) else -1
        cids = [int(c) for c in rec.candidate_ids]
        scores = [float(s) for s in rec.scores]
        top3 = list(zip(cids[:3], scores[:3]))
        rows.append(
            {
                "decision_id": str(rec.decision_id),
                "step": int(rec.step) if pd.notna(rec.step) else -1,
                "side": str(rec.side),
                "phase": str(rec.phase),
                "expert_hero": expert_hero,
                "expert_name": hero_label(expert_hero),
                "expert_rank": rec.expert_rank,
                "a05_top3": ", ".join(f"{hero_label(h)}:{s:.2f}" for h, s in top3),
                "a05_top1": hero_label(cids[0]) if cids else "?",
            }
        )
    r = pd.DataFrame(rows)

    # Worst individual misses: expert outside top-3, ranked lowest.
    worst = (
        r[r["expert_rank"] > 3]
        .sort_values("expert_rank", ascending=False)
        .head(20)
        .to_dict("records")
    )
    # Aggregate: heroes the coach repeatedly took that A05 ranked low.
    by_hero = (
        r.groupby("expert_name")["expert_rank"]
        .agg(n="size", mean_rank="mean", worst="max")
        .reset_index()
    )
    by_hero = by_hero[by_hero["n"] >= 2].sort_values("mean_rank", ascending=False)
    ignored = by_hero.head(15).to_dict("records")

    # Focus groups.
    blue_ban = r[(r["side"] == "blue") & (r["phase"] == "ban")]
    mid_ban = r[(r["step"] >= 10) & (r["step"] <= 15) & (r["phase"] == "ban")]
    focus = {
        "blue_ban": {
            "n": int(len(blue_ban)),
            "top3": float((blue_ban["expert_rank"] <= 3).mean()) if len(blue_ban) else 0.0,
            "worst": blue_ban.sort_values("expert_rank", ascending=False).head(10).to_dict("records"),
        },
        "second_ban_phase_s10_s15": {
            "n": int(len(mid_ban)),
            "top3": float((mid_ban["expert_rank"] <= 3).mean()) if len(mid_ban) else 0.0,
            "worst": mid_ban.sort_values("expert_rank", ascending=False).head(10).to_dict("records"),
        },
    }
    return {"worst_misses": worst, "most_ignored_expert_heroes": ignored, "focus": focus}


def render_deep_dive(result: dict[str, Any], *, model: str = "A05") -> str:
    lines = [
        f"# {model} 回放下钻：教练选了但模型低估的英雄",
        "",
        "> 同一份 880 行盲测预测，无新数据。expert_rank = 教练选择在该模型排序中的位置（1 最佳）。",
        "",
        "## 最被低估的教练选择（按英雄聚合，n≥2）",
        "",
        "| 教练英雄 | 次数 | 平均排名 | 最差排名 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in result["most_ignored_expert_heroes"]:
        lines.append(
            f"| {row['expert_name']} | {int(row['n'])} | {row['mean_rank']:.1f} | {int(row['worst'])} |"
        )
    lines += ["", "## 最差单次失手（全局 Top-20）", "", "| step/side/phase | 教练英雄 | 排名 | A05 Top-3 |", "| --- | --- | ---: | --- |"]
    for row in result["worst_misses"]:
        lines.append(
            f"| s{row['step']} {row['side']} {row['phase']} | {row['expert_name']} | "
            f"{int(row['expert_rank'])} | {row['a05_top3']} |"
        )
    for key, title in (
        ("blue_ban", "蓝方 ban 最差 10 例"),
        ("second_ban_phase_s10_s15", "第二轮 ban（s10–s15）最差 10 例"),
    ):
        block = result["focus"][key]
        lines += ["", f"## {title}", "", f"Top-3={block['top3']:.3f}，n={block['n']}", "", "| step/side/phase | 教练英雄 | 排名 | A05 Top-3 |", "| --- | --- | ---: | --- |"]
        for row in block["worst"]:
            lines.append(
                f"| s{row['step']} {row['side']} {row['phase']} | {row['expert_name']} | "
                f"{int(row['expert_rank'])} | {row['a05_top3']} |"
            )
    return "\n".join(lines) + "\n"


def render(result: dict[str, Any], *, model: str = "A05") -> str:
    def fmt_block(title: str, block: dict[str, Any]) -> list[str]:
        lines = [f"### {title}", "", "| 分组 | n | Top-1 | Top-3 |", "| --- | ---: | ---: | ---: |"]
        for k, v in block.items():
            lines.append(f"| {k} | {v['n']} | {v['top1']:.3f} | {v['top3']:.3f} |")
        return lines + [""]

    o = result["overall"]
    lines = [
        f"# {model} 逐决策回放诊断（2026-11 盲测）",
        "",
        f"- 决策数：{o['n']}",
        f"- 整体 Top-1：{o['top1']:.4f}，Top-3：{o['top3']:.4f}",
        "",
        "> BP 顺序由红蓝方模板固定；每条决策行已含教练 label 与模型排序，逐决策拆解无需新的决策日志。",
        "",
    ]
    lines += fmt_block("按阶段 × 方", result["by_phase_side"])
    lines += fmt_block("按 step", result["by_step"])
    lines += fmt_block("按局次", result["by_game"])
    lines += fmt_block("按系列赛", result["by_match"])
    return "\n".join(lines) + "\n"
