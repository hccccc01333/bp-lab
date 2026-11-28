"""Summarise hero counters and synergies from Tianyuan Zhiyi pair statistics.

Outputs
-------
reports/counter_synergy_report.md
    Per-lane top counters / threats and strongest same-team combinations.
data/processed/tyzy_counter_pairs.parquet
    Flat table of all hero-vs-hero win rates with minimum sample filtering.

Usage
-----
    python scripts/analyze_counters.py --min-samples 300 --top 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from kplbp.paths import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

PAIR_STATS = PROCESSED_DIR / "tyzy_pair_stats.parquet"
OUT_PAIRS = PROCESSED_DIR / "tyzy_counter_pairs.parquet"
OUT_REPORT = REPORTS_DIR / "counter_synergy_report.md"
POS_NAMES = {0: "对抗路", 1: "中路", 2: "发育路", 3: "打野", 4: "游走"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-samples", type=int, default=300)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()

    stats = pd.read_parquet(PAIR_STATS)
    stats = stats[stats["other_hero_id"].notna()].copy()
    stats["other_hero_id"] = stats["other_hero_id"].astype(int)
    stats = stats[stats["n_matches"] >= args.min_samples]

    # Collapse duplicate position queries by keeping the largest-sample row.
    stats = stats.sort_values("n_matches", ascending=False).drop_duplicates(
        ["relation", "hero_id", "other_hero_id"], keep="first"
    )
    out = stats[
        [
            "relation",
            "hero_id",
            "hero_name",
            "position",
            "other_position",
            "other_hero_id",
            "other_hero_name",
            "win_rate",
            "n_matches",
        ]
    ].copy()
    out.to_parquet(OUT_PAIRS, index=False)
    print(f"[counter] wrote {OUT_PAIRS} ({len(out):,} pairs)")

    lines = [
        "# 天元之弈组合胜率 / 克制关系摘要",
        "",
        f"数据源：近期巅峰赛大盘（30 天窗口），最小样本 {args.min_samples}。",
        f"共 {len(out):,} 对英雄组合。胜率均为**焦点英雄所在阵营**的胜率。",
        "",
        "## 各位置最强 / 最弱对位（焦点英雄视角）",
        "",
    ]
    for pos in range(5):
        sub = out[(out["relation"] == "matchup") & (out["position"] == pos)]
        if sub.empty:
            continue
        lines += [f"### {POS_NAMES[pos]}", "", "| 焦点英雄 | 最克制对手 | 胜率 | 场次 | 最惧怕对手 | 胜率 | 场次 |", "|---|---|---:|---:|---|---:|---:|"]
        best = sub.sort_values("win_rate", ascending=False)
        worst = sub.sort_values("win_rate", ascending=True)
        pairs = list(zip(best.head(args.top).itertuples(), worst.head(args.top).itertuples()))
        for b, w in pairs:
            lines.append(
                f"| {b.hero_name} | {b.other_hero_name} | {b.win_rate:.1%} | {b.n_matches:,} "
                f"| {w.other_hero_name} | {w.win_rate:.1%} | {w.n_matches:,} |"
            )
        lines.append("")

    lines += ["## 最强同队组合（按分路）", "", "| 位置组合 | 英雄 A | 英雄 B | 协同胜率 | 场次 |", "|---|---|---|---:|---:|"]
    syn = out[out["relation"] == "synergy"]
    for (pa, pb), g in syn.groupby(["position", "other_position"]):
        if pa == pb:
            continue
        top = g.sort_values("win_rate", ascending=False).head(3)
        for row in top.itertuples():
            lines.append(
                f"| {POS_NAMES[pa]}+{POS_NAMES[pb]} | {row.hero_name} | {row.other_hero_name} "
                f"| {row.win_rate:.1%} | {row.n_matches:,} |"
            )
    lines += [
        "",
        "## 使用说明",
        "",
        "- `matchup`：焦点英雄对阵该位置对手时的阵营胜率（用于 counter 分析）。",
        "- `synergy`：焦点英雄与该位置队友同队时的阵营胜率（用于组合分析）。",
        "- 这些是大盘统计相关性，不等同于职业赛因果结论。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[counter] wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
