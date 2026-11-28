"""Summarize BC Agent rework-filter experiments into a Markdown table."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ORDER = [
    "baseline", "strict_b", "hero_b", "soft_b", "hero_soft_b",
    "global", "global_strict_b", "global_hero_soft",
]
LABELS = {
    "baseline": "原始 games.parquet",
    "strict_b": "严格整局作废（保守档）",
    "hero_b": "英雄级 LEGACY 屏蔽",
    "soft_b": "软降权（按过期英雄比例）",
    "hero_soft_b": "英雄级屏蔽 + 软降权",
    "global": "全局版本切点（2025-09-25）",
    "global_strict_b": "全局切点 + 严格作废",
    "global_hero_soft": "全局切点 + 英雄屏蔽 + 软降权",
}


def main() -> int:
    root = Path("reports/bc_rework")
    rows = []
    for name in ORDER:
        path = root / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        o = r["overall"]
        rows.append(
            {
                "variant": LABELS.get(name, name),
                "train_games": r["split"]["train_games"],
                "train_samples": r["split"]["train_replay"]["samples"],
                "test_games": r["split"]["test_games"],
                "test_samples": r["split"]["test_replay"]["samples"],
                "top1": o["top1"],
                "top3": o["top3"],
                "log_loss": o["log_loss"],
                "mrr": o["mrr"],
                "pick_top1": r["pick"]["top1"],
                "ban_top1": r["ban"]["top1"],
                "best_epoch": r["best_epoch"],
                "verdict": r["verdict"],
            }
        )
    if not rows:
        print("no reports found")
        return 0
    df = pd.DataFrame(rows).set_index("variant")
    base = df.loc[LABELS["baseline"]] if LABELS["baseline"] in df.index else None
    lines = [
        "# 英雄改动数据过滤 — BC Agent 对照实验",
        "",
        "训练脚本 `scripts/train_bc_kpl.py`，2026 年为纯时间留出集，全部实验共享同一英雄空间与超参。",
        "",
        "| 方案 | 训练局 | 训练样本 | 测试样本 | top1 | top3 | log_loss | MRR | pick top1 | ban top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in df.iterrows():
        lines.append(
            f"| {name} | {row.train_games:,} | {row.train_samples:,} | {row.test_samples:,} | "
            f"{row.top1:.4f} | {row.top3:.4f} | {row.log_loss:.4f} | {row.mrr:.4f} | "
            f"{row.pick_top1:.4f} | {row.ban_top1:.4f} |"
        )
    if base is not None:
        lines += ["", "相对基线的变化（正数=改进）：", ""]
        lines.append("| 方案 | Δ top1 | Δ top3 | Δ log_loss | Δ MRR |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for name, row in df.iterrows():
            if name == LABELS["baseline"]:
                continue
            lines.append(
                f"| {name} | {row.top1 - base.top1:+.4f} | {row.top3 - base.top3:+.4f} | "
                f"{base.log_loss - row.log_loss:+.4f} | {row.mrr - base.mrr:+.4f} |"
            )
    lines += [
        "",
        "说明：`log_loss` 越低越好，表中 Δ log_loss 用基线减去实验值，因此正数代表改进。",
        "严格档作废后的训练集只有 923 局（原始数据 1,987 局）；宽泛档因只剩 10 局已按约定跳过。",
        "严格档内部再做英雄屏蔽/软降权是空操作（过滤后已无过期英雄），故不重复训练。",
        "",
    ]
    out = root / "summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)
    print("\n".join(lines[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
