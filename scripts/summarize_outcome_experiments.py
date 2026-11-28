"""Summarize outcome-model experiments across rework/version variants."""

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
    "soft_b": "软降权",
    "hero_soft_b": "英雄级屏蔽 + 软降权",
    "global": "全局版本切点（2025-09-25）",
    "global_strict_b": "全局切点 + 严格作废",
    "global_hero_soft": "全局切点 + 英雄屏蔽 + 软降权",
}


def main() -> int:
    root = Path("reports/outcome_rework")
    rows = []
    for name in ORDER:
        path = root / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        test = [m for m in r["metrics"] if m["name"] == "ensemble" and m["split"] == "test"]
        calib = [m for m in r["metrics"] if m["name"] == "ensemble" and m["split"] == "calib"]
        if not test:
            continue
        t, c = test[0], calib[0]
        rows.append(
            {
                "variant": LABELS.get(name, name),
                "train_games": r["split"]["train"][2],
                "test_n": t["n"],
                "test_log_loss": t["log_loss"],
                "test_brier": t["brier"],
                "test_auc": t["auc"],
                "test_acc": t["accuracy"],
                "test_ece": t["ece_10"],
                "calib_log_loss": c["log_loss"],
            }
        )
    if not rows:
        print("no outcome reports found")
        return 0
    df = pd.DataFrame(rows).set_index("variant")
    base = df.loc[LABELS["baseline"]] if LABELS["baseline"] in df.index else None
    lines = [
        "# 英雄改动/版本数据清洗 — 胜率模型（outcome）对照实验",
        "",
        "训练脚本 `scripts/train_outcome.py`，测试集为 2026-04-25 之后的比赛，全部实验同一特征规格与超参。",
        "指标取集成模型的 test split；log_loss / Brier / ECE 越低越好，AUC / accuracy 越高越好。",
        "",
        "| 方案 | 训练局 | test log_loss | Brier | AUC | accuracy | ECE | calib log_loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in df.iterrows():
        lines.append(
            f"| {name} | {row.train_games:,} | {row.test_log_loss:.4f} | {row.test_brier:.4f} | "
            f"{row.test_auc:.4f} | {row.test_acc:.4f} | {row.test_ece:.4f} | {row.calib_log_loss:.4f} |"
        )
    if base is not None:
        lines += ["", "相对基线的变化（正数=改进）：", ""]
        lines.append("| 方案 | Δ log_loss | Δ Brier | Δ AUC | Δ accuracy |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for name, row in df.iterrows():
            if name == LABELS["baseline"]:
                continue
            lines.append(
                f"| {name} | {base.test_log_loss - row.test_log_loss:+.4f} | "
                f"{base.test_brier - row.test_brier:+.4f} | {row.test_auc - base.test_auc:+.4f} | "
                f"{row.test_acc - base.test_acc:+.4f} |"
            )
    lines.append("")
    out = root / "summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
