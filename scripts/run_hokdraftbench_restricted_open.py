"""Restricted (T06) and open-problem (T07/T08/T09) instrument self-check.

No new labels are created and no private data are read.  The script:

* registers T06's documented negative-result diagnostics from in-repo reports
  and demonstrates a server-side aggregate-only scoring interface (labels never
  leave the server, no per-label feedback);
* re-states T07/T08/T09 as non-scored open problems with their credibility
  gates, so they cannot be silently promoted to leaderboards.

All numbers trace to the cited relative paths.  Nothing is published.

Usage: python -I scripts/run_hokdraftbench_restricted_open.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "hokdraftbench_restricted_open"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_restricted_open.md"

# Every tuple: (claim, value, source relative path).  Values are copied from
# the cited reports; this script does not re-derive them.
T06_DIAGNOSTICS = [
    ("教练内前后半段英雄池 JS²", 0.1069, "reports/coach_moe_real.md"),
    ("教练间英雄池 JS²", 0.0875, "reports/coach_moe_real.md"),
    ("等样本熵信噪比", 1.0, "reports/coach_moe_real.md"),
    ("全局基线样本外胜负 AUC", 0.5965, "reports/coach_moe_real.md"),
    ("+ 教练固定效应样本外胜负 AUC", 0.5797, "reports/coach_moe_real.md"),
    ("教练蒸馏跨时间相关", 0.236, "reports/coach_moe_real.md"),
    ("教练 LOTO 正结果折数", 0, "reports/coach_moe_real.md"),
    ("教练 LOTO 折数", 25, "reports/coach_moe_real.md"),
]

OPEN_PROBLEMS = [
    ("T07 阵容价值", "AUC≈0.51–0.61;价值可信度闸门 NO-GO",
     ["reports/outcome_full_metrics.json", "docs/value_credibility_protocol.md",
      "dapan_bp/reports/D1_negative.md"]),
    ("T08 未见组合", "固定全池 recall@5=0,CI [0, 0.33];时间留出一崩到底",
     ["docs/invention_pilot.md", "docs/peak_combo_value.md"]),
    ("T09 资源分配", "β=+0.0064 [−0.0063,+0.0186];可排除 ≥1.86pp/SD 效应",
     ["reports/dev5_resource_value.md", "docs/dev5_resource_value_prereg.md"]),
]


def server_score(labels: Mapping[str, int], predictions: Mapping[str, int]) -> dict[str, Any]:
    """Aggregate-only T06 style scorer; returns no per-label feedback.

    This is a design demonstration with in-memory synthetic identifiers, not a
    real evaluation: no coach identity label is read from disk or published.
    """
    keys = sorted(set(labels) & set(predictions))
    hits = [int(labels[k] == predictions[k]) for k in keys]
    correct = sum(hits)
    return {
        "n": len(keys),
        "balanced_accuracy_proxy": float(correct / len(keys)) if keys else float("nan"),
        "per_label_feedback": None,  # protocol §7.3: never returned
        "label_source": "server-memory only (synthetic demo)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "restricted_open.json"
    if not args.report_only:
        demo = server_score(
            {f"d{i}": i % 3 for i in range(60)},
            {f"d{i}": (i + 1) % 3 for i in range(60)},
        )
        payload = {
            "t06_diagnostics": [
                {"claim": c, "value": v, "source": s} for c, v, s in T06_DIAGNOSTICS
            ],
            "t06_server_demo": demo,
            "open_problems": [
                {"task": t, "finding": f, "sources": s} for t, f, s in OPEN_PROBLEMS
            ],
            "status": "non-scored restricted/open instrument check; no dataset release",
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))

    lines = [
        "# HoKDraftBench v0 — Restricted / Open Instrument Check (internal)",
        "# HoKDraftBench v0 — 受限层与开放问题仪器自检(内部)",
        "",
        "> 状态 / Status: **非计分**。T06 标签只在评估服务器内可见;T07/T08/T09 维持非计分开放问题。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## T06 教练风格识别(受限)",
        "",
        "| 诊断量 | 值 | 来源(仓库相对路径) |",
        "|---|---:|---|",
    ]
    for item in payload["t06_diagnostics"]:
        lines.append(f"| {item['claim']} | {item['value']} | `{item['source']}` |")
    demo = payload["t06_server_demo"]
    lines += [
        "",
        f"服务器接口演示:{demo['n']} 决策,聚合准确率 {demo['balanced_accuracy_proxy']:.4f},",
        f"per-label feedback = {demo['per_label_feedback']},标签来源 = `{demo['label_source']}`。",
        "",
        "**表述上限**:公开 BP 行为中没有稳定教练指纹;不得表述为“教练风格可提升胜率”。",
        "标签来自外部人工整理(`coach_tenures.csv`,confidence=medium),不下发公开包。",
        "",
        "## T07/T08/T09 开放问题(非计分)",
        "",
        "| 任务 | 结论 | 证据(仓库相对路径) |",
        "|---|---|---|",
    ]
    for item in payload["open_problems"]:
        srcs = ", ".join(f"`{s}`" for s in item["sources"])
        lines.append(f"| {item['task']} | {item['finding']} | {srcs} |")
    lines += [
        "",
        "## 升级条件 / Promotion gate",
        "",
        "- 三个开放问题只有在出现**独立可信标签**并通过新预注册后才允许升级为计分任务;",
        "  当前证据均为负结果或 NO-GO,不因换口径重启。",
        "- T06 若未来开放服务端提交,必须保持:容器提交、隐藏标签、只返回聚合指标与 CI、查询日志。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
