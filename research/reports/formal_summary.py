"""Aggregate the V3 formal-study archives into one evidence-only report.

This module never invents numbers: it reads ``multi_seed_summary.json`` written
by the formal runner and marks missing/incomplete cells as ``—``.  Seed-mean CI
bounds are descriptive (the runner records the caveat); every seed's own paired
cluster-bootstrap CI is shown separately.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ORIGIN_DIRS: dict[str, str] = {
    "R1": "reports/research_lab_v3_r1",
    "R2": "reports/research_lab_v3_r2",
    "R3": "reports/research_lab_v3_r3",
    "FINAL": "reports/research_lab_v3_final",
    "BLIND": "reports/research_lab_v3_blind",
}
#: V4 archive layout (same protocol, meta_rate_mode=asof_full).
ORIGIN_DIRS_V4: dict[str, str] = {
    "R1": "reports/research_lab_v4_r1",
    "R2": "reports/research_lab_v4_r2",
    "R3": "reports/research_lab_v4_r3",
    "FINAL": "reports/research_lab_v4_final",
    "BLIND": "reports/research_lab_v4_blind",
}
EXPERIMENT_IDS: dict[str, str] = {
    "A01": "BP-A-REC-001",
    "A02": "BP-A-REC-002",
    "A03": "BP-A-REC-003",
    "A04": "BP-A-REC-004",
    "A05": "BP-A-REC-005",
}
NAMES: dict[str, str] = {
    "A01": "Frequency / Markov",
    "A02": "LightGBM Ranking",
    "A03": "Hero Embedding + Linear",
    "A04": "Two-Tower",
    "A05": "Transformer",
}


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _read(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def load_cell(
    root: Path,
    origin: str,
    key: str,
    origin_dirs: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Return the multi-seed summary only when all planned seeds are archived."""
    dirs = origin_dirs or ORIGIN_DIRS
    path = root / dirs[origin] / EXPERIMENT_IDS[key] / "multi_seed_summary.json"
    data = _read(path)
    if not data:
        return None
    planned = data.get("seeds_planned") or data.get("seeds") or []
    have = {int(s.get("seed", -1)) for s in data.get("per_seed", [])}
    if not planned or not have.issuperset({int(s) for s in planned}):
        return None
    return data


def a02_stability(cells: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """Pre-registered decision rule; never upgrades a partial result."""
    reasons: list[str] = []
    final = cells.get(("FINAL", "A02"))
    if not final:
        return {"status": "insufficient_evidence", "reason": "FINAL A02 incomplete"}
    per_seed = final.get("per_seed", [])
    good = [
        s for s in per_seed
        if s.get("ci_excludes_zero") and float(s.get("delta_vs_a01") or 0) > 0
    ]
    if len(good) < len(per_seed) or not per_seed:
        reasons.append(f"FINAL: {len(good)}/{len(per_seed)} seeds have positive CI excluding 0")
    for origin in ("R1", "R2", "R3", "BLIND"):
        cell = cells.get((origin, "A02"))
        delta = (cell or {}).get("paired_vs_a01", {}).get("delta", {}).get("mean")
        if delta is None:
            reasons.append(f"{origin}: incomplete")
        elif float(delta) <= 0:
            reasons.append(f"{origin}: mean delta {delta:+.4f} not positive")
    status = "supports_improvement" if not reasons else "insufficient_evidence"
    return {"status": status, "reasons": reasons}


def build_summary(
    root: Path = Path("."),
    origin_dirs: dict[str, str] | None = None,
) -> dict[str, Any]:
    root = Path(root)
    dirs = origin_dirs or ORIGIN_DIRS
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for origin in dirs:
        for key in EXPERIMENT_IDS:
            cell = load_cell(root, origin, key, dirs)
            if cell is not None:
                cells[(origin, key)] = cell
    return {
        "origins": list(dirs),
        "methods": list(EXPERIMENT_IDS),
        "cells": cells,
        "a02_stability": a02_stability(cells),
    }


def render(summary: dict[str, Any], *, title: str = "V3") -> str:
    lines = [
        f"# Research Lab {title} — 正式实验结果",
        "",
        "> 仅汇总已完整归档的逐种子结果；缺失单元格写 `—`。"
        " Top-3 为主指标；`Δ` 为相对同起点 A01 的配对差值。"
        " CI 为逐种子系列聚类 bootstrap；跨种子均值只是描述量。",
        "",
        "| origin | 模型 | Top-3 均值±sd | Δ vs A01 | 正且 CI 不含 0 的种子 | 判定 |",
        "| --- | --- | ---: | ---: | :---: | --- |",
    ]
    for origin in summary["origins"]:
        for key in summary["methods"]:
            cell = summary["cells"].get((origin, key))
            if not cell:
                lines.append(f"| {origin} | {key} {NAMES[key]} | — | — | — | 未完成 |")
                continue
            top = cell.get("values", {}).get("top3", {})
            delta = cell.get("paired_vs_a01", {}).get("delta", {})
            per_seed = cell.get("per_seed", [])
            good = sum(
                1 for s in per_seed
                if s.get("ci_excludes_zero") and float(s.get("delta_vs_a01") or 0) > 0
            )
            verdicts = ", ".join(
                f"{k}:{v}" for k, v in (cell.get("verdict_counts") or {}).items()
            ) or "—"
            lines.append(
                f"| {origin} | {key} {NAMES[key]} | "
                f"{_fmt(top.get('mean'))} ± {_fmt(top.get('sd'))} | "
                f"{_fmt(delta.get('mean'), 4)} | {good}/{len(per_seed)} | {verdicts} |"
            )
    stability = summary["a02_stability"]
    lines += [
        "",
        "## 预注册判定：A02 是否稳定",
        "",
        f"- 结论：**{stability['status']}**",
    ]
    lines.extend(f"- {reason}" for reason in stability.get("reasons", []))
    lines += [
        "",
        "- A06：仍为 `pending_reproduction`（缺 prematch 归档、阵容映射、checkpoint "
        "训练有效性证明），排行榜写 `—`。",
        "- 英雄级语料 8 变体使用 A01 carrier，只能互相比较，不可与 A02 等算法混排。",
    ]
    return "\n".join(lines) + "\n"


def write_summary(
    root: Path = Path("."),
    *,
    origin_dirs: dict[str, str] | None = None,
    md_name: str = "research_lab_v3_summary.md",
    json_name: str = "research_lab_v3_summary.json",
) -> tuple[dict[str, Any], Path, Path]:
    root = Path(root)
    summary = build_summary(root, origin_dirs)
    out_md = root / "reports" / md_name
    out_json = root / "reports" / json_name
    out_md.parent.mkdir(parents=True, exist_ok=True)
    title = "V4" if "v4" in md_name.lower() else "V3"
    out_md.write_text(render(summary, title=title), encoding="utf-8")
    serialisable = dict(summary)
    serialisable["cells"] = {
        f"{origin}/{key}": cell for (origin, key), cell in summary["cells"].items()
    }
    out_json.write_text(
        json.dumps(serialisable, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary, out_md, out_json
