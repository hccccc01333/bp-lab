"""Merge per-seed archives across directories and quantify A05 stability.

The formal runner writes one ``multi_seed_summary.json`` per experiment per
out-dir.  When a follow-up run adds new seeds in a *fresh* out-dir, this module
merges the ``per_seed`` entries (deduplicated by seed) and reports the combined
statistics.  It never refits or invents numbers: everything comes from archived
``ci_vs_a01`` / ``delta_vs_a01`` produced by the paired cluster bootstrap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

A01_ID = "BP-A-REC-001"
A05_ID = "BP-A-REC-005"


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def merge_per_seed(
    root: Path,
    dirs: Iterable[str],
    *,
    experiment_id: str = A05_ID,
) -> dict[int, dict[str, Any]]:
    """Return seed -> per-seed record, later directories winning on duplicates."""
    merged: dict[int, dict[str, Any]] = {}
    for rel in dirs:
        data = _load(Path(root) / rel / experiment_id / "multi_seed_summary.json")
        if not data:
            continue
        for rec in data.get("per_seed", []):
            try:
                seed = int(rec["seed"])
            except (KeyError, TypeError, ValueError):
                continue
            merged[seed] = dict(rec)
    return merged


def _stat(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    import numpy as np

    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=0)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def analyze(
    root: Path,
    dirs: Iterable[str],
    *,
    baseline_seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Combine A05 per-seed records and report stability of its A01 advantage."""
    dirs = list(dirs)
    merged = merge_per_seed(root, dirs)
    ready = {s: r for s, r in merged.items() if r.get("status") == "ok"}
    top3 = _stat([float(r["top3"]) for r in ready.values() if r.get("top3") is not None])
    deltas = _stat(
        [float(r["delta_vs_a01"]) for r in ready.values() if r.get("delta_vs_a01") is not None]
    )
    positive_ci = [
        s for s, r in ready.items()
        if r.get("ci_excludes_zero") and (r.get("delta_vs_a01") or 0) > 0
    ]
    baseline = {s: r for s, r in ready.items() if s in baseline_seeds}
    baseline_ci = [
        s for s, r in baseline.items()
        if r.get("ci_excludes_zero") and (r.get("delta_vs_a01") or 0) > 0
    ]
    return {
        "dirs": dirs,
        "seeds": sorted(ready),
        "n_seeds": len(ready),
        "top3": top3,
        "delta_vs_a01": deltas,
        "seeds_positive_ci_excludes_zero": sorted(positive_ci),
        "all_seeds_positive_ci": bool(ready) and len(positive_ci) == len(ready),
        "baseline_seeds": list(baseline_seeds),
        "baseline_positive_ci_seeds": sorted(baseline_ci),
        "per_seed": {str(s): ready[s] for s in sorted(ready)},
    }


def render(result: dict[str, Any], *, origin: str) -> str:
    top = result["top3"]
    delta = result["delta_vs_a01"]
    fmt = lambda v: "—" if v is None else f"{v:.4f}"
    lines = [
        f"## A05 / {origin} — 合并 {result['n_seeds']} 个种子",
        "",
        f"- 种子：{result['seeds']}",
        f"- Top-3：均值 {fmt(top['mean'])} ± {fmt(top['sd'])} "
        f"[{fmt(top['min'])}, {fmt(top['max'])}]",
        f"- Δ vs A01：均值 {fmt(delta['mean'])} ± {fmt(delta['sd'])} "
        f"[{fmt(delta['min'])}, {fmt(delta['max'])}]",
        f"- CI 排除 0 且为正的种子：{result['seeds_positive_ci_excludes_zero']} "
        f"({len(result['seeds_positive_ci_excludes_zero'])}/{result['n_seeds']})",
        "",
        "| seed | top3 | Δ vs A01 | CI vs A01 | CI 排除 0 |",
        "| ---: | ---: | ---: | --- | :---: |",
    ]
    for seed_str, rec in result["per_seed"].items():
        ci = rec.get("ci_vs_a01")
        ci_text = (
            f"[{float(ci[0]):.4f}, {float(ci[1]):.4f}]"
            if isinstance(ci, (list, tuple)) and len(ci) == 2
            else "—"
        )
        lines.append(
            f"| {seed_str} | {fmt(rec.get('top3'))} | "
            f"{fmt(rec.get('delta_vs_a01'))} | {ci_text} | "
            f"{'是' if rec.get('ci_excludes_zero') else '否'} |"
        )
    return "\n".join(lines) + "\n"
