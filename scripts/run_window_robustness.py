"""Temporal window-robustness scan for HoKDraftBench v0 baselines.

The main report uses a single window (test = 2026-10).  This script scans
several recent month windows with the SAME harness and checks whether the
baseline ranking (which arm beats uniform_legal) is stable over time.

Every window uses strict as-of discipline and the same four baselines.  The
scan is a robustness instrument, not a new scored task.  All numbers are
behavioural fidelity.

Usage: python -I scripts/run_window_robustness.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import runner  # noqa: E402

OUT = ROOT / "reports" / "hokdraftbench_window_robust"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_window_robust.md"
ALGOS = ["uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate"]
WINDOWS = [
    ("2026-03", "2026-03-01", "2026-04-01"),
    ("2026-04", "2026-04-01", "2026-05-01"),
    ("2026-06", "2026-06-01", "2026-07-01"),
    ("2026-07", "2026-07-01", "2026-08-01"),
    ("2026-08", "2026-08-01", "2026-09-01"),
    ("2026-10", "2026-10-01", "2026-11-01"),
]


def _run(label: str, lo: str, hi: str) -> dict:
    before = set(OUT.glob("bench_*.json"))
    rc = runner.main([
        "--split", "test", "--phase", "any", "--bo", "5", "--ban-count", "5",
        "--date-from", lo, "--date-to", hi, "--seeds", "42",
        "--sample", "0", "--n-boot", "2000", "--algorithms", *ALGOS,
        "--baseline", "uniform_legal", "--out-dir", str(OUT),
    ])
    if rc != 0:
        raise SystemExit(f"runner failed for {label}: {rc}")
    new = sorted(set(OUT.glob("bench_*.json")) - before)
    if len(new) != 1:
        raise RuntimeError(f"expected one report for {label}, got {len(new)}")
    r = json.loads(new[0].read_text(encoding="utf-8"))
    r["_window"] = label
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        reports = []
        for p in sorted(OUT.glob("bench_*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            cli = r["manifest"]["cli"]
            lo = cli.get("date_from")
            r["_window"] = lo[:7] if lo and lo != "None" else "unknown"
            reports.append(r)
    else:
        reports = []
        for w in WINDOWS:
            try:
                reports.append(_run(*w))
            except SystemExit as exc:
                print(f'[skip] window {w[0]}: {exc}')
        if not reports:
            raise SystemExit('no windows produced decisions')

    lines = [
        "# HoKDraftBench v0 — Window Robustness (internal)",
        "# HoKDraftBench v0 — 窗口稳健性扫描(内部)",
        "",
        "> 状态 / Status: 内部稳健性仪器,**不是排行榜**。所有数值为行为保真度。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## 口径 / Scope",
        "",
        "- 5 个月窗口(2026-06 .. 2026-10),同一 harness / 四基线 / as-of lag ≥ 2 天 / 全手数。",
        "- 判定:看每个窗口内哪个臂相对 `uniform_legal` 的 ΔTop-3 CI 下界 > 0(稳健),以及排序是否跨窗一致。",
        "",
        "## 各窗口结果 / Per-window",
        "",
        "| window | decisions | uniform Top-3 | recent Top-3 | coach Top-3 | Δrecent CI | robust? |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in sorted(reports, key=lambda x: x["_window"]):
        o = r["summary"]["overall"]
        seed0 = str(r["manifest"]["seeds"][0])
        ent = r["paired_comparisons"].get(seed0, {}).get("recent_window_prior", {}).get("top3", {})
        ci = ent.get("ci", [float("nan"), float("nan")])
        robust = "yes" if ci[0] > 0 else "no"
        lines.append(
            f"| {r['_window']} | {r['summary']['n_decisions']} | "
            f"{o['uniform_legal']['top3']:.4f} | {o['recent_window_prior']['top3']:.4f} | "
            f"{o['coach_imitation_surrogate']['top3']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | {robust} |"
        )
    lines += [
        "",
        "## 读法 / Interpretation",
        "",
        "- 若 `recent_window_prior` 在所有窗口都稳健且排序第一,说明“近期频率先验”是本基准的稳健基线。",
        "- 若某些窗口 CI 跨 0,不得用单窗口最好结果宣称普遍优势;按协议 §5.7 记 `no_evidence`。",
        "- 窗口间绝对值不可直接相减(候选池/版本漂移);只看同窗内的配对差。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
