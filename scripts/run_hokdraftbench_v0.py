"""Run HoKDraftBench v0 P1 baselines (T01 next-ban, T02 next-pick).

Thin adapter around the existing CPU-only harness in ``src/kplbp/bench``. It
does not publish data or open a leaderboard: it produces auditable internal
baseline runs under ``reports/hokdraftbench_v0/`` and a Markdown summary that
is explicitly scoped to behavioural fidelity.

Usage: python scripts/run_hokdraftbench_v0.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.bench import runner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "hokdraftbench_v0"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_baselines.md"
ALGOS = ["uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate"]
COMMON = [
    "--split", "test",
    "--bo", "5",
    "--ban-count", "5",
    "--seeds", "42", "43",
    "--sample", "400",
    "--n-boot", "5000",
    "--algorithms", *ALGOS,
    "--baseline", "uniform_legal",
    "--out-dir", "reports/hokdraftbench_v0",
]


def _new_json(before: set[Path]) -> Path:
    after = set(OUT.glob("bench_*.json"))
    new = sorted(after - before)
    if len(new) != 1:
        raise RuntimeError(f"expected one new report, got {len(new)}: {new}")
    return new[0]


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _section(report: dict, task_id: str, title: str) -> list[str]:
    manifest = report["manifest"]
    summary = report["summary"]["overall"]
    tasks = manifest["tasks"]
    lines = [
        f"### {task_id} {title}",
        "",
        (f"- 决策数 / decisions: **{tasks['n_decisions']}** "
         f"(series {tasks['n_series']}, leagues {tasks['n_leagues']}); "
         f"seeds {manifest['seeds']}; split `{manifest['cli']['split']}`; "
         f"snapshot lag {manifest['as_of_policy']['snapshot_lag_days']}d"),
        "- 以下数值均为**行为保真度**(与教练动作一致率),不是胜率或决策质量。",
        "",
        "| algorithm | Top-1 | Top-3 | NLL | ECE | surrogate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    alg_meta = {a["name"]: a for a in manifest["algorithms"]}
    for name in ALGOS:
        m = summary[name]
        lines.append(
            f"| `{name}` | {_fmt(m['top1'])} | {_fmt(m['top3'])} | {_fmt(m['nll'])} | "
            f"{_fmt(m['ece'])} | {'yes' if alg_meta[name]['surrogate'] else 'no'} |"
        )
    lines += [
        "",
        "配对聚类 bootstrap vs `uniform_legal`(按 series 聚类,5000 次):",
        "",
        "| algorithm | ΔTop-3 | 95% CI | ΔNLL | 95% CI |",
        "|---|---:|---|---:|---|",
    ]
    for seed, pair in report["paired_comparisons"].items():
        for name, entry in pair.items():
            if not isinstance(entry, dict):  # cluster_source / n_clusters metadata
                continue
            t3, nll = entry["top3"], entry["nll"]
            lines.append(
                f"| `{name}` (seed {seed}) | {_fmt(t3['delta'])} "
                f"[{_fmt(t3['ci'][0])}, {_fmt(t3['ci'][1])}] | "
                f"{_fmt(nll['delta'])} [{_fmt(nll['ci'][0])}, {_fmt(nll['ci'][1])}] |"
            )
    lines += [
        "",
        f"产物 / artifacts: `{Path(manifest['cli']['out_dir']).name}/` "
        f"(report + per-decision CSV + summary CSV)。",
        "",
    ]
    return lines


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict] = {}
    if "--report-only" in sys.argv[1:]:
        for path in sorted(OUT.glob("bench_*.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            task_id = report["manifest"].get("hok_v0_task_id")
            if task_id in ("T01", "T02") and task_id not in reports:
                reports[task_id] = report
        if set(reports) != {"T01", "T02"}:
            raise SystemExit("report-only mode needs one T01 and one T02 run in reports/hokdraftbench_v0")
    else:
        for phase, task_id, title in [
            ("ban", "T01", "Next-Ban Prediction / 下一手 Ban 预测"),
            ("pick", "T02", "Next-Pick Prediction / 下一手 Pick 预测"),
        ]:
            before = set(OUT.glob("bench_*.json"))
            rc = runner.main([*COMMON, "--phase", phase])
            if rc != 0:
                raise SystemExit(f"runner failed for {task_id}: {rc}")
            path = _new_json(before)
            reports[task_id] = json.loads(path.read_text(encoding="utf-8"))

    proto = reports["T01"]["manifest"]["protocol_version"]
    lines = [
        "# HoKDraftBench v0 — P1 Baselines (internal)",
        "# HoKDraftBench v0 — P1 基线结果(内部)",
        "",
        "> 状态 / Status: 内部基线运行,**不是公开排行榜,不代表数据集已发布**。",
        "> Internal baseline run; **not a public leaderboard, no dataset release claimed**.",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; "
        f"harness protocol `{proto}`; 本报告由 `scripts/run_hokdraftbench_v0.py` 生成。",
        "",
        "## 口径 / Scope",
        "",
        "- 任务:T01 下一手 Ban、T02 下一手 Pick;均为 **Public leaderboard track** 的行为保真度任务。",
        "- 数据:`data/processed/games.parquet` + `heroes.parquet`,严格时间留出 `test = 2026-10`,"
        "as-of 快照 lag ≥ 2 天;逐手顺序按 `build_sequence` 模板重建。",
        "- 基线:`uniform_legal` / `meta_prior` / `recent_window_prior` / "
        "`coach_imitation_surrogate`(**非部署 selector**)。",
        "- 判定:配对差按 series 聚类 bootstrap;CI 下界 > 0 才算稳健。"
        "绝对 Top-1/Top-3 只在同一协议内可比。",
        "- 禁止解读:这些数字**不能**写成胜率提升、阵容更强或超越教练。",
        "",
        "## 结果 / Results",
        "",
    ]
    lines += _section(reports["T01"], "T01", "Next-Ban Prediction / 下一手 Ban 预测")
    lines += _section(reports["T02"], "T02", "Next-Pick Prediction / 下一手 Pick 预测")
    lines += [
        "## 边界 / Boundaries",
        "",
        "- 公开层只有行为保真度标签;没有独立胜负标签,因此不设胜率榜。",
        "- `coach_imitation_surrogate` 是透明替身,不是部署模型;部署 v29np 在统一协议下 "
        "`pending_reproduction`(缺外部玩家池特征与训练口径)。",
        "- 候选池、as-of 日期、split、seed 与 manifest 全部写入逐次 JSON;绝对值跨池不可比。",
        "- 数据授权状态仍为 `TBD / 需确认`;本运行只在本地数据上完成,不对外发布数据或提交入口。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")
    for task_id, report in reports.items():
        out = Path(report["manifest"]["cli"]["out_dir"])
        print(f"{task_id}: raw runs in {out}/ (see per-run JSON manifests for provenance)")


if __name__ == "__main__":
    main()
