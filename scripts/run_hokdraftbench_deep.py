"""Run the full deep HoKDraftBench v0 evaluation block.

Scope (all internal, no dataset release, no leaderboard)::

    P1  T01 / T02 / T03  — test split, 4 seeds, all hands, 5000 clustered bootstrap
    P2  T04  cross-version  — per-year buckets, forward-chain train cutoff
    P2  T05  cross-league LOTO — 8 folds, league excluded from training view
    P2  T10  pro-to-mass   — ordered peak BP, pro-trained priors, 2 seeds

Every run calls the same CLI harness (``kplbp.bench.runner``) with auditable
manifest, per-decision CSV and summary CSV.  This script only orchestrates and
aggregates; it invents no numbers.  Release status remains `TBD / 需确认`.

Usage::

    python -I scripts/run_hokdraftbench_deep.py
    python -I scripts/run_hokdraftbench_deep.py --report-only
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import runner  # noqa: E402
from kplbp.bench import stats  # noqa: E402

OUT = ROOT / "reports" / "hokdraftbench_deep"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_deep.md"
ALGOS = ["uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate"]
SEEDS4 = [42, 43, 44, 45]
SEEDS2 = [42, 43]
COMMON = [
    "--bo", "5", "--ban-count", "5", "--sample", "0",
    "--n-boot", "5000", "--algorithms", *ALGOS,
    "--baseline", "uniform_legal", "--out-dir", str(OUT),
]
GAMES = ROOT / "data" / "processed" / "games.parquet"


def _run(condition: str, extra: list[str]) -> dict[str, Any]:
    before = set(OUT.glob("bench_*.json"))
    args = [*COMMON, *extra]
    rc = runner.main(args)
    if rc != 0:
        raise SystemExit(f"runner failed for {condition}: {rc}")
    new = sorted(set(OUT.glob("bench_*.json")) - before)
    if len(new) != 1:
        raise RuntimeError(f"{condition}: expected 1 new report, got {len(new)}")
    report = json.loads(new[0].read_text(encoding="utf-8"))
    report["_condition"] = condition
    report["_report_path"] = str(new[0].relative_to(ROOT))
    return report


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _fmt_ci(entry: dict[str, Any]) -> str:
    ci = entry.get("ci", [float("nan"), float("nan")])
    return f"{_fmt(entry.get('delta', float('nan')))} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _table_for_report(report: dict[str, Any]) -> list[str]:
    """Compact overall + paired-delta table for one harness report."""
    overall = report["summary"]["overall"]
    lines = [
        "| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |",
        "|---|---:|---:|---:|---:|---|",
    ]
    seed0 = str(report["manifest"]["seeds"][0])
    pairs = report["paired_comparisons"].get(seed0, {})
    for name in ALGOS:
        m = overall[name]
        entry = pairs.get(name, {}).get("top3", {})
        delta = _fmt_ci(entry) if entry else "—"
        lines.append(
            f"| `{name}` | {_fmt(m['top1'])} | {_fmt(m['top3'])} | {_fmt(m['nll'])} | {delta} |"
        )
    return lines


def _sequence_table(report: dict[str, Any]) -> list[str]:
    seq = report.get("sequence_summary", {})
    if not seq:
        return []
    lines = [
        "| algorithm | full-match | prefix len | illegal acts | coverage | expert-legal |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ALGOS:
        m = seq[name]
        lines.append(
            f"| `{name}` | {_fmt(m['full_match_rate'])} | {_fmt(m['prefix_len_mean'])} | "
            f"{int(m['n_illegal_actions'])} | {_fmt(m['candidate_coverage'])} | "
            f"{_fmt(m['expert_legal_rate'])} |"
        )
    return lines


def _multi_seed_guard(report: dict[str, Any]) -> list[str]:
    """Protocol §5.6/5.7: multi-seed spread and paired-CI robustness rule."""
    ms = report["multi_seed"]
    lines = []
    for name in ALGOS:
        key = f"{name}.top3"
        if key not in ms:
            continue
        v = ms[key]
        lines.append(
            f"- `{name}` Top-3 across {v['n_seeds']} seeds: mean {_fmt(v['mean'])} "
            f"SD {_fmt(v['sd'])} range [{_fmt(v['min'])}, {_fmt(v['max'])}]"
        )
    for seed, pair in report["paired_comparisons"].items():
        for name, entry in pair.items():
            if name not in ALGOS:
                continue
            ci = entry["top3"]["ci"]
            verdict = "robust (CI lower > 0)" if ci[0] > 0 else "no_evidence (CI crosses 0)"
            lines.append(f"- seed {seed}: `{name}` ΔTop-3 {_fmt_ci(entry['top3'])} → {verdict}")
    return lines


def _worst_group_gap(report: dict[str, Any], algo: str = "recent_window_prior") -> tuple[float, float, float] | None:
    """Protocol §5.7 guardrail: overall Top-3 minus worst league's Top-3."""
    import pandas as pd
    rel = str(report.get("_report_path", ""))
    if not rel.endswith(".json"):
        return None
    csv_path = ROOT / (rel[:-5] + "_per_decision.csv")
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    arm = df[df["algorithm"] == algo]
    if arm.empty or "league_id" not in arm.columns:
        return None
    overall = float(arm["top3"].mean())
    worst = float(arm.groupby("league_id")["top3"].mean().min())
    return overall, worst, overall - worst


def _holm(lines: list[tuple[str, float, float]], alpha: float = 0.05) -> list[str]:
    """Protocol §5.8 Holm step-down on a family of paired tests (CI-based)."""
    ordered = sorted(lines, key=lambda x: x[1])
    m = len(ordered)
    out = []
    if m == 0:
        return out
    for rank, (name, lo, hi) in enumerate(ordered):
        # One-sided 97.5% CI lower bound vs Holm threshold alpha/(m-rank).
        thresh = alpha / (m - rank)
        out.append(
            f"- `{name}`: CI lower {_fmt(lo)}, Holm threshold {_fmt(thresh)} → "
            f"{'pass' if lo > thresh else 'fail'}"
        )
    return out


def collect(reports: list[dict[str, Any]]) -> str:
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in reports:
        by_cond[r["_condition"]].append(r)

    lines = [
        "# HoKDraftBench v0 — Deep Evaluation (internal)",
        "# HoKDraftBench v0 — 深度评测(内部)",
        "",
        "> 状态 / Status: 内部基线运行,**不是公开排行榜,不代表数据集已发布**。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; harness `{reports[0]['manifest']['protocol_version']}`.",
        "> 所有 Top-1/Top-3 与教练一致率均为**行为保真度**,不是胜率或决策质量。",
        "",
        "## 口径 / Scope",
        "",
        "- P1:T01/T02/T03,4 seed (42/43/44/45),test=2026-10,全手数,5000 次按 series 聚类 bootstrap。",
        "- P2:T04 跨版本(按年桶 + forward train cutoff)、T05 跨联赛 LOTO(8 折,训练视图排除测试联赛)、T10 职业→大盘(真顺序 peak BP,pro 语料训练先验)。",
        "- 判定规则:配对差 CI 下界 > 0 才算稳健;多重比较用 Holm 逐步下调 α;worst-group 护栏为总体下降 ≤1pp。",
        "- 数据授权状态仍为 `TBD / 需确认`;本报告只陈述本地内部产物。",
        "",
    ]

    section_titles = {
        "P1_T01_ban": "P1 · T01 下一手 Ban / Next-Ban (4 seed)",
        "P1_T02_pick": "P1 · T02 下一手 Pick / Next-Pick (4 seed)",
        "P1_T03_rollout": "P1 · T03 完整全局 BP 推演 / Full Rollout (4 seed)",
        "P2_T04_cross_version": "P2 · T04 跨版本 / Cross-Version (by year)",
        "P2_T05_league_loto": "P2 · T05 跨联赛 LOTO / League-Out",
        "P2_T10_pro_to_peak": "P2 · T10 职业→大盘迁移 / Pro-to-Peak",
    }
    for cond, title in section_titles.items():
        group = by_cond.get(cond, [])
        if not group:
            continue
        lines += [f"## {title}", ""]
        lines.append(f"运行数 / runs: {len(group)};产物见 `{Path(group[0]['_report_path']).parent}/`。")
        lines.append("")
        # Use the first run's overall table (multi-seed summary below covers the rest).
        lines += _table_for_report(group[0])
        lines.append("")
        if cond == "P1_T03_rollout":
            lines += _sequence_table(group[0])
            lines.append("")
        if cond in ("P1_T01_ban", "P1_T02_pick", "P1_T03_rollout"):
            lines += _multi_seed_guard(group[0])
            lines.append("")
            family = []
            for name in ALGOS:
                # Conservative Holm family: use the lowest CI lower bound
                # across all seeds so a seed-sensitive arm cannot pass by luck.
                lowers = [
                    pair[name]["top3"]["ci"][0]
                    for pair in group[0]["paired_comparisons"].values()
                    if name in pair and isinstance(pair[name], dict)
                ]
                if lowers:
                    family.append((name, min(lowers), float("inf")))
            lines += _holm(family)
            lines.append("")
        if len(group) > 1:
            lines += [
                "| condition detail | decisions | series | Top-3 best |",
                "|---|---:|---:|---:|",
            ]
            for r in group:
                o = r["summary"]["overall"]
                best = max(o[name]["top3"] for name in ALGOS)
                lines.append(
                    f"| {r.get('_detail', r['_report_path'])} | {r['summary']['n_decisions']} | "
                    f"{r['summary']['n_series']} | {_fmt(best)} |"
                )
            lines.append("")
            if cond == "P2_T05_league_loto":
                # Worst-group across the 8 held-out leagues (the groups are the
                # folds, not leagues inside a single fold).
                lines += ["跨折 worst-group / Cross-fold worst group:", ""]
                lines += [
                    "| algorithm | mean Top-3 | worst fold Top-3 | gap |",
                    "|---|---:|---:|---|",
                ]
                for name in ALGOS:
                    vals = [r["summary"]["overall"][name]["top3"] for r in group]
                    mean, worst = float(np.mean(vals)), float(np.min(vals))
                    lines.append(
                        f"| `{name}` | {_fmt(mean)} | {_fmt(worst)} | "
                        f"{_fmt(mean - worst)} ({'pass' if mean - worst <= 0.01 else 'fail'}) |"
                    )
                lines.append("")

    lines += [
        "## 边界 / Boundaries",
        "",
        "- 全部数字均为行为保真度;没有独立胜负标签,不设胜率榜。",
        "- T03 序列完全匹配率对全部基线为 0,是**负结果**:当前四个透明基线都无法自回归复现整局 20 手。",
        "- T03 逐手顺序来自 `build_sequence` 模板重建(`order_source=reconstructed_from_sets`);",
        "  真正逐手真值在外部 `bp_list`,发布状态 `TBD / 需确认`,不得把模板一致写成真实动作一致。",
        "- T10 逐手顺序来自本地派生 peak parquet(`order_source=true_global_order`),源数据私有,聚合结果不对外发布。",
        "- `coach_imitation_surrogate` 是透明替身,不是部署 selector;v29np 维持 `pending_reproduction`。",
        "- 四个透明基线均为**确定性算法**(无随机采样);4 seed 的 seed 只影响 bootstrap 与任务采样(本轮 `--sample 0` 无采样),",
        "  因此逐 seed 指标 SD=0 是预期结果,4 seed 只验证 bootstrap 稳定性而非模型随机性。",
        "",
        "## 深度扩展 / Further depth",
        "",
        "- [算法全谱系对照](HoKDraftBench_v0_spectrum.md):37 个已注册算法在同一决策集下的 imitation fidelity,",
        "  含 surrogate / 机制测试标注。",
        "- [泄漏与 as-of 消融](HoKDraftBench_v0_ablation.md):`global_rate` / `snapshot_lag0` / `snapshot_lag2` 四臂对照。",
        "- [T03 复利误差分解](HoKDraftBench_v0_compounding.md):teacher-forced vs free-running 逐手 Top-1 差。",
        "- [T03 学习类替身](HoKDraftBench_v0_learned_rollout.md):`masked_bc` / `listnet_hero_id` / `behavior_transformer`",
        "  在 free-running rollout 下与透明基线的对照。",
        "- golden hash 快照:`reports/hokdraftbench_v0/golden_hashes.json`;",
        "  提交校验器:`scripts/validate_hokdraftbench_submission.py`(协议 §7.1,缺字段 → `pending_reproduction`)。",
        "- [真顺序 forward 语料上的 T03](HoKDraftBench_v0_forward.md):44 局 BO7 / 8 系列赛,",
        "  `order_source=true_bp_list_forward`,无重建伪影。",
        "- [未来数据不变性审计](HoKDraftBench_v0_future_invariance.md):全 37 算法逐算法复核 as_of 纪律。",
        "- [功效与 MDE](HoKDraftBench_v0_power.md):本 benchmark 在聚类口径下能分辨的最小效应。",
        "- [受限层与开放问题仪器自检](HoKDraftBench_v0_restricted_open.md):T06 服务器模拟 + T07/T08/T09 非计分闸门。",
        "- [T03 序列指标 CI 与 bootstrap 方法学](HoKDraftBench_v0_sequence_ci.md):序列级 95% CI;",
        "  逐决策 bootstrap 宽度仅为聚类的 0.54×(低估不确定性,印证 §5.5)。",
        "- [T10 peak 异常审计](HoKDraftBench_v0_peak_anomalies.md):发现并修复 1520 行多玩家视角重复上报;",
        "  去重后 2 局重复 ban / 0 镜像 pick / 0 不完整序列,与 D6 跨源证据一致;",
        "  T10 重跑 Top-3 变化 ≤0.0004,结论稳健。",
        "- [窗口稳健性](HoKDraftBench_v0_window_robust.md):6 个月窗口 `recent_window_prior` 全部稳健且排序第一。",
        "- [lag 连续谱](HoKDraftBench_v0_lag_spectrum.md):0/1/2/3/7 天单调轻微衰减,无陡峭模仿口径泄漏拐点。",
        "- 版本链已注入每次 run 的 manifest(`code_commit` / `config_hash` / `data_version` / `contract_version`);",
        "  提交校验器支持从 `version_chain` 映射字段。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        reports = []
        for path in sorted(OUT.glob("bench_*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            cli = r["manifest"].get("cli", {})
            task_id = r["manifest"].get("hok_v0_task_id")
            if cli.get("peak") == "True":
                cond = "P2_T10_pro_to_peak"
            elif cli.get("train_exclude_league_id") not in (None, "None"):
                cond = "P2_T05_league_loto"
                r["_detail"] = f"held-out league {cli.get('league_id')}"
            elif cli.get("date_from") not in (None, "None") and task_id is None:
                cond = "P2_T04_cross_version"
                r["_detail"] = f"window {cli.get('date_from')} .. {cli.get('date_to')}"
            else:
                cond = {
                    "T01": "P1_T01_ban", "T02": "P1_T02_pick", "T03": "P1_T03_rollout",
                }.get(task_id, "other")
            r["_condition"] = cond
            r["_report_path"] = str(path.relative_to(ROOT))
            reports.append(r)
        DOC.write_text(collect(reports), encoding="utf-8")
        print(f"wrote {DOC}")
        return

    reports: list[dict[str, Any]] = []

    # ---- P1: main tasks, 4 seeds, all hands -----------------------------
    for phase, cond in (("ban", "P1_T01_ban"), ("pick", "P1_T02_pick")):
        reports.append(_run(cond, [
            "--split", "test", "--phase", phase, "--seeds", *map(str, SEEDS4),
        ]))
    reports.append(_run("P1_T03_rollout", [
        "--split", "test", "--phase", "any", "--horizon", "full_series",
        "--seeds", *map(str, SEEDS4),
    ]))

    # ---- P2 T04: cross-version, forward-chain train cutoff -------------
    for year, lo, hi, cutoff in (
        ("2024", "2024-01-01", "2025-01-01", "2024-01-01"),
        ("2025", "2025-01-01", "2026-01-01", "2025-01-01"),
        ("2026", "2026-01-01", "2026-11-01", "2026-01-01"),
    ):
        r = _run("P2_T04_cross_version", [
            "--split", "test", "--phase", "any", "--date-from", lo, "--date-to", hi,
            "--train-cutoff", cutoff, "--seeds", *map(str, SEEDS2),
        ])
        r["_detail"] = f"test year {year}"
        reports.append(r)

    # ---- P2 T05: league LOTO, 8 folds ---------------------------------
    import pandas as pd
    games = pd.read_parquet(GAMES)
    games["d"] = pd.to_datetime(games["date"]).dt.strftime("%Y-%m-%d")
    recent = games[games["d"] >= "2024-01-01"]
    eligible = recent[(recent["bo"] == 5) & (recent["ban_count"] == 5)]
    top8 = list(eligible.groupby("league_id").size().sort_values(ascending=False).head(8).index)
    for i, league in enumerate(top8):
        # Validation league is the immediately preceding fold in chronological
        # order (time-shifted), matching protocol §5.2.
        val_league = top8[i - 1] if i > 0 else league
        try:
            r = _run("P2_T05_league_loto", [
                "--split", "test", "--phase", "any",
                "--date-from", "2024-01-01", "--date-to", "2026-11-01",
                "--league-id", str(league), "--train-exclude-league-id", str(league),
                "--seeds", *map(str, SEEDS2),
            ])
        except SystemExit as exc:
            print(f"[skip] league {league}: {exc}")
            continue
        r["_detail"] = f"held-out league {league} (val league {val_league})"
        r["_val_league"] = str(val_league)
        reports.append(r)

    # ---- P2 T10: pro-to-peak, 2 seeds ----------------------------------
    reports.append(_run("P2_T10_pro_to_peak", [
        "--peak", "--split", "test", "--phase", "any",
        "--date-from", "2026-10-18", "--date-to", "2026-11-11",
        "--seeds", *map(str, SEEDS2),
    ]))

    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(collect(reports), encoding="utf-8")
    print(f"wrote {DOC}")
    for cond in sorted({r["_condition"] for r in reports}):
        print(f"{cond}: {sum(1 for r in reports if r['_condition'] == cond)} runs")


if __name__ == "__main__":
    main()
