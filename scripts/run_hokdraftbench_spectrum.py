"""Full algorithm-spectrum comparison for HoKDraftBench v0.

All 37 registered algorithms are scored on the *same* decision set under the
same split / as-of / clustering rules.  Slow mechanism-test arms (MCTS, CFR,
PPO, offline RL, BTL, ... ) are capped with ``--sample`` so the run is
auditable; the harness manifest records the exact cap.

This is explicitly a MECHANISM / INSTRUMENT comparison, not a leaderboard:
most arms use proxy rewards or transparent coefficients and are labelled
surrogate=True in the registry.  All numbers are behavioural fidelity.

Usage: python -I scripts/run_hokdraftbench_spectrum.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import runner  # noqa: E402  (registers every algorithm)
from kplbp.bench.algorithms import registry  # noqa: E402

OUT = ROOT / "reports" / "hokdraftbench_spectrum"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_spectrum.md"
NAMES = sorted(registry())
SAMPLE = 120  # cap per seed; 37 arms incl. ~350ms/Decision learners
SEEDS = [42, 43]


def _run(phase: str) -> dict:
    before = set(OUT.glob("bench_*.json"))
    rc = runner.main([
        "--split", "test", "--phase", phase, "--bo", "5", "--ban-count", "5",
        "--seeds", *map(str, SEEDS), "--sample", str(SAMPLE),
        "--n-boot", "2000", "--algorithms", *NAMES,
        "--baseline", "uniform_legal", "--out-dir", str(OUT),
    ])
    if rc != 0:
        raise SystemExit(f"runner failed for {phase}: {rc}")
    new = sorted(set(OUT.glob("bench_*.json")) - before)
    if len(new) != 1:
        raise RuntimeError(f"expected one report for {phase}, got {len(new)}")
    return json.loads(new[0].read_text(encoding="utf-8"))


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _section(report: dict, title: str) -> list[str]:
    overall = report["summary"]["overall"]
    seed0 = str(report["manifest"]["seeds"][0])
    pairs = report["paired_comparisons"].get(seed0, {})
    spec = registry()
    rows = []
    for name in sorted(overall, key=lambda n: -overall[n]["top3"]):
        m = overall[name]
        s = spec[name]
        entry = pairs.get(name, {}).get("top3", {})
        ci = f"{_fmt(entry['delta'])} [{_fmt(entry['ci'][0])}, {_fmt(entry['ci'][1])}]" if entry else "—"
        rows.append(
            f"| `{name}` | {_fmt(m['top1'])} | {_fmt(m['top3'])} | {_fmt(m['nll'])} | "
            f"{'yes' if s.surrogate else 'no'} | {ci} |"
        )
    return [
        f"### {title}",
        "",
        f"决策数 / decisions: {report['summary']['n_decisions']} "
        f"(样本上限 {SAMPLE}/seed; seeds {report['manifest']['seeds']}); "
        f"series {report['summary']['n_series']}",
        "",
        "| algorithm | Top-1 | Top-3 | NLL | surrogate / 机制测试 | ΔTop-3 vs uniform |",
        "|---|---:|---:|---:|---|---|",
        *rows,
        "",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        reports = {}
        for p in sorted(OUT.glob("bench_*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            phase = r["manifest"]["cli"]["phase"]
            if phase not in reports:
                reports[phase] = r
        if set(reports) != {"ban", "pick"}:
            raise SystemExit("report-only needs one ban and one pick run")
    else:
        reports = {"ban": _run("ban"), "pick": _run("pick")}

    lines = [
        "# HoKDraftBench v0 — Algorithm Spectrum (internal)",
        "# HoKDraftBench v0 — 算法全谱系对照(内部)",
        "",
        "> 状态 / Status: 内部机制对照,**不是公开排行榜**。37 个已注册算法在同一决策集、同一 as-of 口径下比较。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; harness `{reports['ban']['manifest']['protocol_version']}`。",
        "> **所有数值均为行为保真度**;surrogate/机制测试臂的 proxy 收益不是胜率或决策质量证据。",
        "",
        "## 口径 / Scope",
        "",
        f"- `--sample {SAMPLE}` 上限(慢速臂含 MCTS/CFR/PPO/offline-RL 等);实际决策数见各节。",
        "- 2 seed (42/43);按 series 聚类 bootstrap;ΔTop-3 相对 `uniform_legal`。",
        "- `surrogate=yes` 含两类:(a) 透明模仿替身(如 `coach_imitation_surrogate`),",
        "  (b) MECHANISM TEST ONLY(proxy reward / 描述系数,registry `caveats` 标明)。",
        "- `listnet_hero_id` / `masked_bc` / `behavior_transformer` 是研究替身,**不是部署 selector**。",
        "- v29np 部署版维持 `pending_reproduction`(缺外部玩家池特征与训练口径)。",
        "",
        "## 结果 / Results",
        "",
    ]
    lines += _section(reports["ban"], "T01 Next-Ban / 下一手 Ban")
    lines += _section(reports["pick"], "T02 Next-Pick / 下一手 Pick")
    lines += [
        "## 读法 / Interpretation",
        "",
        "- 全谱系 Top-3 排序只说明“在教练动作上的 imitation fidelity”,不说明策略优劣。",
        "- 多个机制测试臂 NLL>6 / Brier>1(如 pimc/dcfr/rm_plus)说明其 proxy 分布校准差,",
        "  与仓库既有负结果一致,不得包装成正向发现。",
        "- 学习类 surrogate 在有限样本上未必超过简单 `recent_window_prior`;这是诚实观测。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md);",
        "核心基线: [深度报告](HoKDraftBench_v0_deep.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
