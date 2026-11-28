"""T03 rollout on the TRUE chronological 2026-11 BP archive.

The 2026-11 converter (``scripts/build_november_games.py``) preserves the
official ``bp_list`` order in per-side hero lists, so TaskBuilder's queue-front
pop reproduces real coach actions verbatim.  This removes the
``reconstructed_from_sets`` hero-id ordering artifact documented in the
compounding report.

The forward set is small (44 BO7 games / 8 series) and pure OOS; results are
internal behavioural fidelity only, release `TBD / 需确认`.

Usage: python -I scripts/run_hokdraftbench_forward.py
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

OUT = ROOT / "reports" / "hokdraftbench_forward"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_forward.md"
ALGOS = ["uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate"]
SEEDS = [42, 43, 44, 45]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        files = sorted(OUT.glob("bench_*.json"))
        if not files:
            raise SystemExit("no forward reports")
        report = json.loads(files[0].read_text(encoding="utf-8"))
    else:
        before = set(OUT.glob("bench_*.json"))
        rc = runner.main([
            "--games-path", "data/processed/games_with_nov.parquet",
            "--horizon", "full_series", "--phase", "any", "--split", "forward",
            "--bo", "7", "--ban-count", "5",
            "--order-source", "true_bp_list_forward",
            "--seeds", *map(str, SEEDS), "--sample", "0", "--n-boot", "5000",
            "--algorithms", *ALGOS, "--baseline", "uniform_legal",
            "--out-dir", str(OUT),
        ])
        if rc != 0:
            raise SystemExit(f"runner failed: {rc}")
        new = sorted(set(OUT.glob("bench_*.json")) - before)
        if len(new) != 1:
            raise RuntimeError(f"expected one report, got {len(new)}")
        report = json.loads(new[0].read_text(encoding="utf-8"))

    seq = report["sequence_summary"]
    o = report["summary"]["overall"]
    lines = [
        "# HoKDraftBench v0 — T03 on True-Order Forward Archive (internal)",
        "# HoKDraftBench v0 — 真顺序 forward 语料上的 T03(内部)",
        "",
        "> 状态 / Status: 内部基线,**不是公开排行榜**。所有数值均为行为保真度。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; "
        f"harness `{report['manifest']['protocol_version']}`。",
        "",
        "## 口径 / Scope",
        "",
        "- 数据:`data/processed/games_with_nov.parquet` 的 2026-11 段,44 BO7 局 / 8 系列赛,纯 OOS。",
        "- 顺序:官方 `bp_list` 真顺序(经 converter 保序写入 per-side 列表),",
        "  `order_source=true_bp_list_forward`,**无重建伪影**。",
        f"- seeds {report['manifest']['seeds']};全 20 手;5000 次按 series 聚类 bootstrap。",
        "- 训练先验截止在 forward 窗口之前(`--split forward` 的 `train_cutoff=2026-10-01`),无未来数据。",
        "",
        "## 结果 / Results",
        "",
        "| algorithm | Top-1 | Top-3 | NLL | full-match | prefix len | illegal acts | expert-legal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ALGOS:
        m, s = o[name], seq[name]
        lines.append(
            f"| `{name}` | {m['top1']:.4f} | {m['top3']:.4f} | {m['nll']:.4f} | "
            f"{s['full_match_rate']:.4f} | {s['prefix_len_mean']:.4f} | "
            f"{int(s['n_illegal_actions'])} | {s['expert_legal_rate']:.4f} |"
        )
    lines += [
        "",
        "## 与重建口径的对照 / Comparison with reconstructed order",
        "",
        "- 核心报告(`HoKDraftBench_v0_deep.md`)的 T03 在 test=2026-10 上用 `build_sequence` 模板重建顺序,",
        "  已记录 hero-id 排序伪影(compounding 报告第 2 手 13.89% 伪影命中)。",
        "- 本报告的 forward 集是真顺序、BO7、不同时间窗,**绝对值不可直接相减**;",
        "  唯一可比的结论是:完全匹配率在两种口径下都为 0,序列级任务对透明基线仍是负结果。",
        "- 若未来官方 `bp_list` 获授权随基准发布,应以本脚本的 `true_bp_list_forward` 口径替换重建口径。",
        "",
        "## 边界 / Boundaries",
        "",
        "- 44 局 / 8 系列赛是小样本;按 series 聚类 bootstrap 的 CI 会很宽,不得当精确估计。",
        "- 全部数字为行为保真度,不是胜率或决策质量;峰赛/职业 meta 相关性本就极弱(协议 §4.10)。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md);",
        "核心基线: [深度报告](HoKDraftBench_v0_deep.md);",
        "重建伪影: [复利误差](HoKDraftBench_v0_compounding.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
