"""T03 rollout with learned surrogates added to the four transparent baselines.

Protocol P1 lists ``masked_bc`` / ``listnet_hero_id`` as surrogate baselines;
this run puts them (and ``behavior_transformer``) through the *same* free-running
rollout as the transparent arms.  All are research surrogates, NOT the deploy
selector.  Numbers are behavioural fidelity only.

Usage: python -I scripts/run_hokdraftbench_learned_rollout.py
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

OUT = ROOT / "reports" / "hokdraftbench_learned_rollout"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_learned_rollout.md"
ALGOS = [
    "uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate",
    "masked_bc", "listnet_hero_id", "behavior_transformer",
]
MAX_GAMES = 30
SEEDS = [42, 43]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        reports = list(sorted(OUT.glob("bench_*.json")))
        if not reports:
            raise SystemExit("no reports to summarize")
        report = json.loads(reports[0].read_text(encoding="utf-8"))
    else:
        before = set(OUT.glob("bench_*.json"))
        rc = runner.main([
            "--horizon", "full_series", "--phase", "any", "--split", "test",
            "--bo", "5", "--ban-count", "5", "--max-games", str(MAX_GAMES),
            "--sample", "0", "--seeds", *map(str, SEEDS), "--n-boot", "5000",
            "--algorithms", *ALGOS, "--baseline", "uniform_legal",
            "--out-dir", str(OUT),
        ])
        if rc != 0:
            raise SystemExit(f"runner failed: {rc}")
        new = sorted(set(OUT.glob("bench_*.json")) - before)
        if len(new) != 1:
            raise RuntimeError(f"expected one report, got {len(new)}")
        report = json.loads(new[0].read_text(encoding="utf-8"))

    o = report["summary"]["overall"]
    seq = report["sequence_summary"]
    meta = {a["name"]: a for a in report["manifest"]["algorithms"]}
    lines = [
        "# HoKDraftBench v0 — T03 with Learned Surrogates (internal)",
        "# HoKDraftBench v0 — T03 学习类替身(内部)",
        "",
        "> 状态 / Status: 内部机制对照,**不是公开排行榜**。所有数值均为行为保真度。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; "
        f"harness `{report['manifest']['protocol_version']}`。",
        "",
        "## 口径 / Scope",
        "",
        f"- `--max-games {MAX_GAMES}` 保留完整 20 手对局;seeds {report['manifest']['seeds']};",
        "  5000 次按 series 聚类 bootstrap。",
        "- `masked_bc` / `listnet_hero_id` / `behavior_transformer` 是研究替身,**不是部署 selector**;",
        "  部署 v29np 维持 `pending_reproduction`。",
        "- 与透明基线共用同一 free-running rollout 与序列级指标。",
        "",
        "## 结果 / Results",
        "",
        "| algorithm | Top-1 | Top-3 | NLL | full-match | prefix len | illegal acts | surrogate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ALGOS:
        m, s = o[name], seq[name]
        lines.append(
            f"| `{name}` | {m['top1']:.4f} | {m['top3']:.4f} | {m['nll']:.4f} | "
            f"{s['full_match_rate']:.4f} | {s['prefix_len_mean']:.4f} | "
            f"{int(s['n_illegal_actions'])} | {'yes' if meta[name]['surrogate'] else 'no'} |"
        )
    lines += [
        "",
        "## 边界 / Boundaries",
        "",
        "- 学习类替身在本样本上是否超过简单 `recent_window_prior` 是诚实观测,不得包装为正结果。",
        "- T03 序列完全匹配率若为 0,是所有臂的共同负结果,不因加入学习模型而改变。",
        "- 逐手顺序来自 `build_sequence` 模板重建(`order_source=reconstructed_from_sets`);",
        "  真值在外部 `bp_list`,发布状态 `TBD / 需确认`。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md);",
        "核心基线: [深度报告](HoKDraftBench_v0_deep.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
