"""T03 compounding-error decomposition: teacher-forced vs free-running.

For the SAME games and SAME algorithms this script scores every hand twice:

* ``teacher_forced`` — the decision state is built from the true prefix
  (the standard T01/T02 path);
* ``free_running``   — the state comes from the algorithm's own earlier
  top-1 actions (the T03 rollout path).

The per-hand accuracy gap is the *compounding error*: how much imitation
fidelity is lost once the model must act on its own mistakes.  This is a
diagnostic instrument, not a scored task; all numbers are behavioural fidelity.

Usage: python -I scripts/run_hokdraftbench_compounding.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import rollout  # noqa: E402
from kplbp.bench.algorithms import AlgorithmContext, run_algorithm  # noqa: E402
from kplbp.bench.metrics import score_decision  # noqa: E402
from kplbp.bench.tasks import TaskBuilder, TaskSpec  # noqa: E402

OUT = ROOT / "reports" / "hokdraftbench_compounding"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_compounding.md"
ALGOS = ["uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate"]


def run() -> dict:
    builder = TaskBuilder(games_path=ROOT / "data" / "processed" / "games.parquet")
    spec = TaskSpec(name="compounding", split="test", seed=42, bo=5, ban_count=5, sample_limit=None)
    built = builder.build(spec)
    ctx = AlgorithmContext(table=builder.table, hero_ids=builder.hero_ids, builder=builder)
    grouped = rollout.group_games(built.tasks)

    teacher: dict[str, dict[int, list[float]]] = {a: {} for a in ALGOS}
    free: dict[str, dict[int, list[float]]] = {a: {} for a in ALGOS}
    diverges: dict[str, list[int]] = {a: [] for a in ALGOS}

    for (_series, _game), tasks in sorted(grouped.items()):
        for algo in ALGOS:
            # --- teacher-forced pass ---
            for t in tasks:
                probs = np.asarray(run_algorithm(algo, t, ctx), dtype=np.float64)
                m = score_decision(probs, t.legal_mask, t.expert_index, 0.0)
                teacher[algo].setdefault(t.hand_index, []).append(m["top1"])
            # --- free-running pass (same games, model-induced state) ---
            state = tasks[0].state.clone()
            first_divergence = None
            for hand, template in enumerate(tasks):
                if state.done:
                    break
                rt = rollout._rollout_task(template, state, hand)
                probs = np.asarray(run_algorithm(algo, rt, ctx), dtype=np.float64)
                pred = rollout._argmax_legal(probs, rt.legal_mask)
                pred_hid = int(ctx.hero_ids[pred])
                true_hid = int(template.expert_hero_id)
                hit = float(pred_hid == true_hid)
                free[algo].setdefault(hand, []).append(hit)
                if first_divergence is None and hit == 0.0:
                    first_divergence = hand
                state.apply(pred)
            diverges[algo].append(first_divergence if first_divergence is not None else len(tasks))

    per_hand = {}
    for algo in ALGOS:
        hands = sorted(set(teacher[algo]) & set(free[algo]))
        per_hand[algo] = [
            {
                "hand": h,
                "n": len(teacher[algo][h]),
                "teacher_top1": float(np.mean(teacher[algo][h])),
                "free_top1": float(np.mean(free[algo][h])),
                "gap": float(np.mean(teacher[algo][h]) - np.mean(free[algo][h])),
            }
            for h in hands
        ]
    summary = {}
    for algo in ALGOS:
        rows = per_hand[algo]
        t = float(np.mean([r["teacher_top1"] for r in rows]))
        f = float(np.mean([r["free_top1"] for r in rows]))
        summary[algo] = {
            "n_games": len(diverges[algo]),
            "teacher_top1": t,
            "free_top1": f,
            "compounding_gap": t - f,
            "relative_retention": f / t if t > 0 else float("nan"),
            "first_divergence_mean_hand": float(np.mean(diverges[algo])),
            "first_divergence_median_hand": float(np.median(diverges[algo])),
        }
    return {
        "n_games": len(grouped),
        "algorithms": ALGOS,
        "per_hand": per_hand,
        "summary": summary,
        "claim_scope": "T03 diagnostic only; behavioural fidelity, not decision quality",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "compounding.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = run()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    lines = [
        "# HoKDraftBench v0 — T03 Compounding Error (internal)",
        "# HoKDraftBench v0 — T03 复利误差分解(内部)",
        "",
        "> 状态 / Status: 诊断仪器,不是计分任务。所有数字均为行为保真度,不是决策质量。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; games {data['n_games']}。",
        "",
        "## 方法 / Method",
        "",
        "- 同一批 20 手对局,每个算法跑两遍:teacher-forced(真前缀)与 free-running(模型自身局面)。",
        "- 逐手 Top-1 差 = teacher − free,即“一旦必须处理自己的错误,损失多少模仿保真度”。",
        "- 首次分歧手 = 该局第一次 free-running Top-1 未命中的 hand index(0-based)。",
        "",
        "## 汇总 / Summary",
        "",
        "| algorithm | teacher Top-1 | free Top-1 | compounding gap | retention | first divergence (mean/median hand) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for algo in ALGOS:
        s = data["summary"][algo]
        lines.append(
            f"| `{algo}` | {s['teacher_top1']:.4f} | {s['free_top1']:.4f} | "
            f"{s['compounding_gap']:.4f} | {s['relative_retention']:.4f} | "
            f"{s['first_divergence_mean_hand']:.2f} / {s['first_divergence_median_hand']:.0f} |"
        )
    lines += ["", "## 逐手 / Per-hand", ""]
    for algo in ALGOS:
        lines += [f"### `{algo}`", "", "| hand | n | teacher | free | gap |", "|---:|---:|---:|---:|---:|"]
        for r in data["per_hand"][algo]:
            lines.append(
                f"| {r['hand']} | {r['n']} | {r['teacher_top1']:.4f} | "
                f"{r['free_top1']:.4f} | {r['gap']:.4f} |"
            )
        lines.append("")
    lines += [
        "## 边界 / Boundaries",
        "",
        "- 复利误差只在行为保真度口径下定义;不得解读为“模型决策更差/更强”。",
        "- 四个透明基线都是确定性的;teacher-forced 与 free-running 的差完全来自状态分布漂移。",
        "- **重建伪影**:`games.parquet` 的 ban/pick 列表按 hero_id 排序,`build_sequence` 模板按队列头出队,",
        "  导致重建真值在第 2 手(ban blue)高度偏向低 hero_id(hero 107 占 20/144=13.89%)。",
        "  `uniform_legal` 的 argmax 恰好也是“最低合法 id”,因此该手 free Top-1=0.1389 是**伪影命中**,",
        "  不是行为信号。逐手与序列级指标都必须标注 `order_source=reconstructed_from_sets`,",
        "  不得与真实 `bp_list` 顺序口径混算。真值在外部 `bp_list`,发布状态 `TBD / 需确认`。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md);",
        "T03 主结果: [深度报告](HoKDraftBench_v0_deep.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
