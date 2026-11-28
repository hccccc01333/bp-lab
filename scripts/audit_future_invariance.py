"""Future-data invariance audit for all registered benchmark algorithms.

Protocol §6 requires that a decision dated ``d`` be invariant to every game on
or after ``d``.  This script builds two corpora that differ ONLY by appended
future games (biased toward the expert hero), then scores identical query
decisions under both.  Any non-zero max probability delta is a leakage flag.

This is an instrument audit, not a scientific result.  No data is published.

Usage: python -I scripts/audit_future_invariance.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import runner  # noqa: E402  (registers all algorithms)
from kplbp.bench.algorithms import AlgorithmContext, registry, run_algorithm  # noqa: E402
from kplbp.bench.tasks import TaskBuilder, TaskSpec  # noqa: E402

OUT = ROOT / "reports" / "future_invariance_audit"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_future_invariance.md"
AS_OF = "2026-10-02"
NAMES = sorted(registry())


def _builder_with_extra_games(extra: list[dict], path: Path) -> TaskBuilder:
    base = pd.read_parquet(ROOT / "data" / "processed" / "games.parquet")
    base["d"] = pd.to_datetime(base["date"]).dt.strftime("%Y-%m-%d")
    # Only games strictly before the as-of date are legitimate history.
    base = base[base["d"] < AS_OF].drop(columns=["d"]).copy()
    if extra:
        base = pd.concat([base, pd.DataFrame(extra)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    base.to_parquet(path, index=False)
    return TaskBuilder(games_path=path)


def _future_games(builder: TaskBuilder, n: int = 12) -> list[dict]:
    """Synthetic future rows dated >= AS_OF, all pushing one high hero id."""
    template = builder.games.iloc[0].to_dict()
    rows = []
    for i in range(n):
        row = dict(template)
        row["date"] = pd.Timestamp(f"{AS_OF} 18:00:00") + pd.Timedelta(days=i)
        row["match_id"] = f"future-{i}"
        row["game_no"] = 1
        row["picks_blue"] = [105] * 5
        row["picks_red"] = [106] * 5
        row["bans_blue"] = [107] * 5
        row["bans_red"] = [108] * 5
        rows.append(row)
    return rows


def run() -> dict:
    # Query decisions legitimately dated AS_OF, from the real corpus.
    query_builder = TaskBuilder(games_path=ROOT / "data" / "processed" / "games.parquet")
    spec = TaskSpec(name="invariance", split="test", seed=42, bo=5, ban_count=5,
                    window=(AS_OF, "2026-10-03"), sample_limit=8)
    queries = [t for t in query_builder.build(spec).tasks if t.as_of_date[:10] == AS_OF]
    if not queries:
        raise SystemExit(f"no query decisions on {AS_OF}")

    clean = _builder_with_extra_games([], OUT / "past_only.parquet")
    dirty = _builder_with_extra_games(_future_games(clean), OUT / "past_plus_future.parquet")

    results = {}
    for name in NAMES:
        ctx_clean = AlgorithmContext(table=clean.table, hero_ids=clean.hero_ids,
                                     builder=clean, train_cutoff=AS_OF)
        ctx_dirty = AlgorithmContext(table=dirty.table, hero_ids=dirty.hero_ids,
                                     builder=dirty, train_cutoff=AS_OF)
        deltas = []
        for t in queries:
            p1 = np.asarray(run_algorithm(name, t, ctx_clean), dtype=np.float64)
            p2 = np.asarray(run_algorithm(name, t, ctx_dirty), dtype=np.float64)
            deltas.append(float(np.max(np.abs(p1 - p2))))
        results[name] = {
            "max_delta": float(np.max(deltas)),
            "mean_delta": float(np.mean(deltas)),
            "n_queries": len(deltas),
            "leak_flag": bool(np.max(deltas) > 1e-9),
        }
    return {
        "as_of": AS_OF,
        "n_query_decisions": len(queries),
        "n_algorithms": len(NAMES),
        "rule": "decision at as_of must be invariant to games dated >= as_of",
        "results": results,
        "n_flagged": sum(1 for v in results.values() if v["leak_flag"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "invariance.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = run()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# HoKDraftBench v0 — Future-Data Invariance Audit (internal)",
        "# HoKDraftBench v0 — 未来数据不变性审计(内部)",
        "",
        "> 状态 / Status: 仪器自检,**不是计分任务**。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## 口径 / Method",
        "",
        f"- 查询决策:{data['n_query_decisions']} 个,as_of = `{data['as_of']}`。",
        "- 两个语料仅差在 as_of 之后追加的 12 局合成对局,且这些对局强烈偏好少数英雄。",
        "- 对每个算法比较同一决策在两语料下的概率向量;max |Δp| > 1e-9 记为泄漏标记。",
        "",
        "## 结果 / Results",
        "",
        f"标记数 / flagged: **{data['n_flagged']} / {data['n_algorithms']}**",
        "",
        "| algorithm | max Δp | mean Δp | leak? |",
        "|---|---:|---:|---|",
    ]
    for name in NAMES:
        v = data["results"][name]
        lines.append(
            f"| `{name}` | {v['max_delta']:.3e} | {v['mean_delta']:.3e} | "
            f"{'YES' if v['leak_flag'] else 'no'} |"
        )
    lines += [
        "",
        "## 边界 / Boundaries",
        "",
        "- 不变性通过只说明该算法在此构造下未读未来局;不等于训练/部署无偏。",
        "- `ctx.table` 是全量英雄表,若某算法直接读全量 pick/ban rate 则对两语料天然不变,",
        "  但那属于“静态全量先验穿越”(协议 §6 全局统计穿越),需与 as-of 纪律分开判断。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}; flagged {data['n_flagged']}/{data['n_algorithms']}")


if __name__ == "__main__":
    main()
