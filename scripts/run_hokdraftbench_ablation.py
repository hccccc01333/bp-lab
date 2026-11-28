"""Leakage / as-of ablation for HoKDraftBench v0.

On the *identical* decision set this script compares four meta-prior variants:

* ``global_rate``        — full-corpus hero rate computed BEFORE splitting (leaky by construction)
* ``snapshot_lag0``      — 91m snapshot of the decision day (same-day result writeback, INVALID)
* ``snapshot_lag2``      — protocol §5.3 compliant as-of prior (minimum legal lag)
* ``uniform_legal``      — support-only baseline

The first two are included **only** to quantify leakage; they are not valid
submissions and never enter a score.  Numbers are behavioural fidelity.

Usage: python -I scripts/run_hokdraftbench_ablation.py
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

from kplbp.bench import stats  # noqa: E402
from kplbp.bench.tasks import (  # noqa: E402
    SNAPSHOT_LAG_DAYS,
    TaskBuilder,
    TaskSpec,
    lagged_snapshot_date,
    meta_prior_vector,
)
from kplbp.paths import PROCESSED_DIR  # noqa: E402

OUT = ROOT / "reports" / "hokdraftbench_ablation"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_ablation.md"
META_NPZ = PROCESSED_DIR / "91m" / "meta_prior.npz"
SEEDS = [42, 43]


def _lag0_vector(hero_ids, as_of_date):
    """Same-day 91m snapshot (INVALID as-of feature; ablation only)."""
    state = np.load(META_NPZ, allow_pickle=False)
    dates = tuple(str(x)[:10] for x in state["dates"])
    ids = tuple(int(x) for x in state["hero_ids"])
    matrix = np.asarray(state["prior"], dtype=np.float64)
    cutoff = str(as_of_date)[:10]
    idx = int(np.searchsorted(np.asarray(dates), cutoff, side="right")) - 1
    vec = np.zeros(len(hero_ids), dtype=np.float64)
    if idx < 0:
        return vec
    pos = {int(h): i for i, h in enumerate(ids)}
    for i, hid in enumerate(hero_ids):
        j = pos.get(int(hid))
        if j is not None:
            vec[i] = float(matrix[idx][j])
    return vec


def _legal_probs(scores, mask):
    out = np.zeros(len(scores), dtype=np.float64)
    sub = np.nan_to_num(np.asarray(scores, dtype=np.float64)[mask])
    peak = float(sub.max()) if len(sub) else 0.0
    if len(sub) == 0 or not np.isfinite(peak):
        out[mask] = 1.0 / max(int(mask.sum()), 1)
        return out
    exp = np.exp(sub - peak)
    out[mask] = exp / exp.sum()
    return out


def run(phase: str, n_tasks: int = 400) -> dict:
    builder = TaskBuilder(games_path=ROOT / "data" / "processed" / "games.parquet")
    spec = TaskSpec(name=f"ablation-{phase}", split="test", seed=42,
                    sample_limit=n_tasks, ban_count=5, bo=5)
    built = builder.build(spec)
    tasks = [t for t in built.tasks if t.phase == phase][:n_tasks]
    if not tasks:
        raise SystemExit(f"no {phase} decisions in test split")

    ids = builder.hero_ids
    pos = {int(h): i for i, h in enumerate(ids)}
    # FULL-CORPUS rate (leaky): built over all 9,857 games before any split.
    all_pick = np.zeros(len(ids)); all_ban = np.zeros(len(ids))
    for row in builder.games.itertuples(index=False):
        for col, arr in (("picks_blue", all_pick), ("picks_red", all_pick),
                         ("bans_blue", all_ban), ("bans_red", all_ban)):
            raw = getattr(row, col, None)
            if raw is None:
                continue
            for hid in raw:
                try:
                    h = int(hid)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(float(hid)):
                    continue
                j = pos.get(int(hid))
                if j is not None:
                    arr[j] += 1.0
    all_pick /= max(all_pick.sum(), 1.0)
    all_ban /= max(all_ban.sum(), 1.0)

    arms = ["uniform_legal", "global_rate", "snapshot_lag0", "snapshot_lag2"]
    per_decision: dict[str, list[float]] = {a: {"top1": [], "top3": [], "nll": []} for a in arms}
    clusters = []
    for t in tasks:
        clusters.append(str(t.series_id))
        mask = t.legal_mask
        expert = t.expert_index
        global_scores = all_pick if phase == "pick" else all_ban
        candidates = {
            "uniform_legal": np.ones(len(ids)),
            "global_rate": global_scores + 1e-6,
            "snapshot_lag0": _lag0_vector(ids, t.as_of_date) + 1e-6,
            "snapshot_lag2": meta_prior_vector(ids, t.as_of_date, lag_days=SNAPSHOT_LAG_DAYS)[0] + 1e-6,
        }
        for arm, scores in candidates.items():
            p = _legal_probs(scores, mask)
            legal = np.flatnonzero(mask)
            order = legal[np.argsort(-p[legal], kind="stable")]
            rank = int(np.flatnonzero(order == expert)[0])
            per_decision[arm]["top1"].append(float(rank == 0))
            per_decision[arm]["top3"].append(float(rank < 3))
            per_decision[arm]["nll"].append(float(-np.log(max(p[expert], 1e-12))))

    result: dict[str, dict] = {}
    for arm in arms:
        result[arm] = {
            "top1": float(np.mean(per_decision[arm]["top1"])),
            "top3": float(np.mean(per_decision[arm]["top3"])),
            "nll": float(np.mean(per_decision[arm]["nll"])),
        }
    # Paired bootstrap: invalid arms minus the protocol-compliant arm.
    paired = {}
    for arm in ("global_rate", "snapshot_lag0"):
        entry = {}
        for metric in ("top3", "nll"):
            boot = stats.paired_cluster_bootstrap(
                per_decision[arm][metric], per_decision["snapshot_lag2"][metric],
                clusters, n_boot=5000, seed=SEEDS[0],
            )
            entry[metric] = boot
        paired[arm] = entry
    return {
        "phase": phase,
        "n_decisions": len(tasks),
        "n_series": len(set(clusters)),
        "arms": result,
        "paired_vs_lag2": paired,
        "invalid_arms": ["global_rate", "snapshot_lag0"],
        "claim_scope": "leakage instrument check only; invalid arms are NOT benchmark submissions",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "ablation.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {phase: run(phase) for phase in ("ban", "pick")}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    lines = [
        "# HoKDraftBench v0 — Leakage / As-of Ablation (internal)",
        "# HoKDraftBench v0 — 泄漏与 as-of 消融(内部)",
        "",
        "> 状态 / Status: 仪器自检,**不是计分任务**。`global_rate` 与 `snapshot_lag0` 是故意构造的泄漏臂,",
        "> 仅用于量化泄漏幅度,不得进入任何榜单或当作有效基线。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## 口径 / Scope",
        "",
        "- 同一批测试决策(T01 ban / T02 pick),四臂共享合法候选池与教练动作标签。",
        "- `snapshot_lag2` 为协议 §5.3 合规臂(lag ≥ 2 天);其余臂只做泄漏对照。",
        "- `global_rate` 在全量 9,857 局上先统计再切分,违反协议 §6“全局统计穿越”禁令。",
        "",
        "## 结果 / Results",
        "",
        "| phase | arm | Top-1 | Top-3 | NLL | valid? |",
        "|---|---|---:|---:|---:|---|",
    ]
    for phase, d in data.items():
        for arm, m in d["arms"].items():
            valid = "no (leak)" if arm in d["invalid_arms"] else "yes"
            lines.append(
                f"| {phase} | `{arm}` | {m['top1']:.4f} | {m['top3']:.4f} | {m['nll']:.4f} | {valid} |"
            )
    lines += [
        "",
        "配对聚类 bootstrap(泄漏臂 − 合规臂,按 series 聚类,5000 次):",
        "",
        "| phase | arm | ΔTop-3 [95% CI] | ΔNLL [95% CI] |",
        "|---|---|---|---|",
    ]
    for phase, d in data.items():
        for arm, entry in d["paired_vs_lag2"].items():
            t3 = entry["top3"]; nll = entry["nll"]
            lines.append(
                f"| {phase} | `{arm}` | {t3['delta']:.4f} [{t3['ci'][0]:.4f}, {t3['ci'][1]:.4f}] | "
                f"{nll['delta']:.4f} [{nll['ci'][0]:.4f}, {nll['ci'][1]:.4f}] |"
            )
    lines += [
        "",
        "## 边界 / Boundaries",
        "",
        "- 全部数字为行为保真度;泄漏臂的“提升”不是模型进步,而是口径污染的观测。",
        "- 本轮模仿口径下,`snapshot_lag0` 的 ban ΔTop-3 = +0.0115,CI 下界 0.0000(边缘),pick 完全一致;",
        "  `global_rate` 的 NLL 反而更差(ΔNLL > 0.46),说明全量频率在 imitiation 口径下是过期先验,",
        "  不是有效泄漏收益。这与仓库胜率标签消融(lag=0 AUC 0.808 → lag≥2 后 0.497,见 `reports/leak_audit.md`)",
        "  **方向不同但同源**:标签泄漏幅度取决于下游任务,不得把胜率口径的 0.31 AUC 落差套到 imitiation 分数上。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
