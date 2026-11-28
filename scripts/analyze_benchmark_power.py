"""Statistical power / minimum detectable effect for paired benchmark tests.

Protocol §5.5–5.8 fixes clustered bootstrap and multiple-comparison rules, but
does not state what effect size the benchmark can resolve.  This script answers
that from the observed cluster-level paired differences:

* analytic MDE = (z_{1-alpha} + z_{1-beta}) * SD_cluster / sqrt(n_clusters)
* empirical MDE via simulation: smallest additive delta such that the bootstrap
  CI lower bound exceeds zero in >= 80% of 2,000 replicates.

Both are behavioural-fidelity units (Top-3 proportion).  Nothing is published.

Usage: python -I scripts/analyze_benchmark_power.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import stats  # noqa: E402

RUN = ROOT / "reports" / "hokdraftbench_deep" / "bench_20261128T182838_7d0b16cd.json"  # T01 seed 42
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_power.md"
ALPHA = 0.05  # Holm family baseline; one-sided CI bound z=1.96
BETA = 0.20
N_SIM = 2000
N_BOOT = 500


def cluster_diffs(run: dict, algo: str, metric: str = "top3") -> np.ndarray:
    """Per-cluster (algorithm - baseline) differences from a real run."""
    import pandas as pd
    stem = str(RUN.stem)
    csv = RUN.parent / f"{stem}_per_decision.csv"
    if not csv.exists():
        raise SystemExit(f"per-decision CSV not found for {algo}")
    df = pd.read_csv(csv)
    arm = df[df["algorithm"] == algo]
    base = df[df["algorithm"] == "uniform_legal"]
    a = stats.cluster_means(arm[metric].to_numpy(float), arm["series_id"].tolist())
    b = stats.cluster_means(base[metric].to_numpy(float), base["series_id"].tolist())
    keys = sorted(set(a) & set(b))
    return np.asarray([a[k] - b[k] for k in keys], dtype=float)


def empirical_mde(d: np.ndarray, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    # Center to a null effect first: a real arm already has nonzero delta and
    # would trivially pass at grid=0, which is not an MDE.
    centered = d - float(np.mean(d))
    grid = np.linspace(0.0, max(0.30, float(np.std(d, ddof=1)) * 2.0), 61)
    for delta in grid:
        shifted = centered + delta
        hits = 0
        for _ in range(N_SIM):
            draw = rng.integers(0, len(d), size=(N_BOOT, len(d)))
            boot = shifted[draw].mean(axis=1)
            lo = float(np.quantile(boot, ALPHA / 2))
            if lo > 0:
                hits += 1
        if hits / N_SIM >= 1 - BETA:
            return float(delta)
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    DOC.parent.mkdir(parents=True, exist_ok=True)
    path = ROOT / "reports" / "benchmark_power.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        run = json.loads(RUN.read_text(encoding="utf-8"))
        arms = ["meta_prior", "recent_window_prior", "coach_imitation_surrogate"]
        data = {"source": str(RUN.relative_to(ROOT)).replace("\\", "/"),
                "alpha": ALPHA, "beta": BETA, "n_sim": N_SIM, "arms": {}}
        for algo in arms:
            d = cluster_diffs(run, algo)
            sd = float(np.std(d, ddof=1))
            n = len(d)
            analytic = (sps.norm.ppf(1 - ALPHA / 2) + sps.norm.ppf(1 - BETA)) * sd / math.sqrt(n)
            data["arms"][algo] = {
                "n_clusters": n,
                "sd_cluster_diff": sd,
                "observed_delta": float(np.mean(d)),
                "mde_analytic": float(analytic),
                "mde_empirical": empirical_mde(d),
            }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# HoKDraftBench v0 — Power / MDE (internal)",
        "# HoKDraftBench v0 — 功效与最小可检测效应(内部)",
        "",
        "> 状态 / Status: 仪器自检,不是科学结论。数值单位均为 Top-3 行为保真度比例。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## 口径 / Method",
        "",
        f"- α={data['alpha']}(双侧对应 97.5% 单侧 CI 下界), β={data['beta']}(80% 功效)。",
        f"- 经验 MDE:在小节簇差上加 δ 后重采样 {data['n_sim']} 次,CI 下界 > 0 的比例 ≥ 80% 的最小 δ。",
        "- 解析 MDE:(z_{1-α/2}+z_{1-β})·SD_cluster/√n_clusters。",
        "",
        "## 结果 / Results",
        "",
        "| arm (vs uniform) | clusters | SD(cluster diff) | observed Δ | MDE analytic | MDE empirical |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for algo, v in data["arms"].items():
        lines.append(
            f"| `{algo}` | {v['n_clusters']} | {v['sd_cluster_diff']:.4f} | "
            f"{v['observed_delta']:.4f} | {v['mde_analytic']:.4f} | {v['mde_empirical']:.4f} |"
        )
    lines += [
        "",
        "## 读法 / Interpretation",
        "",
        "- 观测 Δ 大于 MDE 的路径才算“本 benchmark 能分辨”;小于 MDE 的差异不得写成实质结论。",
        "- MDE 以簇为单位计算,与逐决策独立 bootstrap 相比更保守,符合协议 §5.5 的聚类纪律。",
        "- 样本数小的任务(如 T10 单窗口)簇数更少,MDE 会更大;跨 fold 汇总时不得用单 fold MDE 外推。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
