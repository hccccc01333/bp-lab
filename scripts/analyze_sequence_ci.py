"""Clustered CIs for T03 sequence metrics + bootstrap methodology comparison.

Protocol §5.5 requires clustered bootstrap on score differences; the main deep
report reports T03 sequence metrics as point estimates only.  This script
closes that gap by bootstrapping every sequence metric at the series level and
adding paired comparisons vs ``uniform_legal``.

It also compares three resampling schemes on the SAME paired differences:

* ``iid``        — resample individual games (violates §5.5, shown as contrast)
* ``cluster``    — resample whole series (protocol-compliant)
* ``block_time`` — resample contiguous date-ordered blocks (temporal robustness)

The iid arm is included only to demonstrate that it understates uncertainty;
it is never used for a protocol decision.  All numbers are behavioural fidelity.

Usage: python -I scripts/analyze_sequence_ci.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "hokdraftbench_sequence_ci"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_sequence_ci.md"
SRC = ROOT / "reports" / "hokdraftbench_deep" / "bench_20261128T182901_4764020f_rollout_per_game.csv"
METRICS = ["full_match", "prefix_len", "prefix_frac", "prefix_match_rate",
           "expert_legal_rate", "top1", "top3", "nll", "candidate_coverage"]
ALGOS = ["uniform_legal", "meta_prior", "recent_window_prior", "coach_imitation_surrogate"]
N_BOOT = 5000
SEED = 42


def _boot_ci(values: np.ndarray, clusters: np.ndarray, scheme: str,
             n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if scheme == "iid":
        draws = values[rng.integers(0, n, size=(n_boot, n))]
    elif scheme == "cluster":
        keys = sorted(set(clusters))
        cidx = {k: np.flatnonzero(clusters == k) for k in keys}
        pick = rng.integers(0, len(keys), size=(n_boot, len(keys)))
        draws = np.empty((n_boot, n), dtype=float)
        for r, row in enumerate(pick):
            chunks = [values[cidx[keys[int(k)]]] for k in row]
            cat = np.concatenate(chunks)
            draws[r] = cat[:n] if len(cat) >= n else np.pad(cat, (0, n - len(cat)), mode="wrap")
    elif scheme == "block_time":
        # Moving-block bootstrap: sample ceil(n/L) contiguous blocks of length L
        # from the time-ordered series, concatenate and trim to n.  A plain
        # circular rotation of the whole array would give identical means and
        # a degenerate CI -- that was a bug, fixed here.
        block = max(2, int(np.sqrt(n)))
        n_blocks = int(np.ceil(n / block))
        starts = rng.integers(0, n, size=(n_boot, n_blocks))
        offsets = np.arange(block)[None, None, :]
        gathered = values[(starts[:, :, None] + offsets) % n]
        draws = gathered.reshape(n_boot, -1)[:, :n]
    else:
        raise ValueError(scheme)
    means = draws.mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run() -> dict[str, Any]:
    df = pd.read_csv(SRC)
    seq = df[df["algorithm"].isin(ALGOS)].copy()
    seq = seq.sort_values("game_id").reset_index(drop=True)
    out: dict[str, Any] = {"source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
                            "n_boot": N_BOOT, "metrics": {}, "bootstrap_method": {}}
    for algo in ALGOS:
        arm = seq[seq["algorithm"] == algo]
        clusters = arm["series_id"].to_numpy()
        out["metrics"][algo] = {}
        for metric in METRICS:
            v = arm[metric].to_numpy(dtype=float)
            mean, lo, hi = _boot_ci(v, clusters, "cluster")
            out["metrics"][algo][metric] = {"mean": mean, "ci": [lo, hi]}
    # Bootstrap methodology contrast on paired Top-3 difference (recent_window - uniform)
    pairs = []
    a = seq[seq["algorithm"] == "recent_window_prior"].set_index("game_id")["top3"]
    b = seq[seq["algorithm"] == "uniform_legal"].set_index("game_id")["top3"]
    common = a.index.intersection(b.index)
    diff = (a.loc[common] - b.loc[common]).to_numpy(dtype=float)
    cl = seq[seq["algorithm"] == "uniform_legal"].set_index("game_id").loc[common, "series_id"].to_numpy()
    # Sort by game_id (time proxy) for block bootstrap
    order = np.argsort(np.asarray(common))
    diff_t, cl_t = diff[order], cl[order]
    out["bootstrap_method"] = {
        "paired_metric": "recent_window_prior.top3 - uniform_legal.top3",
        "n_games": len(diff),
    }
    for scheme in ("iid", "cluster", "block_time"):
        mean, lo, hi = _boot_ci(diff_t, cl_t, scheme)
        out["bootstrap_method"][scheme] = {"delta": mean, "ci": [lo, hi], "width": hi - lo}
    out["claim"] = ("iid CI shown only to demonstrate understated uncertainty under §5.5; "
                    "cluster CI is protocol-compliant")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "sequence_ci.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = run()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# HoKDraftBench v0 — T03 Sequence CIs & Bootstrap Method (internal)",
        "# HoKDraftBench v0 — T03 序列指标 CI 与 bootstrap 方法学(内部)",
        "",
        "> 状态 / Status: 内部仪器自检,**不是排行榜**。所有数值为行为保真度。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}; "
        f"bootstrap {data['n_boot']} 次,按 series 聚类。",
        "",
        "## T03 序列指标聚类 CI / Clustered CIs",
        "",
    ]
    for algo in ALGOS:
        lines += [f"### `{algo}`", "", "| metric | mean | 95% CI (cluster) |", "|---|---:|---|"]
        for m in METRICS:
            v = data["metrics"][algo][m]
            lines.append(f"| {m} | {v['mean']:.4f} | [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] |")
        lines.append("")
    bm = data["bootstrap_method"]
    lines += [
        "## Bootstrap 方法学对照 / Methodology contrast",
        "",
        f"配对量:`{bm['paired_metric']}`,n={bm['n_games']} 局。",
        "",
        "| scheme | Δ | 95% CI | CI 宽度 | 用于协议判定? |",
        "|---|---:|---|---:|---|",
    ]
    for scheme in ("iid", "cluster", "block_time"):
        v = bm[scheme]
        used = "yes (§5.5)" if scheme == "cluster" else "no (contrast)"
        lines.append(
            f"| `{scheme}` | {v['delta']:.4f} | [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] | "
            f"{v['width']:.4f} | {used} |"
        )
    iid_w = bm["iid"]["width"]; cl_w = bm["cluster"]["width"]
    lines += [
        "",
        f"逐决策 bootstrap 的 CI 宽度为聚类的 **{iid_w/cl_w:.2f}×**"
        + ("(更窄 → 低估不确定性,印证 §5.5 聚类纪律)。" if iid_w < cl_w else "(未更窄,本样本下差异不明显)。"),
        "",
        "## 边界 / Boundaries",
        "",
        "- 序列指标 CI 按 series 聚类,与逐决策 bootstrap 不可混算。",
        "- 完全匹配率对全部基线均值与 CI 上界均为 0 是负结果,不因加 CI 变成正结果。",
        "- 逐手顺序来自 `build_sequence` 模板重建(`order_source=reconstructed_from_sets`);",
        "  真顺序口径见 [forward 报告](HoKDraftBench_v0_forward.md)。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
