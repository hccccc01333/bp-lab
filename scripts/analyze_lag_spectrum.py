"""91m snapshot lag spectrum: 0 / 1 / 2 / 3 / 7 days.

The protocol fixes lag >= 2 (§5.3) based on the same-day result writeback
finding.  This script scans a spectrum on the SAME decision set to show where
the leakage signal sits, using only the imitation metric.  Lags < 2 are
INVALID arms shown as a contrast, never as submissions.

Usage: python -I scripts/analyze_lag_spectrum.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "hokdraftbench_lag_spectrum"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_lag_spectrum.md"
NPZ = ROOT / "data" / "processed" / "91m" / "meta_prior.npz"
LAGS = [0, 1, 2, 3, 7]
N_DECISIONS = 400


def _prior(hero_ids, as_of, lag):
    s = np.load(NPZ, allow_pickle=False)
    dates = [str(x)[:10] for x in s["dates"]]
    ids = [int(x) for x in s["hero_ids"]]
    mat = s["prior"]
    cutoff = (pd.Timestamp(as_of) - pd.Timedelta(days=lag)).strftime("%Y-%m-%d")
    idx = int(np.searchsorted(np.asarray(dates), cutoff, side="right")) - 1
    vec = np.zeros(len(hero_ids))
    if idx < 0:
        return vec
    pos = {h: i for i, h in enumerate(ids)}
    for i, hid in enumerate(hero_ids):
        j = pos.get(int(hid))
        if j is not None:
            vec[i] = float(mat[idx][j])
    return vec


def _probs(scores, mask):
    out = np.zeros(len(scores))
    sub = np.nan_to_num(np.asarray(scores, float)[mask])
    if not len(sub):
        return out
    e = np.exp(sub - sub.max())
    out[mask] = e / e.sum()
    return out


def run(phase):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from kplbp.bench.tasks import TaskBuilder, TaskSpec
    b = TaskBuilder(games_path=ROOT / "data" / "processed" / "games.parquet")
    spec = TaskSpec(name="lag-spectrum", split="test", seed=42, bo=5, ban_count=5,
                    sample_limit=N_DECISIONS)
    tasks = [t for t in b.build(spec).tasks if t.phase == phase][:N_DECISIONS]
    out = {lag: {"top1": [], "top3": [], "nll": []} for lag in LAGS}
    for t in tasks:
        mask = t.legal_mask
        for lag in LAGS:
            p = _probs(_prior(b.hero_ids, t.as_of_date, lag), mask)
            legal = np.flatnonzero(mask)
            order = legal[np.argsort(-p[legal], kind="stable")]
            rank = int(np.flatnonzero(order == t.expert_index)[0])
            out[lag]["top1"].append(float(rank == 0))
            out[lag]["top3"].append(float(rank < 3))
            out[lag]["nll"].append(float(-np.log(max(p[t.expert_index], 1e-12))))
    return {lag: {m: float(np.mean(v[m])) for m in ("top1", "top3", "nll")}
            for lag, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "lag_spectrum.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {phase: run(phase) for phase in ("ban", "pick")}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# HoKDraftBench v0 — Snapshot Lag Spectrum (internal)",
        "# HoKDraftBench v0 — 快照 lag 连续谱(内部)",
        "",
        "> 状态 / Status: 仪器自检。lag<2 为**无效对照臂**(当日赛果回写),仅用于定位泄漏信号。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## 口径 / Scope",
        "",
        "- 同一批决策,T01 ban / T02 pick 各 400 个;91m meta prior 按 lag 0/1/2/3/7 天取快照。",
        "- 协议 §5.3 规定 lag ≥ 2;lag=0/1 仅作泄漏对照,不得进入榜单。",
        "",
        "## 结果 / Results",
        "",
        "| phase | lag | Top-1 | Top-3 | NLL | valid? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for phase, d in data.items():
        for lag in LAGS:
            m = d[str(lag)] if str(lag) in d else d[lag]
            valid = "yes" if lag >= 2 else "no (leak)"
            lines.append(f"| {phase} | {lag} | {m['top1']:.4f} | {m['top3']:.4f} | {m['nll']:.4f} | {valid} |")
    lines += [
        "",
        "## 边界 / Boundaries",
        "",
        "- 与胜率口径 lag=0 AUC 0.808 → lag≥2 0.497 的落差不同源:",
        "  本脚本是 imitiation 保真度,泄漏幅度取决于下游任务,不得互相换算。",
        "- lag 谱的“拐点”只说明快照日与决策日的相关结构,不是模型性能提升。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
