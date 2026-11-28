"""Aggregate the beyond-Top-3 evaluation battery (prereg docs/offline_eval_battery_prereg.md).

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/analyze_eval_battery.py \
        reports/selector_eval_battery_R.json --out reports/selector_eval_battery_R.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_loto_selector import cluster_boot_delta  # noqa: E402

METRICS = ["worst_group_top3", "overall", "nll", "brier", "ece"]
LABELS = {"worst_group_top3": "worst-group Top-3", "overall": "overall Top-3",
          "nll": "listwise NLL", "brier": "Brier", "ece": "ECE"}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    n1, n0 = int(pos.sum()), int(neg.sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired(report: dict) -> dict:
    folds = report.get("folds", {}).get("R", {})
    out = {m: [] for m in METRICS}
    for f in folds.values():
        per = {m: [] for m in METRICS}
        for phase in ("ban", "pick"):
            p = f.get("phases", {}).get(phase, {})
            gb, er = p.get("GroupBalance", {}).get("seeds", {}), p.get("ERM", {}).get("seeds", {})
            if not gb or not er:
                continue
            for m in METRICS:
                a = [v[m] for v in gb.values() if v.get(m) is not None]
                b = [v[m] for v in er.values() if v.get(m) is not None]
                if a and b:
                    per[m].append(float(np.mean(a)) - float(np.mean(b)))
        for m in METRICS:
            if per[m]:
                out[m].append(float(np.mean(per[m])))
    return {m: cluster_boot_delta(np.asarray(v), n_boot=5000, seed=0)
            for m, v in out.items() if v}


def instrument_gate(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("in_cand") and r.get("true_wr") is not None
            and r.get("actual_win") in (0, 1)]
    y = np.asarray([r["actual_win"] for r in rows], dtype=int)
    s = np.asarray([r["true_wr"] for r in rows], dtype=float)
    matches = [str(r["match_id"]) for r in rows]
    point = auc(y, s)
    rng = np.random.default_rng(0)
    uniq = sorted(set(matches))
    by = {m: np.flatnonzero(np.asarray(matches) == m) for m in uniq}
    boots = []
    for _ in range(400):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[m] for m in pick])
        v = auc(y[idx], s[idx])
        if np.isfinite(v):
            boots.append(v)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan"))
    return {"auc": point, "ci95": [float(lo), float(hi)], "n": len(rows),
            "ref": d["judge_auc"]["true_final_lineup"], "pass": bool(lo > 0.7)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/selector_eval_battery_R.md")
    args = ap.parse_args()
    r = json.loads(args.json.read_text(encoding="utf-8"))
    p = paired(r)
    gate = instrument_gate(ROOT / "reports/rollout_fidelity.json")

    top = p.get("worst_group_top3", {})
    top_sig = bool(top.get("sign_positive", 0) >= 4 and top.get("ci95", [0])[0] > 0)
    nll = p.get("nll")
    nll_sig = bool(nll and nll.get("ci95", [0])[0] > 0)
    diverged = bool(nll and (nll["delta"] > 0) != (top.get("delta", 0) > 0))
    verdict = ("METRIC_DIVERGENCE" if diverged else
               "POSITIVE_EVIDENCE" if top_sig and nll_sig else
               "CONSISTENT_NO_EVIDENCE")
    if not gate["pass"]:
        verdict = "INSTRUMENT_GATE_FAILED"

    lines = [
        "# 超越 Top-3 的离线评价电池：结果",
        "",
        "> 预注册：[docs/offline_eval_battery_prereg.md](../docs/offline_eval_battery_prereg.md)；"
        f"数据：{args.json.name}。所有指标为教练动作模仿质量，不是胜率。",
        "",
        "## 1. 仪器闸门（结果验证裁判）",
        "",
        f"- 真实终局阵容裁判 AUC **{gate['auc']:.3f}** "
        f"[95% CI {gate['ci95'][0]:.3f}, {gate['ci95'][1]:.3f}]，n={gate['n']}；"
        f"原报告 {gate['ref']['auc']:.3f}。闸门（下界 >0.7）：**{'PASS' if gate['pass'] else 'FAIL'}**。",
        "- 该裁判只证明「结果标签有信号」；本数据集不含本轮两臂模型，不能用来评价 GroupBalance。",
        "",
        "## 2. GroupBalance − ERM（R 5 折，双 seed，折级聚类 bootstrap）",
        "",
        "| 指标 | Δ [95% CI] | 正折 |",
        "|---|---:|---:|",
    ]
    for m in METRICS:
        d = p.get(m)
        if not d:
            continue
        lines.append(f"| {LABELS[m]} | {100*d['delta']:+.2f} "
                     f"[{100*d['ci95'][0]:+.2f}, {100*d['ci95'][1]:+.2f}] | "
                     f"{d['sign_positive']}/{d['folds']} |")
    lines += ["",
              "> NLL / Brier 为负表示 GroupBalance 更好；Top-3 为正表示 GroupBalance 更好。",
              "",
              "## 3. 判定",
              "",
              f"- **{verdict}**：主指标 worst-group Top-3 "
              f"{'满足' if top_sig else '不满足'}预注册规则；"
              f"listwise NLL {'同向显著' if nll_sig else '未给出同向显著证据'}。",
              "- ECE 只作描述，不进判定；绝对值受候选池 as-of 影响，只看配对差。",
              ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} [{verdict}]")


if __name__ == "__main__":
    main()
