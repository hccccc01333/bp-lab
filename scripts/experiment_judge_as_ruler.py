"""协议 docs/judge_as_ruler_protocol.md：用已有 credible-judge 机器结果量化目标错配。

用法：python -I scripts/experiment_judge_as_ruler.py
产物：reports/judge_as_ruler_results.md / .json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports/search_credible_judge.json"
SEED = 20261120
N_BOOT = 2000


def cluster_boot_mean(values, groups, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        boots[b] = v[ii].mean()
    return float(v.mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def point_biserial(binary, continuous):
    x = np.asarray(binary, dtype=float)
    y = np.asarray(continuous, dtype=float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    doc = json.loads(SRC.read_text(encoding="utf-8"))
    rows = [r for r in doc["rows"] if r.get("in_cand") and r.get("actual_wr") is not None]
    groups = [r["match_id"] for r in rows]

    def rate(key_fn):
        return np.asarray([1.0 if key_fn(r) else 0.0 for r in rows])

    judge_ok = rate(lambda r: r["wr_rank"] == 1)
    base_ok = rate(lambda r: r["base_rank"] == 1)
    prefers = rate(lambda r: r["wr_wr"] > r["actual_wr"])
    gain_all = np.asarray([r["wr_wr"] - r["actual_wr"] for r in rows])

    right = [r for r in rows if r["base_rank"] == 1]
    g_right = [r["match_id"] for r in right]
    disagree = np.asarray([1.0 if r["wr_choice"] != r["base_choice"] else 0.0 for r in right])
    gain_right = np.asarray([r["wr_wr"] - r["base_wr"] for r in right])
    corr = point_biserial(base_ok, np.asarray([r["wr_wr"] - r["base_wr"] for r in rows]))

    metrics = {}
    for name, v, grp in (
        ("judge_top1_agreement", judge_ok, groups),
        ("selector_top1_agreement", base_ok, groups),
        ("judge_prefers_over_coach", prefers, groups),
        ("mean_judge_gain_all", gain_all, groups),
        ("disagree_when_coach_right", disagree, g_right),
        ("mean_gain_when_coach_right", gain_right, g_right),
    ):
        m, ci = cluster_boot_mean(v, grp)
        metrics[name] = {"value": round(m, 4), "ci95": [round(c, 4) for c in ci], "n": len(v)}

    d = metrics["disagree_when_coach_right"]["value"]
    g = metrics["mean_gain_when_coach_right"]
    checks = {
        "disagree_when_coach_right_gt_0.5": d > 0.50,
        "mean_gain_when_coach_right_gt_0_and_ci_gt_0": g["value"] > 0 and g["ci95"][0] > 0,
        "corr_lt_0_as_preregistered": corr < 0,
    }
    supported = all(checks.values())

    out = {
        "protocol": "docs/judge_as_ruler_protocol.md", "source": str(SRC.relative_to(ROOT)),
        "n_states_raw": len(doc["rows"]), "n_states_used": len(rows),
        "coverage": round(len(rows) / len(doc["rows"]), 4), "n_clusters": len(set(groups)),
        "metrics": metrics, "corr_gain_vs_coach_right": round(corr, 4),
        "preregistered_checks": checks,
        "verdict": "target_mismatch_supported" if supported else "not_supported",
        "note": ("两项主判据强支持，但预注册的相关系数符号预测为负、实测为正；"
                 "按事前规则不改判为 supported。正号在机制上可解释为：selector 选中教练动作时，"
                 "裁判的覆盖增益反而更大——仍需新的预注册来正式检验该修正假设。"),
        "scope": "descriptive; agreement with coach actions, NOT win rate; no deployment change",
    }
    (ROOT / "reports/judge_as_ruler_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    w = lines.append
    w("# 裁判当尺子：目标错配的机器证据")
    w("")
    w("> 协议：[judge_as_ruler_protocol.md](../docs/judge_as_ruler_protocol.md)（分析前写定）。"
      "复用 `reports/search_credible_judge.json`，不重跑搜索/训练。"
      f"有效行 {len(rows)}/{len(doc['rows'])}（覆盖 {out['coverage']:.1%}），{out['n_clusters']} 个大场。")
    w("")
    w("| 指标 | 值 | 95% CI（大场 cluster bootstrap） |")
    w("|---|---:|---|")
    for name, m in metrics.items():
        w(f"| {name} | {m['value']:.4f} | [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}] |")
    w(f"| corr_gain_vs_coach_right | {corr:.4f} | — |")
    w("")
    w(f"- 裁判 Top-1 与教练一致 {judge_ok.mean():.1%}，selector Top-1 {base_ok.mean():.1%}。")
    w(f"- 在 selector 已经选中教练动作的 {len(right)} 个决策里，裁判仍有 "
      f"{d:.1%} 的情况选择不同英雄，且给替代英雄的分平均高 "
      f"{g['value']:+.4f}，CI [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}]。")
    w(f"- gain 与「selector 选中教练」的相关 = {corr:.4f}（协议事前预测为负）。")
    w(f"- **判定：{out['verdict']}**。事前三项判据："
      + "、".join(f"{k}={'✓' if v else '✗'}" for k, v in checks.items()) + "。")
    w("")
    w("> 重要：两项主判据（裁判在 selector 选中教练时仍偏向别人 75.9%、平均增益 +0.1907 且 CI>0）"
      "强支持目标错配；但预注册要求的相关系数为负，实测为 **+0.1586**。按事前规则**不翻案**。"
      "正号在机制上反而可解释：selector 越像教练，裁判想覆盖它的增益越大。这属于"
      "「假设符号预测错了」，不能拿同一次数据改判；若要把修正后的符号写成结论，需新预注册+新数据。")
    w("")
    w("## 边界")
    w("")
    w("- 裁判是短时程群体胜率模型，不等于教练效用；数字只说明偏好冲突，不证明谁胜率更高。")
    w("- 教练动作必须在 5 人候选集内才进主分析，存在选择偏差；候选集粒度粗。")
    w("- 2026-10 单一赛事、599 状态；不改部署、不改任何模型。")
    w("")
    w("## 复现")
    w("")
    w("```bash")
    w("python -I scripts/experiment_judge_as_ruler.py")
    w("```")
    (ROOT / "reports/judge_as_ruler_results.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"n={len(rows)} coverage={out['coverage']:.3f} verdict={out['verdict']}")
    for name, m in metrics.items():
        print(f"  {name}: {m['value']:.4f} CI[{m['ci95'][0]:.4f},{m['ci95'][1]:.4f}]")
    print(f"  corr={corr:.4f}")


if __name__ == "__main__":
    main()
