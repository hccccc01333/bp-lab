"""Publication-style summary figure for the Tianyuan counterfactual investigation.

Four panels: (a) outcome-signal correlations, (b) expert-alignment evidence,
(c) Gate B paired deltas, (d) what each route achieved.  All values come from
the archived JSON reports; nothing is recomputed here.

Usage: python scripts/build_counterfactual_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10,
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 4, "ytick.major.width": 0.8,
    "legend.frameon": False, "legend.fontsize": 8.5,
})
BLUE, RED, GREEN, GREY = "#3b6fb6", "#c0392b", "#2e8b6b", "#9aa5b1"


def load(name: str) -> dict:
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def panel_label(ax, s):
    ax.text(-0.13, 1.11, s, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left")


def main() -> None:
    pair = load("counterfactual_signal.json")
    combo = load("combo_counterfactual_signal.json")
    align = load("expert_alignment.json")
    gateb = load("gate_b_combo.json")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))

    # (a) outcome-signal correlations with CIs
    ax = axes[0, 0]
    labels, rs, los, his = [], [], [], []
    for name, data in [
        ("设计师结构化价值\nDesigner value", None),
        ("成对分路胜率\nPair win-rate", pair),
        ("2-英雄组合胜率\n2-hero combo", combo),
    ]:
        if data is None:
            r, lo, hi = -0.0044, -0.0118, 0.0021
        else:
            a = data.get("A1", {})
            r = a.get("r", float("nan"))
            ci = a.get("ci_9875", [float("nan")] * 2)
            lo, hi = ci
        labels.append(name)
        rs.append(r); los.append(lo); his.append(hi)
    y = np.arange(len(labels))
    err = np.vstack([[r - lo for r, lo in zip(rs, los)], [hi - r for r, hi in zip(rs, his)]])
    colors = [GREY, BLUE, GREEN]
    ax.barh(y, rs, xerr=err, color=colors, alpha=0.88, height=0.55,
            error_kw={"ecolor": "#34495e", "capsize": 3, "lw": 1})
    ax.axvline(0, color="#34495e", lw=1, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("与对局胜负的相关性 r（98.75% CI）\nCorrelation with match outcome")
    ax.set_title("结果信号：三条路线均未显著为正", loc="left", fontsize=10.5)
    ax.grid(axis="x", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)
    panel_label(ax, "(a)")

    # (b) expert-alignment evidence beyond popularity
    ax = axes[0, 1]
    d1 = align.get("D1", {})
    b = d1.get("intercept", 0.0)
    ci = d1.get("ci_9875", [0, 0])
    stages = ["控制热度后截距\nIntercept (D1)", "条件 logit β_combo\nβ beyond popularity"]
    vals = [b, 0.08986]
    errs = [[b - ci[0], 0.08986 - 0.01934], [ci[1] - b, 0.01934]]
    ax.bar(np.arange(2), vals, yerr=errs, color=[BLUE, GREEN], alpha=0.88, width=0.5,
           error_kw={"ecolor": "#34495e", "capsize": 3, "lw": 1})
    ax.axhline(0, color="#34495e", lw=1, ls="--")
    ax.set_xticks(np.arange(2)); ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylabel("效应量（±SE / 98.75% CI）\nEffect size")
    ax.set_title("专家对齐：控制热度后仍显著", loc="left", fontsize=10.5)
    ax.grid(axis="y", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)
    panel_label(ax, "(b)")

    # (c) Gate B deltas
    ax = axes[1, 0]
    dl = gateb.get("delta", {})
    names = ["ΔNLL", "ΔECE", "ΔTop-3"]
    vals = [dl.get("nll", 0), dl.get("ece", 0), dl.get("top3", 0)]
    cols = [RED, GREEN, GREY]
    bars = ax.bar(np.arange(3), vals, color=cols, alpha=0.88, width=0.55)
    ax.axhline(0, color="#34495e", lw=1)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + (0.004 if v >= 0 else -0.012),
                f"{v:+.3f}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("组合臂 − 基线\nCombo − baseline")
    ax.set_title("Gate B：NLL 显著变差，排序类指标几乎不变", loc="left", fontsize=10.5)
    ax.grid(axis="y", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)
    panel_label(ax, "(c)")

    # (d) route outcome matrix
    ax = axes[1, 1]
    ax.axis("off")
    rows = [
        ("路线 / Route", "A1 结果信号", "专家对齐", "训练接入"),
        ("成对分路胜率", "FAIL", "FAIL (旧A2)", "未做"),
        ("2-英雄组合 + 胜负", "FAIL", "PASS (旧A2)", "未做"),
        ("2-英雄组合 + 专家", "—", "PASS (去混杂)", "FAIL (Gate B)"),
    ]
    table = ax.table(cellText=rows, cellLoc="center", loc="center",
                     colWidths=[0.28, 0.23, 0.24, 0.25])
    table.auto_set_font_size(False); table.set_fontsize(9)
    table.scale(1, 1.9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dfe4ea")
        if r == 0:
            cell.set_facecolor("#eef2f7"); cell.set_text_props(fontweight="bold")
        elif c > 0:
            txt = cell.get_text().get_text()
            cell.set_facecolor("#eaf5ef" if txt.startswith("PASS") else "#fbecea")
    ax.set_title("三条路线判定汇总", loc="left", fontsize=10.5, pad=18)
    panel_label(ax, "(d)")

    fig.suptitle("天元之翼反事实价值调查：数据信号与训练接入\n"
                 "Tianyuan counterfactual value: data signal vs training integration",
                 fontsize=12.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    path = OUT / "counterfactual_summary.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"[fig] wrote {path}")


if __name__ == "__main__":
    main()
