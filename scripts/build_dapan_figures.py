"""Bilingual publication-style figures for the dapan_bp (peak/ranked) research line.

The README already visualizes the KPL track; this script fills the missing
visual layer for the second track using the machine-readable findings in
dapan_bp/findings/*.json. No manual numbers are hard-coded where a JSON source
exists; every panel is reproducible from the committed findings.

Outputs (docs/figures/):
    dapan_findings_overview.png       — 2x3 overview of six key findings
    dapan_signal_auc.png              — panel (f), standalone
    dapan_forward_validation.png      — panel (e), standalone

Usage: python scripts/build_dapan_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
})
BLUE, RED, GREEN, GREY = "#3b6fb6", "#c0392b", "#2e8b6b", "#9aa5b1"
PALE = "#dfe6ee"


def load(name: str) -> dict:
    path = ROOT / "dapan_bp" / "findings" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def panel_label(ax, s: str) -> None:
    ax.text(-0.12, 1.10, s, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left", color="black")


def grid(ax) -> None:
    ax.grid(axis="y", color="#e8ecf1", lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def panel_a(ax, label: bool = True) -> None:
    """D1: no credible lineup win signal, but player skill is predictive."""
    h = load("D1_summary")["headline"]
    names = ["大盘阵容价值\nLineup value", "玩家实力差\nPlayer skill", "KPL 阵容参考\nKPL reference"]
    vals = [h["dapan_lineup_v_auc"], h["dapan_skill_adv_auc"], h["kpl_lineup_auc_reference"]]
    lo, hi = h["dapan_lineup_v_ci"]
    xerr = np.array([[vals[0] - lo, 0, 0], [hi - vals[0], 0, 0]])
    ax.barh(names, vals, xerr=xerr, color=[GREY, GREEN, BLUE],
            edgecolor="black", lw=0.7, capsize=4, zorder=3)
    ax.axvline(0.5, color="black", ls="--", lw=1, alpha=0.7)
    ax.set_xlim(0.45, 0.68)
    ax.invert_yaxis()
    grid(ax)
    ax.set_xlabel("AUC（>0.5 才有信号 / signal only above 0.5）")
    ax.set_title("阵容无胜负信号 / No lineup win signal", loc="left")
    if label:
        panel_label(ax, "(a)")


def panel_b(ax, label: bool = True) -> None:
    """D13: next-hand Top-1 across windows and training sizes."""
    h = load("D13_summary")["headline"]
    names = ["基线\nBaseline", "冻结·外窗\nFrozen OOS", "扩训练·外窗\n+Train OOS", "窗内复现\nIn-window"]
    vals = [h["frozen_baseline_fresh_out_top1"], h["frozen_D8_model_fresh_out_top1"],
            h["expanded_train_model_fresh_out_top1"], h["peak_inwin_top1_reproduced"]]
    lo, hi = h["frozen_D8_model_fresh_out_top1_ci"]
    yerr = [[0, vals[1] - lo, 0, 0], [0, hi - vals[1], 0, 0]]
    ax.bar(names, vals, yerr=yerr, color=[GREY, BLUE, BLUE, GREEN],
           edgecolor="black", lw=0.7, capsize=4, zorder=3)
    ax.set_ylim(0, 0.13)
    grid(ax)
    ax.set_ylabel("Top-1 一致率 / agreement")
    ax.set_title("下一手预测：外窗没有增益 / Next-hand: no OOS gain", loc="left")
    if label:
        panel_label(ax, "(b)")


def panel_c(ax, label: bool = True) -> None:
    """D14: coach imitation gain over the D11 baseline."""
    h = load("D14_summary")["headline"]
    groups = ["Top-1", "Top-3"]
    base = [h["d11_reference_top1"], h["d11_reference_top3"]]
    best = [h["best_top1"], h["best_top3"]]
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, base, w, label="D11 基线 / baseline",
           color=GREY, edgecolor="black", lw=0.7, zorder=3)
    ax.bar(x + w / 2, best, w, label="D14 最佳 / best",
           color=BLUE, edgecolor="black", lw=0.7, zorder=3)
    for i in range(2):
        ax.text(x[i] + w / 2, best[i] + 0.012,
                f"+{(best[i] - base[i]) * 100:.2f}pp*", ha="center", fontsize=9)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 0.46)
    ax.legend(loc="upper left")
    grid(ax)
    ax.set_ylabel("与教练动作一致率 / coach agreement")
    ax.set_title("教练风格模仿小幅提升 / Small imitation gain", loc="left")
    if label:
        panel_label(ax, "(c)")


def panel_d(ax, label: bool = True) -> None:
    """D10: adjacent-day ban ranking is inside the sampling-noise null band."""
    k = load("D10_summary")["key_numbers"]
    obs = k["ban_adjacent_day_rho_median"]
    null = k["ban_adjacent_noise_null_median"]
    lo, hi = k["ban_adjacent_noise_null_95band"]
    ax.axhspan(lo, hi, color=GREY, alpha=0.28,
               label=f"噪声 95% 带 / null 95% [{lo:.2f}, {hi:.2f}]")
    ax.scatter([0], [obs], s=80, color=RED, edgecolor="black", zorder=5,
               label=f"观测 / observed {obs:.3f}")
    ax.scatter([1], [null], s=80, color=GREY, edgecolor="black", zorder=5,
               label=f"噪声中位 / null {null:.3f}")
    ax.set_xticks([0, 1], ["ban 相邻日 ρ\nAdjacent-day", "噪声中位\nNull median"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.70, 0.97)
    ax.legend(loc="lower left")
    grid(ax)
    ax.set_ylabel("Spearman ρ")
    ax.set_title("ban 共识是静态常识 / Static ban consensus", loc="left")
    if label:
        panel_label(ax, "(d)")


def panel_e(ax, label: bool = True) -> None:
    """D20: forward OOS agreement by strategy."""
    top3 = load("D20_forward_validation")["A_forward_agreement"]["top3"]
    order = ["heat", "stage_v3", "pair_all", "role_all", "kpl_pair", "hybrid"]
    names = ["热度\nheat", "阶段\nstage", "组合\npair", "分路\nrole", "KPL组合\nkpl pair", "混合\nhybrid"]
    vals = [top3[o] for o in order]
    ax.bar(names, vals, color=[GREY, BLUE, GREY, BLUE, GREY, PALE],
           edgecolor="black", lw=0.7, zorder=3)
    ax.set_ylim(0, 0.24)
    grid(ax)
    ax.set_ylabel("Top-3 一致率 / agreement")
    ax.set_title("前向外验证：结构策略最好 / Forward OOS", loc="left")
    if label:
        panel_label(ax, "(e)")


def panel_f(ax, label: bool = True) -> None:
    """D22: win-rate signal exists only in the top-skill bracket, and shrinks."""
    brackets = load("D22_signal_anatomy")["A_win_signal"]["by_bracket"]
    order = ["巅峰千强", "1350+", "顶端排位", "全分段", "赛事"]
    en = ["Peak 1k", "1350+", "Top rank", "All tiers", "Pro"]
    raw = [brackets[o]["raw"]["auc"] for o in order]
    no5 = [brackets[o]["no_top5"]["auc"] for o in order]
    x = np.arange(len(order))
    w = 0.36
    ax.bar(x - w / 2, raw, w, label="原始 / raw",
           color=BLUE, edgecolor="black", lw=0.7, zorder=3)
    ax.bar(x + w / 2, no5, w, label="去头部 / excl. top-5",
           color=GREY, edgecolor="black", lw=0.7, zorder=3)
    ax.axhline(0.5, color="black", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(x, [f"{c}\n{e}" for c, e in zip(order, en)])
    ax.set_ylim(0.40, 0.63)
    ax.legend(loc="upper right")
    grid(ax)
    ax.set_ylabel("AUC")
    ax.set_title("胜率信号只在顶尖分段 / Signal only at the top", loc="left")
    if label:
        panel_label(ax, "(f)")


def main() -> None:
    panels = [panel_a, panel_b, panel_c, panel_d, panel_e, panel_f]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
    for ax, fn in zip(axes.flat, panels):
        fn(ax)
    fig.suptitle("大盘 BP 研究 · 关键结论 / Dapan BP Research — Key Findings",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.text(0.5, 0.015,
             "来源 / Source: dapan_bp/findings/*.json  ·  "
             "生成 / Generated by scripts/build_dapan_figures.py",
             ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=[0, 0.035, 1, 0.965])
    fig.savefig(OUT / "dapan_findings_overview.png", dpi=180, facecolor="white")
    plt.close(fig)

    for name, fn in [("dapan_signal_auc", panel_f), ("dapan_forward_validation", panel_e)]:
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        fn(ax, label=False)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=180, facecolor="white")
        plt.close(fig)
    print("wrote 3 figures to", OUT)


if __name__ == "__main__":
    main()
