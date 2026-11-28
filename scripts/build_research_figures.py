"""Bilingual (中文/English) publication-style figures for the 2026-11 conclusions.

Academic conventions: panel labels (a)-(d), restrained palette, inward ticks,
error bars, no in-axes headline. Panel titles and axis labels are bilingual;
a CJK fallback font is configured so Times New Roman's missing glyphs resolve.

Figures:
  research_summary_figure.png  — 2x2 multi-panel overview (main figure)
  research_window_rolling.png / _selector.png / research_moe_gap.png /
  research_coach_distill.png / research_leak_audit.png — standalone panels

Usage: python scripts/build_research_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

# --- academic style with CJK fallback (matplotlib tries fonts in order per glyph) ---
plt.rcParams.update({
    "font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.width": 0.8,
    "xtick.minor.size": 2,
    "ytick.major.size": 4,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "axes.labelsize": 10,
})
BLUE, RED, GREEN, GREY, DGREY = "#3b6fb6", "#c0392b", "#2e8b6b", "#9aa5b1", "#34495e"


def panel_label(ax, s):
    ax.text(-0.12, 1.10, s, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left", color="black")


def finish(ax, xlabel=None, ylabel=None, grid=True):
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    if grid:
        ax.grid(axis="y", color="#e8ecf1", lw=0.7, zorder=0)
        ax.set_axisbelow(True)


def window_rolling(ax, label=True):
    r = json.load(open(ROOT / "reports/league_cutoff_validate.json", encoding="utf-8"))
    origins = list(r["rolling"].keys())
    rec = np.array([r["rolling"][o]["hero"]["recent_5000"]["top1"] for o in origins])
    allv = np.array([r["rolling"][o]["hero"]["all"]["top1"] for o in origins])
    lo = np.array([r["rolling"][o]["hero"]["recent_5000"]["ci_top1"][0] for o in origins])
    hi = np.array([r["rolling"][o]["hero"]["recent_5000"]["ci_top1"][1] for o in origins])
    d = rec - allv
    x = np.arange(len(origins))
    ax.bar(x, d, width=0.6, color=[RED if lo[i] > 0 else GREY for i in range(len(x))],
           edgecolor="black", lw=0.7, zorder=3)
    ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="none", ecolor="black",
                elinewidth=1.0, capsize=3, zorder=4)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x, [o[:7] for o in origins], rotation=20, ha="right")
    finish(ax, ylabel="Δ Top-1（近期−全历史 / recent−all）")
    if label: panel_label(ax, "(a)")
    ax.set_title("旧赛事拖累英雄级模仿 / Old events drag hero imitation",
                 loc="left", fontsize=10.5, pad=6)
    ax.bar([], [], color=RED, edgecolor="black", label="显著 / significant")
    ax.bar([], [], color=GREY, edgecolor="black", label="CI 跨零 / CI spans 0")
    ax.legend(loc="upper left", fontsize=8)


def window_selector(ax, label=True):
    sel = json.load(open(ROOT / "reports/selector_window_eval_deploy_fullhist_pick.json", encoding="utf-8"))
    pairs = [("pick", sel["paired_pick"])]
    fp = ROOT / "reports/selector_window_eval_deploy_fullhist_ban.json"
    if fp.exists():
        b = json.load(open(fp, encoding="utf-8"))
        if "paired_ban" in b:
            pairs.append(("ban", b["paired_ban"]))
    for i, (nm, p) in enumerate(pairs):
        d, lo, hi = p["delta"], p["ci95"][0], p["ci95"][1]
        c = RED if hi < 0 else GREY
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, zorder=3)
        ax.plot(d, i, "o", color=c, ms=7, mec="black", mew=0.6, zorder=4)
        ax.text(hi + 0.003, i, f"{d:+.3f}", va="center", fontsize=9)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_yticks(range(len(pairs)), [p[0] + " Top-3" for p in pairs])
    finish(ax, xlabel="Δ Top-3（全历史−部署 / full−deploy）", grid=False)
    ax.grid(axis="x", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)
    if label: panel_label(ax, "(b)")
    ax.set_title("完整 selector 复核 / Full-selector check", loc="left", fontsize=10.5, pad=6)


def moe(ax, label=True):
    b = json.load(open(ROOT / "reports/style_moe_round_b.json", encoding="utf-8"))
    e = b["model_lr"]
    names = ["全局 global", "专家 expert", "oracle"]
    vals = [e["global"], e["expert"], e["oracle"]]
    x = np.arange(3)
    ax.bar(x, vals, width=0.55, color=[BLUE, GREY, GREEN],
           edgecolor="black", lw=0.7, zorder=3)
    for i in range(3):
        ax.text(x[i], vals[i] + 0.004, f"{vals[i]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0.30, 0.41)
    finish(ax, ylabel="分工 Top-1 / style Top-1")
    if label: panel_label(ax, "(c)")
    ax.set_title("MoE：oracle 高，门控不可学 / gate unlearnable",
                 loc="left", fontsize=10.5, pad=6)
    ax.text(0.99, 0.96,
            f"oracle CI [{e['boot_oracle_minus_global'][0]:+.3f},{e['boot_oracle_minus_global'][1]:+.3f}]\ngate AUC 0.53–0.58",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.6))


def coach(ax, label=True):
    d = json.load(open(ROOT / "reports/coach_distill_style_time.json", encoding="utf-8"))
    rows = sorted(d["rows"], key=lambda x: x["delta_top1"])
    y = np.arange(len(rows))
    ds = [r["delta_top1"] for r in rows]
    ax.barh(y, ds, color=[GREEN if v > 0 else GREY for v in ds],
            edgecolor="black", lw=0.5, height=0.7, zorder=3)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(y, [r["coach"] for r in rows], fontsize=7.5)
    finish(ax, xlabel="Δ Top-1（专家−全局 / expert−global）", grid=False)
    ax.grid(axis="x", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)
    if label: panel_label(ax, "(d)")
    ax.set_title("教练蒸馏：0/14 显著 / Coach distillation 0/14 sig.",
                 loc="left", fontsize=10.5, pad=6)


def leak(ax, label=True):
    lags = [0, 1, 3, 7]
    aucs = [0.808, 0.497, 0.496, 0.495]
    ax.plot(lags, aucs, "o-", color=RED, lw=1.8, ms=6, mec="black", mew=0.6, zorder=3)
    ax.axhline(0.5, color=GREY, ls="--", lw=1.0)
    for l, a in zip(lags, aucs):
        ax.text(l, a + 0.015, f"{a:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(lags, [f"{l} d" for l in lags])
    ax.set_ylim(0.46, 0.85)
    finish(ax, xlabel="快照滞后 / snapshot lag (days)", ylabel="AUC")
    if label: panel_label(ax, "(e)")
    ax.set_title("91m 日胜率：快照回写 / snapshot leak",
                 loc="left", fontsize=10.5, pad=6)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    window_rolling(axes[0, 0]); window_selector(axes[0, 1])
    moe(axes[1, 0]); coach(axes[1, 1])
    fig.subplots_adjust(hspace=0.38, wspace=0.30)
    fig.savefig(OUT / "research_summary_figure.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote research_summary_figure.png")

    for fn, name in ((window_rolling, "research_window_rolling"),
                     (window_selector, "research_window_selector"),
                     (moe, "research_moe_gap"),
                     (coach, "research_coach_distill"),
                     (leak, "research_leak_audit")):
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        fn(ax, label=True)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    print("wrote 5 standalone bilingual research panels")


if __name__ == "__main__":
    main()
